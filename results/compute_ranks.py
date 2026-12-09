#!/usr/bin/env python3
"""Compute KU_MAILAB ranks in the EEG Foundation Challenge 2025 final phase.

Inputs (both under results/leaderboard/):
  codabench_final_top100.txt     Codabench "Results" table, top 100 rows sorted by
                                 Challenge 1, copied from the browser (dates in KST, UTC+9).
  leaderboard_phase_16262.json   Organizer dump of the same Codabench leaderboard
                                 (eeg2025/eeg2025.github.io, codabench_results/, generated
                                 2025-11-14T23:11:34Z; dates in UTC; 184 rows, one per user).

Ranking rule: competition ranking, rank = 1 + number of rows with a strictly lower
(better) score. Units:
  submission : every row counts
  team       : one row per team (its best score on that metric)
Filter: submissions created from 2025-11-10 00:00 KST (2025-11-09 15:00 UTC) on are
  excluded. The final deadline was extended (team-confirmed; no public notice found), so the
  three entries of 2025-11-03 20:31-20:32 UTC (incl. KU_MAILAB 412733) count as regular.
Primary source: official_dump_184 (complete). top100_table is a cross-check only; it is
  cut at 100 rows by Challenge 1, so its overall/C2 ranks cover those rows only.

Usage: python compute_ranks.py /path/to/leaderboard_phase_16262.json
"""
import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

CUTOFF_UTC = datetime(2025, 11, 9, 15, 0, 0)  # 2025-11-10 00:00 KST; rows created at/after this are excluded
NA = {"", "n/a", "na", "N/A", "none", "None"}
ALIASES = {"MIND-CICO": "MIN~C² (MIND-CICO)"}  # same team, two spellings in the fact sheets
OUR_TEAM = "KU_MAILAB"


def team_key(team, org, user):
    t = (team or "").strip()
    if t in NA:
        t = (org or "").strip()
    if t in NA:
        t = "user:" + user
    return ALIASES.get(t, t)


def load_top100(path):
    rows = []
    pat = re.compile(
        r"^(?:\d+\s+)?(?P<part>.+?)\s{4}(?P<date>\d{4}-\d\d-\d\d \d\d:\d\d)\s+(?P<id>\d{6})\s+\S+\s+"
        r"(?P<team>.*?)\s{4}(?P<model>.*?)\s{4}(?P<ov>[\d.]+)\s+(?P<c1>[\d.]+)\s+(?P<c2>[\d.]+)\s*$")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        part = m["part"].strip()
        org = part.rsplit(" (", 1)[0] if part.endswith(")") and " (" in part else ""
        user = part.rsplit(" (", 1)[1][:-1] if org else part
        rows.append(dict(
            id=int(m["id"]), user=user, team=team_key(m["team"], org, user),
            t_utc=datetime.strptime(m["date"], "%Y-%m-%d %H:%M") - timedelta(hours=9),
            overall=float(m["ov"]), c1=float(m["c1"]), c2=float(m["c2"])))
    return rows


def load_official(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for s in d["submissions"]:
        sc = {x["column_key"]: float(x["score"]) for x in s["scores"]}
        fs = s.get("fact_sheet_answers") or {}
        org = (s.get("organization") or {}).get("name", "")
        rows.append(dict(
            id=s["id"], user=s["owner"], team=team_key(fs.get("team"), org, s["owner"]),
            t_utc=datetime.strptime(s["created_when"][:19], "%Y-%m-%dT%H:%M:%S"),
            overall=sc["overall"], c1=sc["challenge1"], c2=sc["challenge2"]))
    return rows


def rank_of(rows, metric, our_ids, per_team):
    if per_team:
        best = {}
        for r in rows:
            if r["team"] not in best or r[metric] < best[r["team"]][metric]:
                best[r["team"]] = r
        rows = list(best.values())
    ours = [r for r in rows if r["id"] in our_ids]
    if not ours:
        return None, None, len(rows)
    me = min(ours, key=lambda r: r[metric])
    return 1 + sum(r[metric] < me[metric] for r in rows), me, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("organizer_json", type=Path)
    parser.add_argument("--top100", type=Path, help="Optional Codabench table snapshot")
    args = parser.parse_args()
    sources = [("official_dump_184", load_official(args.organizer_json))]
    if args.top100:
        sources.append(("top100_table", load_top100(args.top100)))
    out = ["source\tfilter\tunit\tmetric\trank\tof\tsubmission_id\taccount\tscore\tsubmitted_utc"]
    for src_name, rows in sources:
        rs = [r for r in rows if r["t_utc"] < CUTOFF_UTC]
        our_ids = {r["id"] for r in rs if r["team"] == OUR_TEAM}
        flt = "excl_from_2025-11-10"
        for unit in ("team", "submission"):
            for metric in ("overall", "c1", "c2"):
                rk, me, n = rank_of(rs, metric, our_ids, unit == "team")
                out.append(f"{src_name}\t{flt}\t{unit}\t{metric}\t{rk}\t{n}\t{me['id']}\t{me['user']}\t"
                           f"{me[metric]:.5f}\t{me['t_utc']:%Y-%m-%d %H:%M}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
