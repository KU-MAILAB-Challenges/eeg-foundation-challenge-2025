# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import json, numpy as np
import torch

def log_config(cfg, out_dir: Path):
    snap = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
    (out_dir / "config_snapshot.json").write_text(json.dumps(snap, indent=2, default=str))

def compute_sigma_from_loader(loader) -> float:
    ys = []
    for _, y, _ in loader:
        ys.append(y.detach().cpu().numpy())
    if not ys: return 1.0
    y = np.concatenate(ys, axis=0)
    s = float(np.std(y)) + 1e-12
    return s

def compute_subject_stats_from_loader(loader):
    """
    Return dict: subject_id(int) -> (mu[np(1,C,1)], sg[np(1,C,1)])
    """
    acc = {}
    for X, _, meta in loader:
        subj = meta.get("subject", None)
        if subj is None: continue
        X = X.float()
        mu = X.mean(dim=-1, keepdim=True)  # (B,C,1)
        sg = X.std (dim=-1, keepdim=True)  # (B,C,1)
        for i in range(X.size(0)):
            sid = int(subj[i].item())
            m = mu[i].detach().cpu().numpy()
            s = sg[i].detach().cpu().numpy()
            if sid not in acc:
                acc[sid] = {"sum": m, "sum2": s, "cnt": 1}
            else:
                acc[sid]["sum"] += m; acc[sid]["sum2"] += s; acc[sid]["cnt"] += 1
    out = {}
    for sid, d in acc.items():
        mu = d["sum"] / max(d["cnt"],1)
        sg = d["sum2"] / max(d["cnt"],1)
        out[sid] = (mu, sg)
    return out

def save_subject_stats(stats: dict, npz_path: Path):
    np.savez_compressed(npz_path, **{str(k): np.stack(v,0) for k,v in stats.items()})

def load_subject_stats(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    out = {}
    for k in d.files:
        arr = d[k]  # (2,1,C,1)
        mu, sg = arr[0], arr[1]
        out[int(k)] = (mu, sg)
    return out

def spec_aug_str(spec) -> str:
    a = spec.get("aug", {})
    return f"cd{a.get('chan_drop_p',0):.2f}-tm{a.get('tmask_L',0)}-gn{a.get('gain_std',0):.2f}"

def spec_arch_group(spec) -> str:
    name = spec.get("name","-").lower()
    if name.startswith("tri_eegnex"): return "tri"
    if name.startswith("eegnex_dual"): return "dual"
    if name.startswith("eegnex"): return "eegnex"
    if name.startswith("spectral"): return "spectral"
    if name.startswith("atcnet"): return "atcnet"
    return "other"

def print_sweep_summary(specs: list[dict]):
    # (“Model”, “norm/dual_kind”, “aug”, “tag”) grouped counts
    def tag_of(s):
        if s.get("name") == "spectral":
            t = s.get("spect_mode","-")
        elif s.get("name") in ["eegnex","eegnex_scaled"] and s.get("width",None) is not None:
            t = f"W{s['width']}"
        else:
            t = "-"
        return t
    from collections import Counter
    key = lambda s: (s.get("name").replace("_","-").title(),
                     s.get("norm", s.get("dual_kind","-")),
                     spec_aug_str(s),
                     tag_of(s))
    cnt = Counter([key(s) for s in specs])
    print("[Sweep Summary]")
    for k,v in cnt.items():
        print(f"  {k} : {v}")
