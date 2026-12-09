# -*- coding: utf-8 -*-
from __future__ import annotations
import os, json, csv
from pathlib import Path
import numpy as np
import torch

import src.config as cfg
from src.dataset import get_dataloaders
from src.utils import (
    log_config, compute_sigma_from_loader, compute_subject_stats_from_loader,
    save_subject_stats, load_subject_stats, print_sweep_summary,
    spec_arch_group, spec_aug_str
)
from src.model import build_model
from src.trainer import fit_single, evaluate, ensemble_search, summarize_ensembles

# ---------------- Stats helpers ----------------
def _compute_global_stats(train_loader, device):
    cnt = 0; sum_c = None; sumsq_c = None
    for X, *_ in train_loader:
        X = X.to(device=device, dtype=torch.float32)
        s = X.sum(dim=(0, 2)); s2 = (X * X).sum(dim=(0, 2))
        n = X.shape[0] * X.shape[2]
        if sum_c is None:
            sum_c, sumsq_c = s.detach().cpu(), s2.detach().cpu()
        else:
            sum_c += s.detach().cpu(); sumsq_c += s2.detach().cpu()
        cnt += n
    mu = (sum_c / max(cnt, 1)).view(1, -1, 1)
    var = (sumsq_c / max(cnt, 1)) - (mu.view(-1) ** 2)
    var = var.clamp_min(1e-8).view(1, -1, 1)
    sg  = var.sqrt()
    return mu.numpy(), sg.numpy()

def _prepare_stats(train_loader, valid_loader, test_loader, out_npz: Path, device):
    stats = {"global": None, "subject": {}}
    try:
        if out_npz.exists():
            stats["subject"] = load_subject_stats(out_npz)
    except Exception:
        pass
    if not stats["subject"]:
        s_train = compute_subject_stats_from_loader(train_loader)
        s_val   = compute_subject_stats_from_loader(valid_loader)
        s_test  = compute_subject_stats_from_loader(test_loader)
        merged  = {**s_train, **s_val, **s_test}
        save_subject_stats(merged, out_npz)
        stats["subject"] = merged
    stats["global"] = _compute_global_stats(train_loader, device)
    return stats

# ---------------- Spec builder ----------------
def _add_id(spec: dict) -> dict:
    nm  = spec.get("name","-")
    a   = spec.get("aug", {})
    aug = f"cd{a.get('chan_drop_p',0.10):.2f}-tm{a.get('tmask_L',0)}-gn{a.get('gain_std',0.02):.2f}"
    tag = f"spec{spec.get('spec_embed_dim','128')}x{spec.get('spec_hidden_mult','2')}"
    sid = f"ex_{nm}|tri|{aug}|{tag}"
    s = dict(spec); s["id"] = sid + f"_r{spec.get('seed',0)}"
    return s

def build_specs_for_stage(stage: str, cfg) -> list[dict]:
    stage = stage.upper()
    base_seed = int(getattr(cfg, "SEED", 42))
    specs = []

    # (고정) aug = cd0.10, tm0, gn0.02
    aug_cg = dict(chan_drop_p=0.10, tmask_L=0, gain_std=0.02)

    if stage == "C":
        # Step 1) Spectral capacity sweep (baseline tri_out=48)
        for spec_dim in [96, 128, 160, 192, 256]:
            for mult in [1, 2]:
                specs.append(_add_id({
                    "name": "tri_spec", "aug": aug_cg, "seed": base_seed,
                    "tri_out": 48,
                    "use_bp": True, "use_ssvep": True, "use_mi": True,
                    "ssvep_targets": [20.0, 25.0], "ssvep_harmonics": [1,2], "ssvep_bw": 1.0,
                    # "mi_L": [...], "mi_R": [...],  # optional ROI if available
                    "spec_embed_dim": spec_dim, "spec_hidden_mult": mult, "spec_drop": 0.10
                }))

    elif stage == "E":
        # Step 2) After checking Stage C results, optionally sweep tri_out a bit.
        # Pick a decent spectral capacity as anchor (can be overridden via env)
        best_spec_dim   = int(os.getenv("BEST_SPEC_DIM", "192"))
        best_spec_mult  = int(os.getenv("BEST_SPEC_MULT", "2"))
        for tri_out in [48, 64, 80]:
            specs.append(_add_id({
                "name": "tri_spec", "aug": aug_cg, "seed": base_seed,
                "tri_out": tri_out,
                "use_bp": True, "use_ssvep": True, "use_mi": True,
                "ssvep_targets": [20.0, 25.0], "ssvep_harmonics": [1,2], "ssvep_bw": 1.0,
                "spec_embed_dim": best_spec_dim, "spec_hidden_mult": best_spec_mult, "spec_drop": 0.10
            }))

    else:
        raise ValueError("Use STAGE=C for spectral capacity sweep, STAGE=E for small tri_out sweep.")

    return specs

# ---------------- I/O helpers ----------------
def _save_single_table(out_dir: Path, rows: list[dict]):
    if not rows: return
    csv_path = out_dir / "single_results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(rows[0].keys()))
        for r in rows:
            w.writerow([r[k] for k in rows[0].keys()])
    (out_dir / "single_results.json").write_text(json.dumps(rows, indent=2))

# ---------------- Main ----------------
def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    cfg.seed_everything(cfg.SEED)
    out_dir = cfg.RESULTS_DIR / os.getenv("OUTPUT_DIRNAME", cfg.OUTPUT_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_config(cfg, out_dir)

    # Data & stats
    train_loader, valid_loader, test_loader = get_dataloaders(cfg)
    stats = _prepare_stats(train_loader, valid_loader, test_loader, cfg.SUBJECT_STATS_NPZ, cfg.DEVICE)

    # nRMSE denominator (competition-style)
    val_sigma = compute_sigma_from_loader(valid_loader)
    test_sigma = compute_sigma_from_loader(test_loader)

    # Specs
    stage = os.getenv("STAGE", "C")
    specs = build_specs_for_stage(stage, cfg)
    print_sweep_summary(specs)
    print(f"Total experiments: {len(specs)}")

    # CLI
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--top_k", type=int, default=12)
    ap.add_argument("--max_combo", type=int, default=3)
    args = ap.parse_args()

    # Train/eval
    model_infos = []
    if not args.eval_only:
        loaders = {"train": train_loader, "valid": valid_loader}
        for spec in specs:
            sid = spec["id"]
            outp = out_dir / f"{sid}.pt"
            if outp.exists() or outp.with_name(outp.stem + "_ema.pt").exists():
                print(f"[SKIP] {sid} (weights exist)"); continue

            m = build_model(spec, n_chans=cfg.N_CHANS, n_times=cfg.N_TIMES, sfreq=cfg.SFREQ, stats=stats)

            print(f"\n=== Train [{sid}] ===")
            print("[RUN]", spec.get("name"), "| aug=", spec.get("aug", {}), "| tri_out=", spec.get("tri_out"))
            print("[SPEC]", f"dim={spec.get('spec_embed_dim')} mult={spec.get('spec_hidden_mult')}")
            print("[SAVE_TO]", str(outp))

            best_nrmse, tr_rmse, used_path = fit_single(m, loaders, cfg, outp, spec)
            model_infos.append((spec, used_path, best_nrmse))
    else:
        for spec in specs:
            for p in [out_dir / f"{spec['id']}_ema.pt", out_dir / f"{spec['id']}.pt"]:
                if p.exists():
                    model_infos.append((spec, p, float("inf"))); break
        print(f"[eval-only] discovered {len(model_infos)} weight files.")

    # Singles eval
    single_rows = []
    val_preds, test_preds, valrmse_map, arch_groups = {}, {}, {}, {}
    yv_ref, yt_ref = None, None

    for spec, wpath, _ in model_infos:
        m = build_model(spec, n_chans=cfg.N_CHANS, n_times=cfg.N_TIMES, sfreq=cfg.SFREQ, stats=stats)
        m.load_state_dict(torch.load(wpath, map_location="cpu"))
        m.to(cfg.DEVICE).eval()

        v_loss, v_rmse, yv, pv = evaluate(valid_loader, m, cfg.DEVICE)
        t_loss, t_rmse, yt, pt = evaluate(test_loader,  m, cfg.DEVICE)
        if yv_ref is None: yv_ref = yv
        if yt_ref is None: yt_ref = yt

        v_nrmse = float(v_rmse / (val_sigma + 1e-12))
        t_nrmse = float(t_rmse / (test_sigma + 1e-12))

        single_rows.append({
            "id": spec["id"], "name": spec["name"], "arch": "tri_spec",
            "norm": "tri",
            "aug": "cd0.10-tm0-gn0.02",
            "tri_out": spec.get("tri_out"),
            "spec_dim": spec.get("spec_embed_dim"),
            "spec_mult": spec.get("spec_hidden_mult"),
            "val_rmse": float(v_rmse), "val_nrmse": v_nrmse,
            "test_rmse": float(t_rmse), "test_nrmse": t_nrmse,
            "weight_path": str(wpath),
        })
        val_preds[spec["id"]] = pv; test_preds[spec["id"]] = pt
        valrmse_map[spec["id"]] = float(v_rmse); arch_groups[spec["id"]] = "tri_spec"

    _save_single_table(out_dir, single_rows)

    # Optional: small ensemble search among capacity variants
    if single_rows:
        ex_ens = ensemble_search([s for s,_,_ in model_infos],
                                 val_preds, test_preds, valrmse_map,
                                 top_k=args.top_k, max_combo=args.max_combo,
                                 diversity_only=False, arch_groups=arch_groups)
        ex_sum = summarize_ensembles(ex_ens, yv_ref, yt_ref)
    else:
        ex_sum = []

    out = {
        "singles": single_rows,
        "ensembles_exhaustive": ex_sum[:50],
        "val_sigma": float(val_sigma), "test_sigma": float(test_sigma),
        "top_k": args.top_k, "max_combo": args.max_combo,
    }
    (out_dir / "ensemble_search_comp_like.json").write_text(json.dumps(out, indent=2))
    print(f"[DONE] Wrote: {out_dir/'ensemble_search_comp_like.json'}")


if __name__ == "__main__":
    main()
