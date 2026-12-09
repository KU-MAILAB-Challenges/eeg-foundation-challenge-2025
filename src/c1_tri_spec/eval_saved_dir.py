# scripts/eval_saved_dir.py
# -*- coding: utf-8 -*-
"""
Evaluate already-saved checkpoints in a results folder, without training logs.
- Scans *.pt files in the directory
- Reconstructs model spec from weight filename (ex_{name}|{norm}|cdX-tmY-gnZ|{tag}_rK[[_ema]].pt)
- Builds dataloaders with current config.py
- Recomputes subject/global stats (like main.py) so subject-norm works
- Evaluates val/test RMSE and nRMSE, and saves a JSON/CSV summary

Usage:
  CUDA_VISIBLE_DEVICES=2 python scripts/eval_saved_dir.py --dir results/C1_SpecCap

Notes:
  - Set R5 split in config.py if you want distinct val/test:
      R5_MODE="split", R5_VAL_FRAC=0.5 (or what you use)
  - If strict load fails (minor key mismatch), loader falls back to non-strict.
"""

from __future__ import annotations
import re, os, csv, json
from pathlib import Path
import numpy as np
import torch

import src.config as cfg
from src.dataset import get_dataloaders
from src.trainer import evaluate
from src.model import PreBlock, TriEEGNeXFusion, EEGNeXReg, EEGNeXScaledReg, DualEEGNeXFusion
from src.model import SpectralReg, SpectralFeat, ATCNetFullReg  # if needed
from src.utils import (
    compute_sigma_from_loader,
    compute_subject_stats_from_loader,
    save_subject_stats, load_subject_stats
)

def _compute_global_stats(train_loader, device):
    """Per-channel μ/σ over train stream. Same spirit as main.py."""
    cnt = 0
    sum_c, sumsq_c = None, None
    for X, *_ in train_loader:
        X = X.to(device=device, dtype=torch.float32)  # (B,C,T)
        s = X.sum(dim=(0, 2))
        s2 = (X * X).sum(dim=(0, 2))
        n = X.shape[0] * X.shape[2]
        sum_c = s.detach().cpu() if sum_c is None else (sum_c + s.detach().cpu())
        sumsq_c = s2.detach().cpu() if sumsq_c is None else (sumsq_c + s2.detach().cpu())
        cnt += n
    mu = (sum_c / max(cnt, 1)).view(1, -1, 1)
    var = (sumsq_c / max(cnt, 1)) - (mu.view(-1) ** 2)
    var = var.clamp_min(1e-8).view(1, -1, 1)
    sg = var.sqrt()
    return mu.numpy(), sg.numpy()

def _prepare_stats(train_loader, valid_loader, test_loader, out_npz: Path, device):
    """Load or compute subject/global stats, cache NPZ for subject stats."""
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
        merged = {**s_train, **s_val, **s_test}
        save_subject_stats(merged, out_npz)
        stats["subject"] = merged
    stats["global"] = _compute_global_stats(train_loader, device)
    return stats

def _parse_aug(aug_str: str):
    """Parse 'cd0.10-tm0-gn0.02' -> dict."""
    m_cd = re.search(r"cd([0-9.]+)", aug_str); cd = float(m_cd.group(1)) if m_cd else 0.0
    m_tm = re.search(r"tm(\d+)", aug_str); tm = int(m_tm.group(1)) if m_tm else 0
    m_gn = re.search(r"gn([0-9.]+)", aug_str); gn = float(m_gn.group(1)) if m_gn else 0.0
    return dict(chan_drop_p=cd, tmask_L=tm, gain_std=gn)

def _strip_run(tag: str):
    """Drop trailing '_rK' and optional '_ema'."""
    tag = re.sub(r"_ema$", "", tag)
    tag = re.sub(r"_r\d+$", "", tag)
    return tag

def _tri_out_from_state_dict(state: dict, enc_prefix="enc_z"):
    """Infer EEGNeX n_outputs from saved final layer weight shape."""
    # Try parametrized weight first
    for key in [
        f"{enc_prefix}.final_layer.parametrizations.weight.original",
        f"{enc_prefix}.final_layer.weight",
    ]:
        W = state.get(key, None)
        if W is not None:
            return int(W.shape[0])
    # Fallback: try any final_layer.*.weight
    for k, v in state.items():
        if k.endswith("final_layer.weight") and v.ndim == 2:
            return int(v.shape[0])
    return 48  # safe default

def _build_pre(n_chans, norm, mu, sg, subject_stats, aug):
    """Create a PreBlock with given normalization and disabled eval-time augs."""
    p = dict(aug)  # copy then zero-out for safety in eval
    p.update(dict(chan_drop_p=0.0, tmask_L=0, gain_std=0.0))
    return PreBlock(n_chans, norm_mode=norm, mu=mu, sg=sg, subject_stats=subject_stats,
                    chan_drop_p=p["chan_drop_p"], tmask_L=p["tmask_L"], gain_std=p["gain_std"])

def _build_model_from_id(stem: str, state: dict, cfg, stats):
    """
    Reconstruct model instance from filename stem like:
      ex_tri_eegnex|tri|cd0.10-tm0-gn0.02|-_r0
      ex_spectral|tri|cd0.00-tm0-gn0.00|mi_r0
    """
    assert stem.startswith("ex_"), f"unexpected file name: {stem}"
    core = stem[3:]  # drop 'ex_'
    parts = core.split("|")
    if len(parts) != 4:
        raise ValueError(f"Malformed id: {stem}")
    name, norm, aug_str, tag = parts
    tag = _strip_run(tag)
    aug = _parse_aug(aug_str)

    n_ch, n_t, sf = cfg.N_CHANS, cfg.N_TIMES, cfg.SFREQ
    subj_stats = stats["subject"]
    g_mu, g_sg = stats["global"] if stats["global"] is not None else (None, None)

    # Helper for PreBlock creation
    def pre(nm): return _build_pre(n_ch, nm, g_mu, g_sg, subj_stats, aug)

    # Build by name
    name_l = name.lower()
    if name_l in ["eegnex", "eegnex_reg"]:
        return EEGNeXReg(n_ch, n_t, sf, pre(norm))
    if name_l in ["eegnex_scaled", "eegnexlike", "eegnex_scaled_reg"]:
        width = int(re.search(r"W(\d+)", tag).group(1)) if re.search(r"W(\d+)", tag) else 128
        return EEGNeXScaledReg(n_ch, n_t, pre(norm), width=width)
    if name_l in ["eegnex_dual", "dual"]:
        # choose pair by norm string
        if norm == "z+subject":
            pre_a, pre_b = pre("z"), pre("subject")
        elif norm == "z+train":
            pre_a, pre_b = pre("z"), pre("train")
        else:
            pre_a, pre_b = pre("z"), pre("train")
        return DualEEGNeXFusion(n_ch, n_t, sf, pre_a, pre_b, out_dim=64)
    if name_l in ["tri_eegnex", "trieegnex", "tri"]:
        tri_out = _tri_out_from_state_dict(state, enc_prefix="enc_z")
        return TriEEGNeXFusion(n_ch, n_t, sf, pre("z"), pre("train"), pre("subject"), out_dim=tri_out)
    if name_l in ["spectral"]:
        # norm can be single or combos
        if norm in ["tri", "z+train+subject", "train+z+subject", "z+subject+train", "subject+z+train"]:
            preblocks = [pre("z"), pre("train"), pre("subject")]
            return SpectralReg(n_ch, n_t, sf, preblocks=preblocks,
                               mode=tag, bands_hz=cfg.BANDS_HZ, nfft=cfg.STFT_NFFT,
                               win=cfg.STFT_WIN, hop=cfg.STFT_HOP, log_power=True,
                               ssvep_targets=[20.0, 25.0], ssvep_harmonics=[1,2],
                               mi_L=getattr(cfg, "MI_LEFT_CHANS", []), mi_R=getattr(cfg, "MI_RIGHT_CHANS", []))
        elif "+" in norm:
            ns = [s.strip() for s in norm.split("+")]
            preblocks = [pre(s) for s in ns]
            return SpectralReg(n_ch, n_t, sf, preblocks=preblocks,
                               mode=tag, bands_hz=cfg.BANDS_HZ, nfft=cfg.STFT_NFFT,
                               win=cfg.STFT_WIN, hop=cfg.STFT_HOP, log_power=True,
                               ssvep_targets=[20.0, 25.0], ssvep_harmonics=[1,2],
                               mi_L=getattr(cfg, "MI_LEFT_CHANS", []), mi_R=getattr(cfg, "MI_RIGHT_CHANS", []))
        else:
            return SpectralReg(n_ch, n_t, sf, preblock=pre(norm),
                               mode=tag, bands_hz=cfg.BANDS_HZ, nfft=cfg.STFT_NFFT,
                               win=cfg.STFT_WIN, hop=cfg.STFT_HOP, log_power=True,
                               ssvep_targets=[20.0, 25.0], ssvep_harmonics=[1,2],
                               mi_L=getattr(cfg, "MI_LEFT_CHANS", []), mi_R=getattr(cfg, "MI_RIGHT_CHANS", []))
    if name_l in ["atcnet_full", "atcnet"]:
        return ATCNetFullReg(n_ch, n_t, pre(norm), width=128, n_heads=4)

    raise ValueError(f"Unknown model name in id: {name}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="results subdir containing *.pt (e.g., results/C1_SpecCap)")
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = ap.parse_args()

    out_dir = Path(args.dir)
    assert out_dir.exists(), out_dir
    device = torch.device(args.device)

    # Build loaders and stats
    train_loader, valid_loader, test_loader = get_dataloaders(cfg)
    val_sigma = float(compute_sigma_from_loader(valid_loader))
    test_sigma = float(compute_sigma_from_loader(test_loader))
    stats = _prepare_stats(train_loader, valid_loader, test_loader, cfg.SUBJECT_STATS_NPZ, device)

    # Scan weights
    weight_files = sorted([p for p in out_dir.glob("ex_*.pt") if p.is_file()])
    # prefer EMA if both exist
    ema_set = {p.stem.replace("_ema",""): p for p in out_dir.glob("ex_*_ema.pt")}
    chosen = []
    seen = set()
    for p in weight_files:
        stem = p.stem.replace("_ema","")
        if stem in seen: continue
        chosen.append(ema_set.get(stem, p))
        seen.add(stem)

    rows = []
    print(f"[EVAL] found {len(chosen)} weight files.")
    for wp in chosen:
        stem = wp.stem
        print(f"\n[EVAL] {wp.name}")
        # load first to infer dims if needed
        state = torch.load(wp, map_location="cpu")
        try:
            model = _build_model_from_id(stem, state, cfg, stats)
        except Exception as e:
            print(f"  ! build failed: {e}")
            continue

        # strict load, fallback to non-strict
        try:
            model.load_state_dict(state, strict=True)
        except Exception as e:
            print(f"  * strict load failed ({e}); trying non-strict ...")
            sd = model.state_dict()
            keep = {k: v for k, v in state.items() if k in sd and sd[k].shape == v.shape}
            missing = [k for k in sd.keys() if k not in keep]
            print(f"    - keeping {len(keep)} keys; missing {len(missing)} keys")
            model.load_state_dict(keep, strict=False)

        model.to(device).eval()
        _, v_rmse, yv, _ = evaluate(valid_loader, model, device)
        _, t_rmse, yt, _ = evaluate(test_loader,  model, device)
        v_nrmse = float(v_rmse / (val_sigma + 1e-12))
        t_nrmse = float(t_rmse / (test_sigma + 1e-12))
        print(f"    val_RMSE={v_rmse:.5f}  val_nRMSE={v_nrmse:.5f}")
        print(f"    test_RMSE={t_rmse:.5f} test_nRMSE={t_nrmse:.5f}")

        # Parse id parts for table
        id_core = stem[3:]
        name, norm, aug, tag = id_core.split("|")
        tag = _strip_run(tag)

        rows.append({
            "id": stem,
            "name": name,
            "norm": norm,
            "aug": aug,
            "tag": tag,
            "val_rmse": float(v_rmse),
            "val_nrmse": float(v_nrmse),
            "test_rmse": float(t_rmse),
            "test_nrmse": float(t_nrmse),
            "weight_path": str(wp),
        })

    # Save summary files in the same folder
    if rows:
        csv_path = out_dir / "single_results_evalonly.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows: w.writerow(r)
        (out_dir / "single_results_evalonly.json").write_text(json.dumps(rows, indent=2))
        print(f"\n[SAVED] {csv_path}")
        print(f"[SAVED] {out_dir/'single_results_evalonly.json'}")
    else:
        print("\n[WARN] No rows saved; did not find any valid weights/specs.")

if __name__ == "__main__":
    main()
