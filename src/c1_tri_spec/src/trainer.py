# -*- coding: utf-8 -*-
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from contextlib import nullcontext
from torch.amp import GradScaler as GradScalerNew  # new API
from torch.cuda.amp import GradScaler as GradScalerOld
from tqdm import tqdm
from typing import Union
ScalerT = Union[GradScalerNew, GradScalerOld]
from torch.nn.utils import clip_grad_norm_

# -------- AMP compatibility helpers --------
def _amp_autocast(enabled: bool):
    """Version-safe autocast context; prefer bf16 if supported."""
    if not enabled:
        return nullcontext()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    try:
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    except Exception:
        from torch.cuda.amp import autocast as autocast_old
        return autocast_old(dtype=dtype)

def _make_scaler(enabled_amp: bool) -> ScalerT:
    """GradScaler is useful for fp16, but not needed for bf16."""
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if enabled_amp and not use_bf16:
        try:
            return GradScalerNew("cuda", enabled=True)
        except Exception:
            return GradScalerOld(enabled=True)
    try:
        return GradScalerNew("cuda", enabled=False)
    except Exception:
        return GradScalerOld(enabled=False)

def _build_optimizer(model, cfg, spec):
    opt_name = spec.get("optim", getattr(cfg, "OPTIM", "adamw")).lower()
    lr = float(spec.get("lr", getattr(cfg, "LR", 3e-4)))
    wd = getattr(cfg, "WEIGHT_DECAY", 1e-4)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {opt_name}")

# -------- Loss --------
def _loss(preds, y, huber_delta=None):
    if huber_delta is None:
        return nn.functional.mse_loss(preds.view(-1), y.view(-1))
    return nn.functional.huber_loss(preds.view(-1), y.view(-1), delta=huber_delta)

# -------- EMA --------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if hasattr(v, "dtype") and v.dtype and v.dtype.is_floating_point}
    def update(self, model):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow and hasattr(v, "dtype") and v.dtype and v.dtype.is_floating_point:
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
    def apply_to(self, model):
        sd = model.state_dict()
        sd.update(self.shadow)
        model.load_state_dict(sd, strict=False)

# -------- Train/Eval --------
def train_one_epoch(loader, model, optimizer, device, scaler: ScalerT, use_amp: bool, 
                    ema: EMA | None, huber_delta: float | None = None, grad_clip: float = 0.0,):
    model.train()
    total_loss, sse, n = 0.0, 0.0, 0
    it = tqdm(loader, leave=False, desc="train", file=sys.stderr, disable=not sys.stderr.isatty())
    for X, y, meta in it:
        X = X.to(device).float()
        y = y.to(device).float()
        optimizer.zero_grad(set_to_none=True)

        with _amp_autocast(use_amp):
            preds = model(X, meta=meta)
            loss = _loss(preds, y, huber_delta=huber_delta)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip and grad_clip > 0:
                clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.detach()) * X.size(0)
        sse += float(((preds.view(-1) - y.view(-1))**2).sum().detach())
        n   += int(X.size(0))

    rmse = math.sqrt(sse / max(n,1)) if n > 0 else float("nan")
    return total_loss / max(n,1), rmse

@torch.no_grad()
def evaluate(loader, model, device, huber_delta: float | None = None):
    model.eval()
    total_loss, sse, n = 0.0, 0.0, 0
    ys, ps = [], []
    for X, y, meta in loader:
        X = X.to(device).float()
        y = y.to(device).float()
        preds = model(X, meta=meta)
        loss = nn.functional.mse_loss(preds.view(-1), y.view(-1)) if huber_delta is None \
            else nn.functional.huber_loss(preds.view(-1), y.view(-1), delta=huber_delta)
        total_loss += float(loss) * X.size(0)
        sse += float(((preds.view(-1) - y.view(-1))**2).sum())
        n   += int(X.size(0))
        ys.append(y.detach().cpu().numpy())
        ps.append(preds.detach().cpu().numpy().reshape(-1))
    rmse = math.sqrt(sse / max(n,1)) if n > 0 else float("nan")
    y_true = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=np.float32)
    y_pred = np.concatenate(ps, axis=0) if ps else np.zeros((0,), dtype=np.float32)
    return total_loss / max(n,1), rmse, y_true, y_pred

@torch.no_grad()
def predict(loader, model, device):
    model.eval(); outs = []
    for X, _, meta in loader:
        X = X.to(device).float()
        outs.append(model(X, meta=meta).detach().cpu().numpy().reshape(-1))
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,), dtype=np.float32)

def fit_single(model, loaders, cfg, save_path: Path, spec):
    print(f"=== Train [{spec.get('id','-')}] ===")
    a = spec.get("aug", {})
    tag = spec.get("spect_mode", "-") if spec.get("name")=="spectral" else "-"
    print("[RUN]",
          f"{spec.get('name','-')}",
          f"| norm={spec.get('norm', spec.get('dual_kind','-'))}",
          f"| aug(cd={a.get('chan_drop_p',0):.2f},tm={a.get('tmask_L',0)},gn={a.get('gain_std',0):.2f})",
          f"| seed={spec.get('seed','-')}",
          f"| ema={int(bool(spec.get('ema', False)))}",
          f"| tag={tag}")
    print("[SAVE_TO]", str(save_path))

    device = cfg.DEVICE
    model.to(device)
    opt    = _build_optimizer(model, cfg, spec)
    scaler = _make_scaler(cfg.USE_AMP)
    ema    = EMA(model, decay=getattr(cfg, "EMA_DECAY", 0.999)) if spec.get("ema", False) and getattr(cfg,"ENABLE_EMA",False) else None
    huber_delta = (cfg.HUBER_DELTA if getattr(cfg, "LOSS", "mse").lower() == "huber" else None)

    best_nrmse = float("inf")
    best_desc  = ""
    bad = 0
    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        tr_loss, tr_rmse = train_one_epoch(
            loaders["train"], model, opt, device, scaler, cfg.USE_AMP, ema, 
            huber_delta=huber_delta, grad_clip=getattr(cfg, "GRAD_CLIP", 0.0)
        )

        val_loss, val_rmse, yv, _ = evaluate(loaders["valid"], model, device, huber_delta=huber_delta)
        sigma_v = float(np.std(yv)) + 1e-12
        val_nrmse = float(val_rmse / sigma_v)

        # EMA eval
        use_ema = False
        if ema is not None:
            state_bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
            _, val_rmse_ema, yv2, _ = evaluate(loaders["valid"], model, device, huber_delta=huber_delta)
            sigma_v2 = float(np.std(yv2)) + 1e-12
            val_nrmse_ema = float(val_rmse_ema / sigma_v2)
            if val_nrmse_ema < val_nrmse:
                val_nrmse = val_nrmse_ema
                use_ema = True
            model.load_state_dict(state_bak)

        if val_nrmse < best_nrmse:
            best_nrmse = val_nrmse
            bad = 0
            if use_ema and ema is not None:
                ema.apply_to(model)
                out_path = save_path.with_name(save_path.stem + "_ema.pt")
                torch.save(model.state_dict(), str(out_path))
                print(f"[BEST↑] nRMSE={best_nrmse:.5f} | saved (EMA): {out_path}")
            else:
                torch.save(model.state_dict(), str(save_path))
                print(f"[BEST↑] nRMSE={best_nrmse:.5f} | saved: {save_path}")
            best_desc = "EMA" if use_ema else "RAW"
        else:
            bad += 1

        print(f"[Epoch {epoch:03d}] "
              f"train_RMSE={tr_rmse:.5f} | "
              f"val_RMSE={val_rmse:.5f} | "
              f"val_nRMSE={val_nrmse:.5f} (σ_val={sigma_v:.5f}) | "
              f"best_by_nRMSE={best_nrmse:.5f} [{best_desc}]",
              flush=True)

        if bad >= cfg.PATIENCE:
            break

    used_path = save_path.with_name(save_path.stem + "_ema.pt") \
        if (save_path.with_name(save_path.stem + "_ema.pt").exists()) else save_path
    return best_nrmse, tr_rmse, used_path

# ---------- Ensembles ----------
def _weighted_avg(preds_list, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    S = None
    for p, wi in zip(preds_list, w):
        S = p * wi if S is None else S + p * wi
    return S

def ensemble_search(top_specs, val_preds, test_preds, valrmse_map, top_k=12, max_combo=3,
                    diversity_only=False, arch_groups=None):
    from itertools import combinations
    ordered = sorted(top_specs, key=lambda s: valrmse_map[s["id"]])[:top_k]
    results = []
    def diverse(specs):
        if not diversity_only: return True
        gs = [arch_groups[s["id"]] for s in specs]
        return len(set(gs)) == len(gs)
    for r in [2,3]:
        if r > max_combo: continue
        for combo in combinations(ordered, r):
            if not diverse(combo): continue
            ids = [s["id"] for s in combo]
            rms = [valrmse_map[i] for i in ids]
            ws  = [1.0/(rm*rm) if rm>0 else 1.0 for rm in rms]
            vps = [val_preds[i] for i in ids]
            tps = [test_preds[i] for i in ids]
            results.append({"ids": ids, "weights": ws,
                            "val_pred": _weighted_avg(vps, ws),
                            "test_pred": _weighted_avg(tps, ws)})
    return results

def summarize_ensembles(ens, yv, yt):
    out = []
    sig_v = float(np.std(yv)) if yv.size>0 else 1.0
    sig_t = float(np.std(yt)) if yt.size>0 else 1.0
    for e in ens:
        vrmse = float(np.sqrt(np.mean((e["val_pred"] - yv)**2)))
        trmse = float(np.sqrt(np.mean((e["test_pred"] - yt)**2)))
        out.append({
            "ids": e["ids"],
            "weights": list(map(float, e["weights"])),
            "val_rmse": vrmse,
            "val_nrmse": (vrmse / (sig_v + 1e-12)),
            "test_rmse": trmse,
            "test_nrmse": (trmse / (sig_t + 1e-12)),
        })
    out = sorted(out, key=lambda d: d["val_rmse"])
    return out
