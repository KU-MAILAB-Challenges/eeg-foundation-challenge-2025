# -*- coding: utf-8 -*-
"""
Release-wise dataset builder for C1 with robust subject LUT:
- Train on non-R5 releases.
- R5 handling:
  * R5_MODE="split": subject-wise split into validation and test (disjoint).
  * R5_MODE="both" : the entire R5 is used twice (valid==test).
- Optional leakage: INCLUDE_R5_IN_TRAIN adds R5 to train set.

Each release folder contains: contrastChangeDetection_ch1.pt
keys: 'X' (N,129,200), 'response_time' or 'rt_from_stimulus' (N,), 'subject' (N,).
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, List
import json, numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ---------------- I/O helpers ----------------
def _torch_load_safe(p: Path):
    """Load .pt safely regardless of torch>=2.6 default `weights_only=True`."""
    import inspect, torch as _torch
    if "weights_only" in inspect.signature(_torch.load).parameters:
        return _torch.load(p, map_location="cpu", weights_only=False)
    return _torch.load(p, map_location="cpu")

def _load_release_pt(precomp_dir: Path, release: str) -> Dict[str, np.ndarray]:
    """Load one release blob and normalize keys to {'X','y','subject'}."""
    p = precomp_dir / release / "contrastChangeDetection_ch1.pt"
    obj = _torch_load_safe(p)
    if not isinstance(obj, dict):
        raise TypeError(f"{p} must be a dict; got {type(obj)}")
    to_np = lambda v: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    X = to_np(obj["X"])
    y = to_np(obj.get("response_time", obj.get("rt_from_stimulus")))
    s = to_np(obj["subject"])
    if y is None:
        raise KeyError(f"{p} has no response_time/rt_from_stimulus")
    m = ~np.isnan(y)
    s = s.astype(str)
    return {"X": X[m], "y": y[m].astype(float), "subject": s[m]}

def _concat(blobs: List[Dict[str,np.ndarray]]) -> Dict[str,np.ndarray]:
    X = np.concatenate([b["X"] for b in blobs], 0) if blobs else np.zeros((0,129,200), np.float32)
    y = np.concatenate([b["y"] for b in blobs], 0) if blobs else np.zeros((0,), np.float32)
    s = np.concatenate([b["subject"] for b in blobs], 0) if blobs else np.zeros((0,), str)
    return {"X": X, "y": y, "subject": s}

# ---------------- Dataset ----------------
class ArrayDS(Dataset):
    """Tensor dataset: returns (X, y, meta) with subject metadata tensor."""
    def __init__(self, X, y, s_int64):
        self.X = torch.from_numpy(X).float()                 # (N, 129, 200)
        self.y = torch.from_numpy(y).float().reshape(-1)     # (N,)
        self.s = torch.from_numpy(s_int64.astype(np.int64))  # (N,)
        assert self.X.shape[0] == self.y.shape[0] == self.s.shape[0]
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        return self.X[i], self.y[i], {"subject": self.s[i]}

# ---------------- Split helpers ----------------
def _split_r5_by_subject(r5: Dict[str,np.ndarray], val_frac: float, seed: int):
    rng = np.random.RandomState(seed)
    subjects = np.unique(r5["subject"])
    rng.shuffle(subjects)
    n = len(subjects)
    n_val = max(1, int(round(n * val_frac)))
    val_subj = set(subjects[:n_val])
    test_subj = set(subjects[n_val:])
    m_val  = np.isin(r5["subject"], list(val_subj))
    m_test = np.isin(r5["subject"], list(test_subj))
    return ({k: v[m_val] for k,v in r5.items()},
            {k: v[m_test] for k,v in r5.items()},
            (val_subj, test_subj))

# ---------------- LUT helpers ----------------
def _build_subject_lut(*dicts) -> dict:
    """Build {subject_string -> int_id} from provided dicts with 'subject' arrays."""
    all_labels = np.concatenate([d["subject"].astype(str) for d in dicts if d["subject"].size > 0], axis=0)
    uniq = np.unique(all_labels)
    return {lab: i for i, lab in enumerate(uniq)}

def _save_lut_json(lut: dict, path: Path):
    labels, ids = zip(*lut.items()) if lut else ([], [])
    path.write_text(json.dumps({"labels": list(labels), "ids": list(ids)}))

def _load_lut_json(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {lab: int(i) for lab, i in zip(d["labels"], d["ids"])}

def _ensure_lut_covers(lut: dict, labels: np.ndarray) -> int:
    added = 0
    cur_max = max(lut.values()) if lut else -1
    for lab in np.unique(labels.astype(str)):
        key = str(lab)
        if key not in lut:
            cur_max += 1
            lut[key] = cur_max
            added += 1
    return added

def _map_labels_to_ids_safe(labels: np.ndarray, lut: dict, lut_path: Path | None = None) -> np.ndarray:
    out = np.empty(labels.shape[0], dtype=np.int64)
    next_id = (max(lut.values()) + 1) if lut else 0
    grew = False
    for i, lab in enumerate(labels):
        key = str(lab)
        if key in lut:
            out[i] = lut[key]
        else:
            lut[key] = next_id
            out[i] = next_id
            next_id += 1
            grew = True
    if grew and lut_path is not None:
        _save_lut_json(lut, lut_path)
        print(f"[SUBJECT] LUT extended on-the-fly; now |LUT|={len(lut)}")
    return out

# ---------------- Collate ----------------
def _collate(batch):
    """Custom collate to ensure meta['subject'] -> (B,) int64 tensor."""
    xs, ys, metas = zip(*batch)
    X = torch.stack(xs, dim=0)                    # (B,C,T)
    y = torch.stack(ys, dim=0).view(-1)           # (B,)
    subj = torch.stack([m["subject"] for m in metas], dim=0).view(-1).to(torch.int64)
    return X, y, {"subject": subj}

# ---------------- Public: dataloaders ----------------
def get_dataloaders(config):
    """
    Build train/valid/test DataLoaders under monitoring choices:
      - R5_MODE == "split": R5 is split by subject into valid/test (disjoint).
      - R5_MODE == "both" : the entire R5 is used twice (valid == test).
      - INCLUDE_R5_IN_TRAIN: if True, R5 is also concatenated into training set (monitoring only).
    """
    # 1) Non-R5 -> base training
    non_r5 = [r for r in config.TRAIN_RELEASES if r != "R5"]
    blobs = [_load_release_pt(config.PRECOMP_DIR, r) for r in non_r5]
    train_base = _concat(blobs)

    # 2) R5 handling
    r5 = _load_release_pt(config.PRECOMP_DIR, "R5")
    mode = getattr(config, "R5_MODE", "split")
    if mode == "split":
        r5_val, r5_test, (Sval, Stest) = _split_r5_by_subject(r5, val_frac=config.R5_VAL_FRAC, seed=config.SEED)
    elif mode == "both":
        r5_val, r5_test, (Sval, Stest) = r5, r5, (set(np.unique(r5["subject"])), set(np.unique(r5["subject"])))
    else:
        raise ValueError(f"Unknown R5_MODE: {mode}")

    # 3) Optional leakage
    train_all = _concat([train_base, r5]) if getattr(config, "INCLUDE_R5_IN_TRAIN", False) else train_base

    # 4) SUBJECT STRING -> INT64 REINDEX with robust LUT (stage-scoped files)
    lut_path = Path(getattr(config, "SUBJECT_LUT_JSON", "subject_lut.json"))
    if lut_path.exists():
        lut = _load_lut_json(lut_path)
    else:
        lut = _build_subject_lut(train_all, r5_val, r5_test)

    needed = np.unique(np.concatenate([
        train_all["subject"].astype(str), r5_val["subject"].astype(str), r5_test["subject"].astype(str)
    ], axis=0))
    grew = _ensure_lut_covers(lut, needed)
    if grew:
        _save_lut_json(lut, lut_path)
        print(f"[SUBJECT] LUT pre-extended by {grew}; now |LUT|={len(lut)}")

    train_ids = _map_labels_to_ids_safe(train_all["subject"], lut, lut_path)
    val_ids   = _map_labels_to_ids_safe(r5_val["subject"],     lut, lut_path)
    test_ids  = _map_labels_to_ids_safe(r5_test["subject"],    lut, lut_path)

    train_all["subject"] = train_ids
    r5_val["subject"] = val_ids
    r5_test["subject"] = test_ids

    print(f"[SUBJECT] reindexed {len(lut)} unique subject labels to int IDs (0..{len(lut)-1})")
    print(f"[PRECOMP] train={train_all['X'].shape}, r5_val={r5_val['X'].shape}, r5_test={r5_test['X'].shape}")
    print(f"[R5] mode={mode} |Val subj|={len(Sval)} |Test subj|={len(Stest)} |Leak={getattr(config,'INCLUDE_R5_IN_TRAIN',False)}")

    # 5) Build loaders
    common = dict(num_workers=config.NUM_WORKERS, pin_memory=True,
                  collate_fn=_collate, persistent_workers=(config.NUM_WORKERS > 0), prefetch_factor=2)
    train_ds = ArrayDS(train_all["X"], train_all["y"], train_all["subject"])
    valid_ds = ArrayDS(r5_val["X"],    r5_val["y"],    r5_val["subject"])
    test_ds  = ArrayDS(r5_test["X"],   r5_test["y"],   r5_test["subject"])

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,  drop_last=True,  **common)
    valid_loader = DataLoader(valid_ds, batch_size=config.BATCH_SIZE, shuffle=False, drop_last=False, **common)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False, drop_last=False, **common)
    return train_loader, valid_loader, test_loader
