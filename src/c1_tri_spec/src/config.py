# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import os
import random
import numpy as np
import torch

# ============ Paths ============
# Precomputed dataset root. Each release has contrastChangeDetection_ch1.pt
# keys: 'X' (N,129,200), 'response_time' or 'rt_from_stimulus' (N,), 'subject' (N,)
ROOT = Path(os.getenv("PROJECT_ROOT", "."))  # can be repo root
PRECOMP_DIR    = Path(os.getenv("PRECOMP_DIR", "data/data_2s_epoch"))  # [release] absolute server path replaced
RESULTS_DIR    = Path("./results")
OUTPUT_DIRNAME = os.getenv("OUTPUT_DIRNAME", "C1_StageA")
OUT_DIR        = RESULTS_DIR / OUTPUT_DIRNAME
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Subject stats cache (computed automatically on first run)
SUBJECT_STATS_NPZ = RESULTS_DIR / "subject_stats.npz"
SUBJECT_LUT_JSON  = str(RESULTS_DIR / "subject_lut.json")

# ============ Data ============
N_CHANS = 129
N_TIMES = 200
SFREQ   = 100.0

# Which releases to include for training (monitoring uses R5 split or both)
TRAIN_RELEASES = ["R1","R2","R3","R4","R6","R7","R8","R9","R10","R11"]  # exclude R5
TEST_RELEASE   = "R5"

# R5 monitoring split
R5_MODE = "both"          # "split" (by subject into valid/test) or "both" (same set twice)
R5_VAL_FRAC = 0.5         # used only when R5_MODE="split"
INCLUDE_R5_IN_TRAIN = False

# DataLoader
BATCH_SIZE   = 256
NUM_WORKERS  = 8

# ============ Training ============
SEED = 42
LR = 3e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE   = 15
USE_AMP    = True
LOSS       = "mse"      # "mse" or "huber"
HUBER_DELTA = 1.0
ENABLE_EMA  = False
EMA_DECAY   = 0.999
OPTIM       = "adamw"   # default optimizer; can be overridden by spec

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============ Spectral defaults ============
# Generic bandpower frequency bins
BANDS_HZ = [(1,4),(4,8),(8,13),(13,30),(30,45)]
STFT_NFFT = 128
STFT_WIN  = 100
STFT_HOP  = 50

# SSVEP (CCD) narrow bands
SSVEP_FREQS = [20.0, 25.0]   # left=20Hz, right=25Hz
SSVEP_BW_HZ = 1.0            # +/-1Hz

# MI bands (mu/beta); lateralization is optional
MI_BANDS_HZ = [(8,13),(13,30)]
MI_LEFT_IDXS  = []  # e.g., [idx_of_C3, idx_of_CP3, ...]
MI_RIGHT_IDXS = []  # e.g., [idx_of_C4, idx_of_CP4, ...]

# ============ Stage sweeps ============
# Stage A: Tri-EEGNeX augmentation control (variable: cd/gn)
TRI_AUGS = [
    dict(chan_drop_p=0.0,  tmask_L=0,  gain_std=0.0),
    dict(chan_drop_p=0.10, tmask_L=0,  gain_std=0.0),
    dict(chan_drop_p=0.0,  tmask_L=0,  gain_std=0.02),
    dict(chan_drop_p=0.10, tmask_L=0,  gain_std=0.02),
]

# Stage B: spectral × normalization grid + modes
SPECTRAL_NORMS = ["none","z","train","z+subject","z+train","train+subject","tri"]
SPECTRAL_MODES = ["bandpower", "ssvep", "mi"]

# Stage D: tri_eegnex capacity/hparams sweep
D_CAP_WIDTHS = [64, 128, 256]
D_LRS        = [3e-4, 1e-3]
D_OPTIMS     = ["adamw", "adam"]

# ============ Utils ============
def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
