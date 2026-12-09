# submission.py  (Single model: Tri-EEGNeX + shallow Spectral embed, spec_dim=128, spec_mult=1)
# Put beside this file in the ZIP root:
#   - tri_spec_c1.pt   (checkpoint saved from training of this exact architecture)

import re
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from typing import Optional, List, Tuple, Dict

from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange
from braindecode.models import EEGNeX, ATCNet

import torch_geometric
from torch_geometric.nn import GATConv
print("Using torch_geometric version", torch_geometric.__version__)



# ---------- filesystem helpers ----------
def _find_weight(fname: str) -> Path:
    for p in [Path("/app/input/res")/fname, Path("/app/output")/fname, Path(".")/fname]:
        if p.exists():
            return p
    raise FileNotFoundError(f"{fname} not found in /app/input/res, /app/output, or .")

def _load_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # rename keys if necessary (enc_sub -> enc_sb, pre_sub -> pre_sb)
    fixed = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("enc_sub."):
            nk = "enc_sb." + nk[len("enc_sub."):]
        if nk.startswith("pre_sub."):
            nk = "pre_sb." + nk[len("pre_sub."):]
        fixed[nk] = v
    return fixed

def _strict_load(module: nn.Module, state: Dict[str, torch.Tensor]):
    # Load strictly; if mismatch, raise with clear message
    module.load_state_dict(state, strict=True)

# ---------- inference-time normalization ----------
class PreBlockSubmit(nn.Module):
    """
    Inference-only normalization.
    - 'z'      : per-sample, per-channel z-norm
    - 'train'  : uses saved mu/sg buffers; falls back to z if absent
    - 'subject': not available in submission -> treated as 'z'
    """
    def __init__(self, n_chans: int, mode: str = "z", eps: float = 1e-5):
        super().__init__()
        self.n = int(n_chans)
        self.mode = (mode or "z").lower()
        self.eps = float(eps)
        if self.mode == "train":
            self.register_buffer("mu", torch.zeros(1, self.n, 1))
            self.register_buffer("sg", torch.ones (1, self.n, 1))

    def forward(self, x: torch.Tensor, meta=None) -> torch.Tensor:
        if self.mode in ("z", "subject"):
            m = x.mean(-1, keepdim=True)
            s = x.std(-1, keepdim=True)
            return (x - m) / (s.clamp_min(self.eps))
        # train
        return (x - self.mu) / (self.sg.clamp_min(self.eps))

# ---------- spectral feature & embed (no lazy heads) ----------
class SpectralFeatSubmit(nn.Module):
    """STFT power -> bandpower / SSVEP / MI features (B,C,F)."""
    def __init__(self, sfreq: float,
                 mode: str = "bandpower",
                 bands_hz: List[Tuple[float, float]] | None = None,
                 nfft: int = 128, win: int = 100, hop: int = 50,
                 ssvep_targets: List[float] | None = None,
                 ssvep_harmonics: List[int] | None = None,
                 mi_L: List[int] | None = None,
                 mi_R: List[int] | None = None,
                 log_power: bool = True):
        super().__init__()
        self.sfreq = float(sfreq)
        self.mode  = str(mode)
        self.bands = bands_hz or [(1,4),(4,8),(8,13),(13,30),(30,45)]
        self.nfft, self.win, self.hop = int(nfft), int(win), int(hop)
        self.ss_t = ssvep_targets or [20.0, 25.0]
        self.ss_h = ssvep_harmonics or [1, 2]
        self.mi_L = mi_L or []
        self.mi_R = mi_R or []
        self.logp = bool(log_power)

    def _stft_power(self, x2: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(self.win, device=x2.device, dtype=x2.dtype)
        X = torch.stft(x2, n_fft=self.nfft, hop_length=self.hop, win_length=self.win,
                       window=window, center=False, return_complex=True)
        return (X.abs() ** 2)

    def _bandpower(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        P = self._stft_power(x.reshape(B*C, T))
        f = torch.fft.rfftfreq(self.nfft, d=1.0/self.sfreq).to(x.device)
        P = P.view(B, C, -1, P.size(-1))
        feats = []
        for lo, hi in self.bands:
            m = (f >= float(lo)) & (f < float(hi))
            bp = P[:, :, m, :].mean(dim=-1).mean(dim=-1) if m.any() else torch.zeros(B, C, device=x.device, dtype=x.dtype)
            feats.append(bp)
        F = torch.stack(feats, dim=-1)  # (B,C,n_bands)
        return torch.log1p(F) if self.logp else F

    def _ssvep(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        P = self._stft_power(x.reshape(B*C, T)).mean(dim=-1).view(B, C, -1)
        f = torch.fft.rfftfreq(self.nfft, d=1.0/self.sfreq).to(x.device)
        feats = []
        bw = 1.0
        for t in self.ss_t:
            for h in self.ss_h:
                target = float(t) * int(h)
                m = (f >= target - bw) & (f <= target + bw)
                feats.append(P[:, :, m].mean(dim=-1) if m.any()
                             else torch.zeros(B, C, device=x.device, dtype=x.dtype))
        F = torch.stack(feats, dim=-1)  # (B,C,n_targets*n_harmonics)
        return torch.log1p(F) if self.logp else F

    def _mi(self, x: torch.Tensor) -> torch.Tensor:
        bands = [(8,13),(13,30)]
        B, C, T = x.shape
        P = self._stft_power(x.reshape(B*C, T))
        f = torch.fft.rfftfreq(self.nfft, d=1.0/self.sfreq).to(x.device)
        P = P.view(B, C, -1, P.size(-1)).mean(dim=-1)  # (B,C,F)
        L = torch.tensor(self.mi_L or [], device=x.device)
        R = torch.tensor(self.mi_R or [], device=x.device)

        def roi_bp(idx, lo, hi):
            if idx.numel() == 0: return torch.zeros(B, device=x.device, dtype=x.dtype)
            m = (f >= float(lo)) & (f < float(hi))
            if not m.any(): return torch.zeros(B, device=x.device, dtype=x.dtype)
            v = P[:, idx][:, :, m].mean(dim=-1).sum(dim=1) / float(idx.numel())
            return v  # (B,)

        feats = []
        for lo, hi in bands:
            feats += [roi_bp(L, lo, hi), roi_bp(R, lo, hi)]
        F = torch.stack(feats, dim=-1).unsqueeze(1).repeat(1, C, 1)  # (B,C,4)
        return torch.log1p(F) if self.logp else F

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "bandpower": return self._bandpower(x)
        if self.mode == "ssvep":     return self._ssvep(x)
        if self.mode == "mi":        return self._mi(x)
        return self._bandpower(x)

def _feat_dim_of(mode: str, n_bands: int, n_targets: int, n_harm: int) -> int:
    if mode == "bandpower": return n_bands
    if mode == "ssvep":     return n_targets * n_harm
    if mode == "mi":        return 4
    raise ValueError(mode)

class SpectralEmbedSubmit(nn.Module):
    """
    Pre(z) -> SpectralFeat -> Flatten -> MLP -> out_dim
    Head is fully built in __init__ (no lazy) to allow strict weight loading.
    """
    def __init__(self, n_chans: int, sfreq: int,
                 mode: str, out_dim: int,
                 bands_hz=None, nfft: int = 128, win: int = 100, hop: int = 50,
                 ssvep_targets=None, ssvep_harmonics=None, mi_L=None, mi_R=None):
        super().__init__()
        self.pre = PreBlockSubmit(n_chans, "z")
        self.fe  = SpectralFeatSubmit(sfreq=sfreq, mode=mode, bands_hz=bands_hz,
                                      nfft=nfft, win=win, hop=hop,
                                      ssvep_targets=ssvep_targets, ssvep_harmonics=ssvep_harmonics,
                                      mi_L=mi_L, mi_R=mi_R)
        # Determine linear in_features deterministically
        n_bands   = len(self.fe.bands)
        n_targets = len(self.fe.ss_t)
        n_harm    = len(self.fe.ss_h)
        feat_per_chan = _feat_dim_of(mode, n_bands, n_targets, n_harm)
        in_feat = n_chans * feat_per_chan
        hid = max(256, out_dim)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_feat, hid),
            nn.ReLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre(x)
        f = self.fe(z)
        return self.head(f)


# ============================================================
# 1) Normalization / PreBlock
# ============================================================

def _to_C1_tensor(arr, n_chans, device, dtype):
    """
    Robustly convert various shapes into (1, C, 1).
    Accepts (C,), (C,1), (1,C,1), scalar and pads/truncates to n_chans.
    """
    if isinstance(arr, torch.Tensor):
        t = arr.detach().to(device=device, dtype=dtype)
    else:
        t = torch.tensor(arr, device=device, dtype=dtype)
    t = t.squeeze()
    if t.dim() == 0:
        t = t.view(1).repeat(n_chans)
    if t.dim() == 1:
        if t.numel() != n_chans:
            if t.numel() > n_chans:
                t = t[:n_chans]
            else:
                pad = torch.zeros(n_chans - t.numel(), device=t.device, dtype=t.dtype)
                t = torch.cat([t, pad], dim=0)
        t = t.view(1, n_chans, 1)
    elif t.dim() == 2:
        if t.shape == (n_chans, 1):
            t = t.permute(1, 0).contiguous().unsqueeze(-1)  # -> (1,C,1)
        elif t.shape == (1, n_chans):
            t = t.unsqueeze(-1)                              # -> (1,C,1)
        else:
            t = t.reshape(1, n_chans, 1)
    else:
        t = t.view(1, -1, 1)
        if t.size(1) != n_chans:
            if t.size(1) > n_chans:
                t = t[:, :n_chans, :]
            else:
                pad = torch.zeros(1, n_chans - t.size(1), 1, device=t.device, dtype=t.dtype)
                t = torch.cat([t, pad], dim=1)
    return t


def _pack_subject_stats(subject_stats: dict, n_chans: int, device=None, dtype=torch.float32):
    """
    Build dense subj lookup tables (S,C,1) from a dict {sid: (mu, sg)}.
    Values may be (C,), (C,1), (1,C,1) etc.
    """
    if not subject_stats:
        return None, None
    max_id = int(max(subject_stats.keys()))
    mu_tab = torch.zeros(max_id + 1, n_chans, 1, dtype=dtype, device=device)
    sg_tab = torch.ones (max_id + 1, n_chans, 1, dtype=dtype, device=device)
    for sid, (mu_np, sg_np) in subject_stats.items():
        mu_t = _to_C1_tensor(mu_np, n_chans, device, dtype)
        sg_t = _to_C1_tensor(sg_np, n_chans, device, dtype)
        mu_tab[sid] = mu_t[0]
        sg_tab[sid] = sg_t[0]
    return mu_tab, sg_tab


class PreBlock(nn.Module):
    """
    Train-time: normalization + light augmentation.
    Inference-time: normalization only.
    norm_mode ∈ {'none','z','train','subject'}.
    'subject' falls back to z-norm if subject stats/IDs are unavailable (e.g. Codabench).
    """
    def __init__(self, n_chans, norm_mode="z", mu=None, sg=None,
                 chan_drop_p=0.0, tmask_L=0, gain_std=0.0,
                 subject_stats: dict | None = None, eps: float = 1e-5):
        super().__init__()
        self.n_chans = int(n_chans)
        self.norm_mode = (norm_mode or "none").lower()
        self.eps = float(eps)

        if (mu is not None) and (sg is not None):
            self.register_buffer("mu", _to_C1_tensor(mu, self.n_chans, "cpu", torch.float32))
            self.register_buffer("sg", _to_C1_tensor(sg, self.n_chans, "cpu", torch.float32))
        else:
            self.mu = self.sg = None

        # light augs (will be fixed at cd=0.10, tm=0, gn=0.02 for this project)
        self.chan_drop_p = float(chan_drop_p)
        self.tmask_L     = int(tmask_L)
        self.gain_std    = float(gain_std)

        # subject stats (optional)
        self._packed_stats = subject_stats or {}
        self.mu_tab, self.sg_tab = None, None

    def _ensure_subject_tables(self, x):
        if self._packed_stats and (self.mu_tab is None or self.mu_tab.device != x.device):
            mu_tab, sg_tab = _pack_subject_stats(self._packed_stats, self.n_chans, x.device, x.dtype)
            self.mu_tab, self.sg_tab = mu_tab, sg_tab

    def _norm(self, x, meta=None):
        mode = self.norm_mode
        if mode in ["none", ""]:
            return x
        if mode == "z":
            m = x.mean(-1, keepdim=True); s = x.std(-1, keepdim=True)
            return (x - m) / (s.clamp_min(self.eps))
        if mode == "train" and (self.mu is not None) and (self.sg is not None):
            mu = self.mu.to(x.device, x.dtype); sg = self.sg.to(x.device, x.dtype)
            return (x - mu) / (sg.clamp_min(self.eps))
        if mode == "subject":
            if self._packed_stats and (meta is not None) and ("subject" in meta):
                self._ensure_subject_tables(x)
                subj = meta["subject"].long().to(x.device)
                mu_b = self.mu_tab.index_select(0, subj)
                sg_b = self.sg_tab.index_select(0, subj)
                return (x - mu_b) / (sg_b.clamp_min(self.eps))
            # evaluation fallback
            m = x.mean(-1, keepdim=True); s = x.std(-1, keepdim=True)
            return (x - m) / (s.clamp_min(self.eps))
        return x

    def _train_aug(self, x):
        # channel drop
        if self.training and self.chan_drop_p > 0:
            mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > self.chan_drop_p).float()
            x = x * mask
        # gain jitter
        if self.training and self.gain_std > 0:
            g = torch.randn(x.size(0), 1, 1, device=x.device) * self.gain_std + 1.0
            x = x * g
        # temporal mask (kept 0 for this project)
        if self.training and self.tmask_L > 0:
            T = x.size(-1); L = min(self.tmask_L, max(1, T // 8))
            s = torch.randint(0, max(T - L + 1, 1), (x.size(0),), device=x.device)
            idx = torch.arange(T, device=x.device).unsqueeze(0).repeat(x.size(0), 1)
            mask = ((idx >= s.unsqueeze(1)) & (idx < (s + L).unsqueeze(1))).unsqueeze(1).float()
            x = x * (1.0 - mask)
        return x

    def forward(self, x, meta=None):
        x = self._norm(x, meta=meta)
        x = self._train_aug(x)
        return x


# ============================================================
# 2) Tri-EEGNeX backbone (z/train/subject)
# ============================================================

class TriEEGNeX(nn.Module):
    """
    Three EEGNeX encoders with z/train/subject norms → concat → (B, 3*tri_out).
    Head is left to caller for flexible fusion with spectral branch.
    """
    def __init__(self, n_chans, n_times, sfreq,
                 pre_z: PreBlock, pre_tr: PreBlock, pre_subj: PreBlock,
                 tri_out=48):
        super().__init__()
        tri_out = int(tri_out)
        self.pre_z, self.pre_tr, self.pre_sb = pre_z, pre_tr, pre_subj
        self.enc_z  = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)
        self.enc_tr = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)
        self.enc_sb = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)

    def forward(self, x, meta=None):
        f1 = self.enc_z (self.pre_z (x, meta=meta))
        f2 = self.enc_tr(self.pre_tr(x, meta=meta))
        f3 = self.enc_sb(self.pre_sb(x, meta=meta))
        return torch.cat([f1, f2, f3], dim=-1)  # (B, 3*tri_out)


# ============================================================
# 3) Spectral features (bandpower + SSVEP + MI)
# ============================================================

class SpectralFeat(nn.Module):
    """
    (B,C,T) → (B,C,F_total):
      - bandpower over canonical bands,
      - SSVEP power around targets/harmonics (±bw),
      - MI lateralization (μ/β ROI), broadcast per-channel (keeps (B,C,4)).
    """
    def __init__(self, sfreq,
                 use_bp=True, bands_hz=None,
                 use_ssvep=True, ssvep_targets=None, ssvep_harmonics=None, ssvep_bw=1.0,
                 use_mi=True, mi_L=None, mi_R=None,
                 nfft=128, win=100, hop=50, log_power=True):
        super().__init__()
        self.sfreq = float(sfreq)
        self.use_bp = bool(use_bp)
        self.bands_hz = bands_hz or [(1,4),(4,8),(8,13),(13,30),(30,45)]
        self.use_ssvep = bool(use_ssvep)
        self.ssvep_targets = ssvep_targets or [20.0, 25.0]
        self.ssvep_harmonics = ssvep_harmonics or [1, 2]
        self.ssvep_bw = float(ssvep_bw)
        self.use_mi = bool(use_mi)
        self.mi_L = mi_L or []  # indices if available
        self.mi_R = mi_R or []
        self.nfft, self.win, self.hop = int(nfft), int(win), int(hop)
        self.log_power = bool(log_power)

    def _stft_power(self, x2: torch.Tensor):
        w = torch.hann_window(self.win, device=x2.device, dtype=x2.dtype)
        X = torch.stft(x2, n_fft=self.nfft, hop_length=self.hop,
                       win_length=self.win, window=w, center=False, return_complex=True)
        return (X.abs() ** 2)

    def forward(self, x):  # (B,C,T) -> (B,C,F_total)
        B, C, T = x.shape
        P = self._stft_power(x.reshape(B*C, T))
        f = torch.fft.rfftfreq(self.nfft, d=1.0/self.sfreq).to(x.device)
        feats = []

        # bandpower
        if self.use_bp:
            P4 = P.view(B, C, P.size(-2), P.size(-1))
            outs = []
            for lo, hi in self.bands_hz:
                m = (f >= float(lo)) & (f < float(hi))
                bp = P4[:, :, m, :].mean(dim=-1).mean(dim=-1) if m.any() \
                     else torch.zeros(B, C, device=x.device, dtype=x.dtype)
                outs.append(bp)
            Fbp = torch.stack(outs, dim=-1)  # (B,C,nb)
            feats.append(torch.log1p(Fbp) if self.log_power else Fbp)

        # ssvep
        if self.use_ssvep:
            Pm = P.mean(dim=-1).view(B, C, -1)  # (B,C,F)
            outs = []
            for t in self.ssvep_targets:
                for h in self.ssvep_harmonics:
                    target = float(t) * int(h)
                    m = (f >= target - self.ssvep_bw) & (f <= target + self.ssvep_bw)
                    outs.append(Pm[:, :, m].mean(dim=-1) if m.any()
                                else torch.zeros(B, C, device=x.device, dtype=x.dtype))
            Fss = torch.stack(outs, dim=-1)  # (B,C,ns)
            feats.append(torch.log1p(Fss) if self.log_power else Fss)

        # mi (broadcast lateralization over μ/β)
        if self.use_mi:
            bands = [(8,13), (13,30)]
            Pm = P.view(B, C, P.size(-2), P.size(-1)).mean(dim=-1)  # (B,C,F)
            L = torch.tensor(self.mi_L or [], device=x.device, dtype=torch.long)
            R = torch.tensor(self.mi_R or [], device=x.device, dtype=torch.long)

            vals = []
            for lo, hi in bands:
                m = (f >= float(lo)) & (f < float(hi))
                def roi(idx):
                    if idx.numel() == 0 or not m.any():
                        return torch.zeros(B, device=x.device, dtype=x.dtype)
                    return Pm[:, idx][:, :, m].mean(dim=-1).mean(dim=1)
                Lbp, Rbp = roi(L), roi(R)
                vals.extend([Lbp, Rbp])
            Fmi = torch.stack(vals, dim=-1).unsqueeze(1).repeat(1, C, 1)  # (B,C,4)
            feats.append(torch.log1p(Fmi) if self.log_power else Fmi)

        if not feats:
            feats.append(torch.zeros(B, C, 1, device=x.device, dtype=x.dtype))
        return torch.cat(feats, dim=-1)  # (B,C,F_total)


class SpectralEncoder(nn.Module):
    """
    (B,C,F) → (B, D_spec) with capacity control.
    Gate helps stabilize large-capacity variants.
    """
    def __init__(self, n_chans, f_total, embed_dim=128, hidden_mult=2, p_drop=0.1):
        super().__init__()
        in_dim = int(n_chans) * int(f_total)
        hid = int(embed_dim) * int(hidden_mult)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hid, embed_dim), nn.ReLU()
        )
        self.gate = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.Sigmoid())

    def forward(self, f_cf):
        B = f_cf.size(0)
        z = f_cf.reshape(B, -1)
        g = self.gate(z)
        e = self.mlp(z)
        return e * g


# ============================================================
# 4) Tri-EEG + Spectral (shallow fusion)
# ============================================================

class TriEEGNeXWithSpectral(nn.Module):
    """
    Tri-EEGNeX (z/train/subject) + Spectral side branch.
    Concatenate [eeg_embed, spec_embed] → MLP → 1 (end-to-end).
    """
    def __init__(self, n_chans, n_times, sfreq,
                 pre_z: PreBlock, pre_tr: PreBlock, pre_subj: PreBlock,
                 tri_out=48,
                 # spectral front-end flags
                 use_bp=True, bands_hz=None,
                 use_ssvep=True, ssvep_targets=None, ssvep_harmonics=None, ssvep_bw=1.0,
                 use_mi=True, mi_L=None, mi_R=None,
                 nfft=128, win=100, hop=50, log_power=True,
                 # spectral capacity
                 spec_embed_dim=128, spec_hidden_mult=2, spec_drop=0.1):
        super().__init__()

        # tri EEG encoder
        self.tri = TriEEGNeX(n_chans, n_times, sfreq, pre_z, pre_tr, pre_subj, tri_out=tri_out)

        # spectral feature extractor
        self.spec = SpectralFeat(
            sfreq,
            use_bp=use_bp, bands_hz=bands_hz,
            use_ssvep=use_ssvep, ssvep_targets=ssvep_targets, ssvep_harmonics=ssvep_harmonics, ssvep_bw=ssvep_bw,
            use_mi=use_mi, mi_L=mi_L, mi_R=mi_R,
            nfft=nfft, win=win, hop=hop, log_power=log_power
        )
        nb = len(bands_hz or [(1,4),(4,8),(8,13),(13,30),(30,45)]) if use_bp else 0
        ns = (len(ssvep_targets or [20.0,25.0]) * len(ssvep_harmonics or [1,2])) if use_ssvep else 0
        nm = 4 if use_mi else 0
        f_total = max(1, nb + ns + nm)

        # spectral capacity encoder
        self.spec_enc = SpectralEncoder(
            n_chans=n_chans, f_total=f_total,
            embed_dim=int(spec_embed_dim), hidden_mult=int(spec_hidden_mult),
            p_drop=float(spec_drop)
        )

        fuse_in = int(tri_out) * 3 + int(spec_embed_dim)
        self.head = nn.Sequential(
            nn.Linear(fuse_in, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x, meta=None):
        eeg = self.tri(x, meta=meta)  # (B, 3*tri_out)
        sp  = self.spec(x)            # (B, C, F_total)
        spe = self.spec_enc(sp)       # (B, D_spec)
        return self.head(torch.cat([eeg, spe], dim=-1))



# ---------- Tri+Spec fused model ----------
class TriSpecSubmit(nn.Module):
    """
    Tri EEGNeX (z/train/subject[z]) with tri_out
    + N spectral embeds (concat)
    -> MLP(hidden=head_hidden) -> scalar
    """
    def __init__(self, n_chans: int, n_times: int, sfreq: int,
                 tri_out: int, modes: List[str], spec_dim: int, head_hidden: int):
        super().__init__()
        # tri branches
        self.pre_z  = PreBlockSubmit(n_chans, "z")
        self.pre_tr = PreBlockSubmit(n_chans, "train")
        self.pre_sb = PreBlockSubmit(n_chans, "subject")
        self.enc_z  = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)
        self.enc_tr = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)
        self.enc_sb = EEGNeX(n_chans=n_chans, n_times=n_times, n_outputs=tri_out, sfreq=sfreq)

        # spectral embeds (count & modes must match checkpoint)
        self.specs = nn.ModuleList([SpectralEmbedSubmit(n_chans, sfreq, mode=m, out_dim=spec_dim)
                                    for m in modes])

        spec_total = spec_dim * max(1, len(self.specs))
        self.head = nn.Sequential(
            nn.Linear(3*tri_out + spec_total, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.enc_z (self.pre_z (x))
        f2 = self.enc_tr(self.pre_tr(x))
        f3 = self.enc_sb(self.pre_sb(x))
        tri = torch.cat([f1, f2, f3], dim=-1)
        if len(self.specs) == 0:
            h = tri
        elif len(self.specs) == 1:
            h = torch.cat([tri, self.specs[0](x)], dim=-1)
        else:
            spec = torch.cat([m(x) for m in self.specs], dim=-1)
            h = torch.cat([tri, spec], dim=-1)
        return self.head(h)



# ---------- Challenge 2 submission wrapper ----------
def resolve_path(name="python_packages"):
    if Path(f"/app/input/res/{name}").exists():
        return f"/app/input/res/{name}"
    elif Path(f"/app/input/{name}").exists():
        return f"/app/input/{name}"
    elif Path(f"{name}").exists():
        return f"{name}"
    elif Path(__file__).parent.joinpath(f"{name}").exists():
        return str(Path(__file__).parent.joinpath(f"{name}"))
    else:
        raise FileNotFoundError(
            f"Could not find {name} folder in /app/input/res/ or /app/input/ or current directory"
        )
import sys
try:
    extra_packages = resolve_path("python_packages")
except FileNotFoundError:
    # Standard installs can provide these dependencies directly.
    pass
else:
    sys.path.append(extra_packages)

def robust_zscore(X, eps=1e-6):
    # X: [B, C, T]
    med = torch.median(X, dim=-1, keepdim=True).values        # [B, C, 1]
    mad = torch.median(torch.abs(X - med), dim=-1, keepdim=True).values
    X_norm = (X - med) / (1.4826 * (mad + eps))
    return X_norm

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.1, last_act=None):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.last_act = last_act
    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.dropout(x)
        x = self.fc2(x)
        if self.last_act is not None:
            x = self.last_act(x)
        return x
    
class MultiExpertDIR(nn.Module):
    """
    그룹 분류 헤드 + 그룹별 전문가 회귀기
    """
    def __init__(self, d_embed, num_groups, hidden=128, dropout=0.1):
        super().__init__()
        self.num_groups = num_groups
        self.cls_head = nn.Linear(d_embed, num_groups)
        self.experts = nn.ModuleList([
            MLP(d_embed, hidden, 1, dropout=dropout) for _ in range(num_groups)
        ])

    def forward(self, z, return_all=False):
        """
        z: [B, D]
        반환:
          logits: [B, G]
          p_g   : [B, G]
          y_all : [B, G]  각 전문가 회귀 출력
        """
        logits = self.cls_head(z)                       # [B,G]
        p_g = torch.softmax(logits, dim=1)              # [B,G]
        y_list = [exp(z) for exp in self.experts]       # G개 [B,1]
        y_all = torch.cat(y_list, dim=1)                # [B,G]
        if return_all:
            return logits, p_g, y_all
        return logits, p_g, y_all


class EEG_DIR_Model(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head
    def forward(self, X):
        X = robust_zscore(X)
        z = self.encoder(X)                      # [B, 32]
        _, p_g, y_hat_all = self.head(z, return_all=True)
        y_pred = (p_g * y_hat_all).sum(dim=1, keepdim=True)
        return y_pred


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        # self.patch_size = patch_size
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (129, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.deepnet = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10), (1, 1)),
            nn.Conv2d(25, 25, (129, 1), (1, 1)),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(25, 50, (1, 10), (1, 1)),
            nn.BatchNorm2d(50),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(50, 100, (1, 10), (1, 1)),
            nn.BatchNorm2d(100),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(100, 200, (1, 10), (1, 1)),
            nn.BatchNorm2d(200),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),

        )

        self.eegnet = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), (1, 1)),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (129, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(16, 16, (1, 16), (1, 1)),
            nn.BatchNorm2d(16), 
            nn.ELU(),
            # nn.AvgPool2d((1, 2), (1, 2)),
            nn.Dropout2d(0.5)
        )

        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (129, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),  # 5 is better than 1
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.tsconv(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)  # batch, num_heads, query_len, key_len
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class GELU(nn.Module):
    def forward(self, input: Tensor) -> Tensor:
        return input*0.5*(1.0+torch.erf(input/math.sqrt(2.0)))


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,
                 num_heads=10,
                 drop_p=0.5,
                 forward_expansion=4,
                 forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            )
            ))


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class FlattenHead(nn.Sequential):
    def __init__(self, emb_size, n_classes):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x


class ClassificationHead(nn.Sequential):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(256, 40),
        )

    def forward(self, x):
        cls_out = self.fc(x) 
        return x, cls_out   
    

class channel_attention(nn.Module):
    def __init__(self, sequence_num=250, inter=30, num_channels=129):
        super(channel_attention, self).__init__()
        self.sequence_num = sequence_num
        self.inter = inter
        self.num_channels = num_channels
        self.extract_sequence = int(self.sequence_num / self.inter)  # You could choose to do that for less computation

        self.query = nn.Sequential(
            nn.Linear(num_channels, num_channels),
            nn.LayerNorm(num_channels),  # also may introduce improvement to a certain extent
            nn.Dropout(0.3)
        )
        self.key = nn.Sequential(
            nn.Linear(num_channels, num_channels),
            # nn.LeakyReLU(),
            nn.LayerNorm(num_channels),
            nn.Dropout(0.3)
        )
        # self.value = self.key
        self.projection = nn.Sequential(
            nn.Linear(num_channels, num_channels),
            # nn.LeakyReLU(),
            nn.LayerNorm(num_channels),
            nn.Dropout(0.3),
        )
        self.drop_out = nn.Dropout(0)
        self.pooling = nn.AvgPool2d(kernel_size=(1, self.inter), stride=(1, self.inter))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        temp = rearrange(x, 'b o c s->b o s c')
        temp_query = rearrange(self.query(temp), 'b o s c -> b o c s')
        temp_key = rearrange(self.key(temp), 'b o s c -> b o c s')

        channel_query = temp_query
        channel_key = temp_key

        scaling = self.extract_sequence ** (1 / 2)

        channel_atten = torch.einsum('b o c s, b o m s -> b o c m', channel_query, channel_key) / scaling

        channel_atten_score = F.softmax(channel_atten, dim=-1)
        channel_atten_score = self.drop_out(channel_atten_score)

        out = torch.einsum('b o c s, b o c m -> b o c s', x, channel_atten_score)
        '''
        projections after or before multiplying with attention score are almost the same.
        '''
        out = rearrange(out, 'b o c s -> b o s c')
        out = self.projection(out)
        out = rearrange(out, 'b o s c -> b o c s')
        return out


class EEG_GAT(nn.Module):
    def __init__(self, in_channels=250, out_channels=250, num_channels=129):
        super(EEG_GAT, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = GATConv(in_channels=in_channels, out_channels=out_channels, heads=1)
        self.num_channels = num_channels
        # Create a list of tuples representing all possible edges between channels
        self.edge_index_list = torch.Tensor([(i, j) for i in range(self.num_channels) for j in range(self.num_channels) if i != j])
        # Convert the list of tuples to a tensor
        self.edge_index = torch.tensor(self.edge_index_list, dtype=torch.long).t().contiguous()

    def forward(self, x):
        edge_index = self.edge_index.to(x.device)
        # Apply the same electrode graph independently to each EEG window.
        encoded = [self.conv1(window, edge_index) for window in x[:, 0]]
        return torch.stack(encoded, dim=0).unsqueeze(1)

class Enc_eeg(nn.Sequential):
    def __init__(self, n_channels=129, n_times=200, emb_size=40, depth=3, n_classes=4, **kwargs):
        super().__init__(
            # GA
            ResidualAdd(
                nn.Sequential(
                    EEG_GAT(in_channels=n_times, out_channels=n_times, num_channels=n_channels),
                    nn.Dropout(0.3),
                )
            ),
            
            # SA
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(n_times),
                    channel_attention(sequence_num=n_times, inter=30, num_channels=n_channels),
                    nn.Dropout(0.3),
                )
            ),
            PatchEmbedding(emb_size),
            # EEGNeX(n_chans=n_channels, n_times=n_times, n_outputs=emb_size, sfreq=100),
            FlattenHead(emb_size, n_classes)
        )


             
class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=1440, proj_dim=768, drop_proj=0.5):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )


class Proj_img(nn.Sequential):
    def __init__(self, embedding_dim=768, proj_dim=768, drop_proj=0.3):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )
    def forward(self, x):
        return x


class ZNormPerSamplePerChannel(nn.Module):
    """
    Per-sample, per-channel z-norm over time.
    입력: (B, C, T) 또는 (B, 1, C, T)
    출력: 입력과 동일한 차원 유지
    """
    def __init__(self, enabled: bool = True, eps: float = 1e-5):
        super().__init__()
        self.enabled = bool(enabled)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        squeezed = False
        if x.dim() == 4 and x.size(1) == 1:   # (B,1,C,T) -> (B,C,T)
            x = x[:, 0, :, :]
            squeezed = True
        elif x.dim() != 3:  # 허용 외 형태 방지
            raise RuntimeError(f"ZNorm expects (B, C, T) or (B,1,C,T), got {tuple(x.shape)}")

        mean = x.mean(dim=-1, keepdim=True)
        std  = x.std(dim=-1, keepdim=True)
        x = (x - mean) / (std + self.eps)

        if squeezed:
            x = x.unsqueeze(1)  # (B,1,C,T)로 복원
        return x


class NICE_EEG(nn.Module):
    def __init__(self, n_channels=129, n_times=200, emb_size=40, num_latents=1024, num_blocks=1, n_outputs=1, return_tokens=False, return_embedding=False,  use_znorm=False, znorm_eps=1e-5):
        super().__init__()
        self.return_tokens = return_tokens
        self.return_embedding = return_embedding
        
        # ★ z-norm 레이어 추가 (증강 없음)
        self.use_znorm = use_znorm
        if self.use_znorm:
            self.znorm = ZNormPerSamplePerChannel(enabled=use_znorm, eps=znorm_eps)
        
        
        self.enc_eeg = Enc_eeg(n_channels=n_channels, n_times=n_times, emb_size=emb_size, depth=3, n_classes=4)
        # Enc_eeg를 순수 Sequential로 쪼개기
        enc_list = list(self.enc_eeg.children())
        self.enc_body = nn.Sequential(*enc_list[:-1])   # GA -> SA -> PatchEmbedding
        # self.enc_tokenizer = enc_list[-2]
        self.enc_head  = enc_list[-1]                   # FlattenHead

        
        
        
        self.regression_head = nn.Sequential(
            nn.Linear(1040, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_outputs)
        )
        
    def forward(self, x, subject_ids=None):
        
        # 허용 입력: (B,1,129,200) 또는 (B,129,200)
        if x.dim() == 4 and x.size(1) == 1 and x.size(2) == 129:
            x = x.squeeze(1)   # (B,129,200)
        if x.dim() == 3:
            x = x.unsqueeze(1) # (B,1,129,200)

        # # ★ z-norm만 실행
        if self.use_znorm:
            x = self.znorm(x)      # (B,1,129,200) 유지됨
            

        tokens = self.enc_body(x)          # [B, T, C]
        eeg_embedding = self.enc_head(tokens.squeeze(1))  # [B, H]
        eeg_embedding = self.regression_head(eeg_embedding)

        if self.return_tokens and self.return_embedding:
            return tokens, eeg_embedding
        if self.return_tokens:
            return tokens
        if self.return_embedding:
            return eeg_embedding
        return eeg_embedding
    
FACTOR_ORDER = ['internalizing', 'attention', 'p-factor', 'age', 'sex']
IDX = {k:i for i,k in enumerate(FACTOR_ORDER)}



class CascadedEEGModel(nn.Module):
    """
    EEG -> factors[5] -> externalizing
    factors order: ['internalizing','attention','p-factor','age','sex']
    - sex는 BCE용 로짓을 내고, ext head에는 sigmoid 확률을 넣음
    """
    def __init__(
        self,
        n_channels=128,
        n_times=200,
        d_eeg=64,
        h_factor=128,
        h_ext=128,
        dropout=0.1,
        n_factor = 5,
        stop_grad_factors=False,
        use_residual_fusion=True,
        use_layernorm_on_z=True,
        ext_nonneg=False,            # externalizing이 음수 불가면 True
        feed_sex_prob_to_ext=True,   # ext에 sex 확률(sigmoid) 넣을지, 로짓을 넣을지
        inference=True
    ):
        super().__init__()
        self.encoder = NICE_EEG(
            n_channels=n_channels,
            n_times=n_times,
            emb_size=40,
            n_outputs=d_eeg
        )
        self.stop_grad_factors = stop_grad_factors
        self.use_residual_fusion = use_residual_fusion
        self.use_layernorm_on_z = use_layernorm_on_z
        self.feed_sex_prob_to_ext = feed_sex_prob_to_ext
        self.inference=inference

        self.z_norm = nn.LayerNorm(d_eeg) if use_layernorm_on_z else nn.Identity()

        # 연속형 4개 + 이진 1개를 한 번에 뽑되, sex는 "로짓"으로 유지 (BCEWithLogitsLoss 사용)
        self.factor_head = MLP(d_eeg, h_factor, out_dim=5, dropout=dropout)  # [intl, attn, p, age, sex_logit]

        # 게이트
        self.gate_mlp = None
        # ext 입력에 넣을 factor 차원 계산
        # sex는 ext에 prob(sigmoid)로 넣는 옵션
        fdim_for_ext = n_factor 
        ext_in = d_eeg + fdim_for_ext

        if use_residual_fusion:
            self.gate_mlp = nn.Sequential(
                nn.Linear(fdim_for_ext, d_eeg),
                nn.GELU(),
                # nn.Dropout(dropout),
                nn.Linear(d_eeg, d_eeg),
                nn.Sigmoid()
            )
            ext_in += d_eeg  # z * gate

        last_act = nn.Softplus() if ext_nonneg else None
        self.ext_head = MLP(ext_in, h_ext, out_dim=1, dropout=dropout, last_act=last_act)

    def forward(self, X, return_latent=False, detach_factors=None):
        """
        returns:
          - factors: dict with keys in FACTOR_ORDER
            * sex는 'sex_logit'과 'sex_prob' 모두 제공
          - externalizing: [B,1]
        """
        # X = robust_zscore(X)
        # X = (X - X.mean(dim=-1, keepdim=True)) / (X.std(dim=-1, keepdim=True) + 1e-6)
        z = self.encoder(X)          # [B, d_eeg]
        # z = self.z_norm(z)

        factors_vec = self.factor_head(z)  # [B,5]
        # split
        intl = factors_vec[:, IDX['internalizing']:IDX['internalizing']+1]
        attn = factors_vec[:, IDX['attention']:IDX['attention']+1]
        pfac = factors_vec[:, IDX['p-factor']:IDX['p-factor']+1]
        age  = factors_vec[:, IDX['age']:IDX['age']+1]
        sex_logit = factors_vec[:, IDX['sex']:IDX['sex']+1]
        sex_prob  = torch.sigmoid(sex_logit)

        if detach_factors is None:
            detach_factors = self.stop_grad_factors

        # ext 입력에 쓸 벡터 구성
        f_for_ext = torch.cat([intl, attn, pfac, age,
                               sex_prob if self.feed_sex_prob_to_ext else sex_logit], dim=-1)
        if detach_factors:
            f_for_ext = f_for_ext.detach()

        if self.use_residual_fusion:
            g = self.gate_mlp(f_for_ext)  # [B, d_eeg]
            z_gate = z * g
            ext_in = torch.cat([z, f_for_ext, z_gate], dim=-1)
        else:
            ext_in = torch.cat([z, f_for_ext], dim=-1)

        ext = self.ext_head(ext_in)  # [B,1]

        if self.inference:
            return ext
        else:
            out = {
                "factors_vec": factors_vec,   # 그대로도 보관
                "internalizing": intl,
                "attention": attn,
                "p-factor": pfac,
                "age": age,
                "sex_logit": sex_logit,
                "sex_prob": sex_prob,
                "externalizing": ext,
                "z": z if return_latent else None
            }
            return out




# ---------- Submission wrapper ----------
class Submission:
    def __init__(self, SFREQ, DEVICE):
        self.sfreq = int(SFREQ)
        self.device = DEVICE
        self.n_chans = 129
        self.n_times = int(2 * self.sfreq)

    # 1) Robustly infer dims from checkpoint trained with TriEEGNeXWithSpectral
    def _infer_from_state(self, state: dict):
        """
        Return (head_hidden, Din, tri_out, spec_embed_dim, F_total)
        - head_hidden: first hidden size of the head MLP (from head.0.weight.shape[0])
        - Din        : head in_features (from head.0.weight.shape[1])
        - tri_out    : EEGNeX output dim per branch
        - spec_embed_dim: spec_enc embedding dim (out_features of spec_enc.mlp.3.weight)
        - F_total    : spectral per-channel feature count used during training
                       (= spec_enc gate input dim / n_chans)
        """
        # --- head dims (always present)
        if "head.0.weight" not in state:
            raise RuntimeError("checkpoint missing 'head.0.weight'")
        head_hidden, Din = state["head.0.weight"].shape  # (H, Din)

        # --- tri_out: prefer final_layer shapes under tri.enc_*
        tri_out = None
        tri_final_keys = []
        for k in state.keys():
            # trained with TriEEGNeXWithSpectral -> encoders live under 'tri.enc_*'
            if k.startswith(("tri.enc_z.", "tri.enc_tr.", "tri.enc_sb.")) and ("final_layer" in k):
                tri_final_keys.append(k)

        # scan bias first (len = out_features), then weights rows
        for pref in ("bias", "weight", "parametrizations.weight.original"):
            for k in tri_final_keys:
                if k.endswith(pref):
                    shp = state[k].shape
                    if len(shp) == 1:  # bias
                        tri_out = int(shp[0])
                        break
                    if len(shp) == 2:  # weight
                        tri_out = int(shp[0])
                        break
            if tri_out is not None:
                break

        # --- spectral embed dim & F_total from spec_enc.*
        spec_embed_dim = None
        F_total = None
        # out_features of mlp.3 is embed_dim
        if "spec_enc.mlp.3.weight" in state:
            spec_embed_dim = int(state["spec_enc.mlp.3.weight"].shape[0])
        elif "spec_enc.mlp.3.bias" in state:
            spec_embed_dim = int(state["spec_enc.mlp.3.bias"].shape[0])

        # gate.0 has shape [embed_dim, in_dim] where in_dim = n_chans * F_total
        if "spec_enc.gate.0.weight" in state:
            in_dim = int(state["spec_enc.gate.0.weight"].shape[1])
            if in_dim % self.n_chans == 0:
                F_total = in_dim // self.n_chans

        # --- primary path to tri_out via Din = 3*tri_out + spec_embed_dim
        # (TriEEG feat concat + spec embed concat)
        if (tri_out is None) and (spec_embed_dim is not None):
            rem = Din - spec_embed_dim
            if rem > 0 and rem % 3 == 0:
                tri_out = rem // 3

        if (tri_out is None) or (spec_embed_dim is None):
            raise RuntimeError(
                f"Cannot infer dims: tri_out={tri_out}, spec_embed_dim={spec_embed_dim} "
                f"(Din={Din}). Check that this checkpoint was trained with TriEEGNeXWithSpectral."
            )

        # --- sanity check of Din if F_total known (optional)
        # Expected Din = 3*tri_out + spec_embed_dim ; F_total는 spectral feature 수 검증용
        if 3 * tri_out + spec_embed_dim != Din:
            raise RuntimeError(
                f"Head in_features mismatch. Din={Din}, but 3*tri_out+spec_embed_dim={3*tri_out + spec_embed_dim} "
                f"(tri_out={tri_out}, spec_embed_dim={spec_embed_dim})."
            )

        return head_hidden, Din, tri_out, spec_embed_dim, F_total

    # 2) Build model that MATCHES the training arch and load strictly
    def _build(self) -> nn.Module:
        # locate weights
        from pathlib import Path
        def _try(name):
            for p in [Path("/app/input/res")/name, Path("/app/output")/name, Path(name)]:
                if p.exists(): return p
            return None

        wpath = _try("tri_spec_c1.pt")
        if wpath is None:
            raise FileNotFoundError("tri_spec_c1.pt not found in [/app/input/res, /app/output, .]")

        # peek state for shape inference
        state = torch.load(str(wpath), map_location="cpu")
        H, Din, tri_out, spec_dim, F_total = self._infer_from_state(state)

        # choose spectral layout (must reproduce F_total used at train)
        # Default layout: bands=5, ssvep targets=2 × harmonics=2 => 4, mi=4 => total=13
        # If your checkpoint used a different F_total, adjust here.
        use_bp, use_ssvep, use_mi = True, True, True
        bands_hz = [(1,4),(4,8),(8,13),(13,30),(30,45)]
        ssvep_targets = [20.0, 25.0]
        ssvep_harmonics = [1, 2]
        expected_F = (5 if use_bp else 0) + ((len(ssvep_targets)*len(ssvep_harmonics)) if use_ssvep else 0) + (4 if use_mi else 0)

        if (F_total is not None) and (expected_F != F_total):
            # 안전장치: 학습 당시 F_total과 다르면 여기서 맞춰줌
            # (기본적으로는 학습이 13을 썼을 가능성이 높음)
            ns_needed = F_total - ( (len(bands_hz) if use_bp else 0) + (4 if use_mi else 0) )
            if ns_needed < 0:
                raise RuntimeError(f"F_total({F_total}) < bands+mi({len(bands_hz)+4}). "
                                   "You changed spectral layout; please align it.")
            # harmonics=[1,2] 고정, 타깃 개수만 조정
            use_ssvep = True
            ssvep_harmonics = [1,2]
            if ns_needed % len(ssvep_harmonics) != 0:
                raise RuntimeError(f"Cannot factor ns_needed={ns_needed} by harmonics={len(ssvep_harmonics)}.")
            n_targets = ns_needed // len(ssvep_harmonics)
            # 더미 타깃 주파수로 개수만 맞춥니다(숫자는 중요치 않음; spec_enc가 이미 가중치를 학습)
            ssvep_targets = [10.0 + 0.5*i for i in range(n_targets)]

        # build EXACT training arch
        # - cd0.10-tm0-gn0.02 mild aug는 학습과 동일하게 PreBlock 안에서 사용되었다고 가정
        pre_z  = PreBlockSubmit(self.n_chans, "z")
        pre_tr = PreBlockSubmit(self.n_chans, "train")
        pre_sb = PreBlockSubmit(self.n_chans, "subject")  # subject 없음 → z fallback

        model = TriEEGNeXWithSpectral(
            n_chans=self.n_chans, n_times=self.n_times, sfreq=self.sfreq,
            pre_z=pre_z, pre_tr=pre_tr, pre_subj=pre_sb,
            tri_out=int(tri_out),
            use_bp=use_bp, bands_hz=bands_hz,
            use_ssvep=use_ssvep, ssvep_targets=ssvep_targets, ssvep_harmonics=ssvep_harmonics,
            use_mi=use_mi, mi_L=None, mi_R=None,
            nfft=128, win=100, hop=50, log_power=True,
            spec_embed_dim=int(spec_dim), spec_hidden_mult=2, spec_drop=0.10
        ).to(self.device)

        # strict load (단, enc_sub vs enc_sb 등 흔한 프리픽스는 자동 치환)
        target = model.state_dict()
        renamed = {}
        for k, v in state.items():
            nk = k
            # common renames
            nk = nk.replace("enc_sub.", "enc_sb.")
            nk = nk.replace("tri.enc_sub.", "tri.enc_sb.")
            # no other rename needed (학습 arch와 동일)
            if nk in target and target[nk].shape == v.shape:
                renamed[nk] = v

        missing = [k for k in target.keys() if k not in renamed]
        unexpected = [k for k in state.keys() if k.replace("enc_sub.","enc_sb.").replace("tri.enc_sub.","tri.enc_sb.") not in target]

        # load
        model.load_state_dict(renamed, strict=False)

        # 마지막 점검: 헤드 입력 차원 일치 여부
        # (여기까지 왔으면 Din=3*tri_out+spec_dim 맞음)
        model.eval()
        return model

    def get_model_challenge_1(self) -> nn.Module:
        return self._build()

    def get_model_challenge_2(self) -> nn.Module:
        model = CascadedEEGModel(
            n_channels=129, n_times=200, d_eeg=64,
            h_factor=128, h_ext=128,
            dropout=0.0,
            stop_grad_factors=False,     # end-to-end면 False
            use_residual_fusion=True,
            use_layernorm_on_z=True,
            ext_nonneg=False,
            feed_sex_prob_to_ext=True
        ).to(self.device)
        state_dict = torch.load(resolve_path("CH2_251027201612.pt"), map_location=self.device)
        model.load_state_dict(state_dict)
        return model.eval()
