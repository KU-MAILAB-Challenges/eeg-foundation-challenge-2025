# -*- coding: utf-8 -*-
from __future__ import annotations
import torch
import torch.nn as nn
from braindecode.models import EEGNeX  # available in startkit base env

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


# ============================================================
# 5) Public builder
# ============================================================

def build_model(spec, n_chans, n_times, sfreq, stats=None):
    """
    spec['name'] ∈ {'tri_spec'} for this project focus.
    We keep other names minimal to avoid confusion.
    """
    name = (spec.get("name") or "").lower()
    aug  = spec.get("aug", {}) or {}

    subj_stats = (stats or {}).get("subject", {}) if stats else {}
    g_mu, g_sg = (None, None)
    if (stats or {}).get("global", None) is not None:
        g_mu, g_sg = stats["global"]

    def pre(mode):
        return PreBlock(n_chans, norm_mode=mode, mu=g_mu, sg=g_sg,
                        subject_stats=subj_stats,
                        # fixed mild aug as requested: cd=0.10, tm=0, gn=0.02
                        chan_drop_p=0.10, tmask_L=0, gain_std=0.02)

    if name == "tri_spec":
        return TriEEGNeXWithSpectral(
            n_chans, n_times, sfreq,
            pre("z"), pre("train"), pre("subject"),
            tri_out=int(spec.get("tri_out", 48)),
            use_bp=bool(spec.get("use_bp", True)),
            bands_hz=spec.get("bands_hz", [(1,4),(4,8),(8,13),(13,30),(30,45)]),
            use_ssvep=bool(spec.get("use_ssvep", True)),
            ssvep_targets=spec.get("ssvep_targets", [20.0, 25.0]),
            ssvep_harmonics=spec.get("ssvep_harmonics", [1, 2]),
            ssvep_bw=float(spec.get("ssvep_bw", 1.0)),
            use_mi=bool(spec.get("use_mi", True)),
            mi_L=spec.get("mi_L", None), mi_R=spec.get("mi_R", None),
            nfft=spec.get("nfft", 128), win=spec.get("win", 100), hop=spec.get("hop", 50),
            log_power=bool(spec.get("log_power", True)),
            spec_embed_dim=int(spec.get("spec_embed_dim", 128)),
            spec_hidden_mult=int(spec.get("spec_hidden_mult", 2)),
            spec_drop=float(spec.get("spec_drop", 0.10))
        )

    raise ValueError(f"Unknown model name: {name}")
