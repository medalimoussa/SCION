"""SCION: the THREASURE-Net Sentinel-2 trunk, the Sentinel-1 branch grafted onto it by a gated residual, and the
losses.

The trunk is assembled from the modules of the official THREASURE-Net repository (Kalinicheva et al., 2026),
used unchanged, in its 10 m variant (no pixel-shuffle upsampling). Pad masks follow the THREASURE-Net attention
code: True means "ignore this date".
"""

import functools

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from deep_tree.models.torch.mlp import MLPDouble
from deep_tree.models.torch.RDB import RDBNet
from deep_tree.models.torch.spatio_spectral_encoder import PositionalEncoder, SpectralEncoder, SSEncoder
from deep_tree.models.torch.temporal_encoder_tq import LearnedTemporalMultiHeadAttention, TemporalEncoderTQ

from .data import DIRECTIONS, MARGIN


def _leaky():
    return functools.partial(nn.LeakyReLU, negative_slope=0.2, inplace=True)


class ThreasureNet(nn.Module):
    """RDB encoder on each date, temporal attention queried by the LiDAR day, two-head MLP (height, vegetation)."""

    def __init__(self, in_ch=10):
        super().__init__()
        rdb = RDBNet(in_channels=in_ch, out_channels=64, growth_channels=24, num_rdb=4, num_dense_layers=4,
                     activation=_leaky())
        self.encoder = SSEncoder(SpectralEncoder(rdb), PositionalEncoder(d=64, T=365), pe_type="abs")
        self.temporal = TemporalEncoderTQ(n_head=4, d_k=16, d_in=64, attn_dropout=0.1)
        self.head = MLPDouble(in_channels=64, hidden_dims=(64, 128, 64), out_channels=1)

    def forward(self, x, doy, doy_lidar):
        """x (B, T, C, H, W) standardised, doy (B, T), doy_lidar list of B days. Returns height and logit maps."""
        enc, doy_enc = self.encoder(x, doy, doy_lidar)
        z = self.temporal(enc, doy_enc, doy_lidar=torch.tensor(doy_lidar, dtype=torch.float32, device=x.device))
        return self.head(z)


class S1Attention(LearnedTemporalMultiHeadAttention):
    """The THREASURE-Net LiDAR-day attention over S1 passes, with a learned per-head offset on the sinusoidal
    query and a per-pixel key mask (passes with no data at that pixel)."""

    def __init__(self, n_head=4, d_k=16, d_in=64, attn_dropout=0.1):
        super().__init__(n_head, d_k, d_in, attn_dropout)
        self.q_offset = nn.Parameter(torch.randn(n_head, d_k) * 0.1)

    def forward(self, v, pad_mask=None, doy_lidar=None):
        """v (N, P, d_in) with N = B * h * w, pixels of one sample contiguous; pad_mask (N, P); doy_lidar (B,)."""
        n_head, d_k = self.n_head, self.d_k
        n, p, _ = v.shape
        q = self.temporal_encoder(doy_lidar)[None] + self.q_offset[:, None]  # (head, B, d_k)
        q = q.repeat_interleave(n // q.shape[1], dim=1).reshape(n_head * n, d_k)
        k = rearrange(self.fc1_k(v).view(n, p, n_head, d_k), "b t head c -> (head b) t c")
        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))
        v = rearrange(torch.stack(v.split(v.shape[-1] // n_head, dim=-1)), "head b t c -> (head b) t c")
        out = self.attention(q=q.to(k.dtype), k=k, v=v, pad_mask=pad_mask).squeeze(1)
        return rearrange(out, "(h b) c -> b (h c)", b=n)


class S1Branch(nn.Module):
    """One token per S1 pass and 20 m pixel ([VV, VH, VH - VV] -> 64 features, plus day-of-year, relative-orbit
    and direction embeddings), attention over the passes, a small RDB at 20 m, bilinear upsampling to 10 m."""

    def __init__(self, n_tracks, d=64, use_ckpt=False):
        super().__init__()
        self.embed = nn.Linear(3, d)
        self.pe = PositionalEncoder(d=d, T=365)
        self.track = nn.Embedding(n_tracks, d)
        self.dir = nn.Embedding(len(DIRECTIONS), d)
        nn.init.normal_(self.track.weight, std=0.1)
        nn.init.normal_(self.dir.weight, std=0.1)
        self.attn = S1Attention(n_head=4, d_k=16, d_in=d, attn_dropout=0.1)
        self.rdb = RDBNet(in_channels=d, out_channels=d, growth_channels=16, num_rdb=2, num_dense_layers=3,
                          activation=_leaky())
        self.use_ckpt = use_ckpt

    def _temporal(self, tok, valid, doy, track, direc, doy_lidar):
        b, p, _, h, w = tok.shape
        e = self.embed(rearrange(tok, "b p c h w -> (b h w) p c"))
        e = e + (self.pe(doy[None]) + self.track(track)[None] + self.dir(direc)[None]).to(e.dtype)
        mask = rearrange(~valid, "b p h w -> (b h w) p")
        z = self.attn(e, pad_mask=mask, doy_lidar=doy_lidar)
        any_valid = rearrange(valid.any(1), "b h w -> (b h w) 1").to(z.dtype)  # pixels with no pass at all -> 0
        return rearrange(z * any_valid, "(b h w) c -> b c h w", b=b, h=h, w=w)

    def forward(self, s1, doy_lidar):
        args = (s1["tok"], s1["valid"], s1["doy"], s1["track"], s1["dir"], doy_lidar)
        if self.use_ckpt and self.training:
            z = checkpoint(self._temporal, *args, use_reentrant=False)
        else:
            z = self._temporal(*args)
        return F.interpolate(self.rdb(z), scale_factor=2, mode="bilinear", align_corners=False)


def _checkpointed(forward, x):
    return checkpoint(forward, x, use_reentrant=False) if torch.is_grad_enabled() else forward(x)


class FusionNet(nn.Module):
    """mode 's2': the S2 trunk alone; 's1branch': SCION, the trunk + S1 branch joined by a gated residual after the
    S2 temporal attention, with an S1-only auxiliary head; 'early': trunk on S2 dates stacked with date-matched S1.

    ckpt: activation checkpointing ('none', 's1': the S1 attention, 'all': also the S2 RDB blocks). It only saves
    GPU memory; the computation and the state-dict keys are unchanged.
    """

    def __init__(self, mode, n_tracks=None, ckpt="none"):
        super().__init__()
        self.mode = mode
        self.base = ThreasureNet(12 if mode == "early" else 10)
        if ckpt == "all":
            for rdb in self.base.encoder.spectral_encoding.model.rdbs:
                rdb.forward = functools.partial(_checkpointed, rdb.forward)
        if mode == "s1branch":
            if not n_tracks:
                raise ValueError("the S1 branch needs the number of relative orbits")
            self.s1 = S1Branch(n_tracks, 64, use_ckpt=ckpt in ("s1", "all"))
            self.w_g = nn.Conv2d(128, 64, 1)
            self.w_v = nn.Conv2d(64, 64, 1)
            self.alpha = nn.Parameter(torch.tensor(0.01))
            self.aux = nn.Sequential(nn.Conv2d(64, 64, 1), nn.ReLU(), nn.Conv2d(64, 64, 1), nn.ReLU(),
                                     nn.Conv2d(64, 1, 1))

    def forward(self, x, doy, doy_lidar, pad_mask=None, s1=None):
        """x (B, T, C, 112, 112), doy (B, T), doy_lidar list of B days, pad_mask (B, T) with True = dropped date.
        Returns height, vegetation logit, and for 's1branch' the S1-only height and the gate."""
        dl = torch.tensor(doy_lidar, dtype=torch.float32, device=x.device)
        enc, doy_enc = self.base.encoder(x, doy, doy_lidar, pad_mask)
        z = self.base.temporal(enc, doy_enc, doy_lidar=dl, pad_mask=pad_mask)
        extra = {}
        if self.mode == "s1branch":
            z1 = self.s1(s1, dl)
            gate = torch.sigmoid(self.w_g(torch.cat([z, z1], 1)))
            z = z + torch.tanh(self.alpha) * gate * self.w_v(z1)
            extra = dict(aux=self.aux(z1), gate=gate)
        h, logit = self.base.head(z)
        return h, logit, extra


# ------------------------------------------------------------------------------------------------- losses
def patch_mae(pred, tgt, w):
    """Weighted MAE per patch, averaged over the patches that have any weight."""
    per_patch = ((pred - tgt).abs() * w).sum((1, 2, 3)) / (w.sum((1, 2, 3)) + 1e-5)
    keep = w.sum((1, 2, 3)) > 0
    return per_patch[keep].mean()


def wgdl(pred, tgt, w):
    """Weighted gradient-difference loss of THREASURE-Net, with the 0 / 0.1 / 1 weight map as the mask."""
    pdx, pdy, tdx, tdy = pred.diff(dim=-1), pred.diff(dim=-2), tgt.diff(dim=-1), tgt.diff(dim=-2)
    wx, wy = w[..., :, 1:], w[..., 1:, :]
    gx, gy = tdx.abs() * wx, tdy.abs() * wy
    qx = torch.quantile(gx[wx > 0].float(), 0.95).clamp(min=1e-5) if (wx > 0).any() else 1.0
    qy = torch.quantile(gy[wy > 0].float(), 0.95).clamp(min=1e-5) if (wy > 0).any() else 1.0
    gx, gy = 0.1 + 0.9 * gx / qx, 0.1 + 0.9 * gy / qy
    lx = ((pdx - tdx).pow(2) * gx * wx).sum() / (wx.sum() + 1e-5)
    ly = ((pdy - tdy).pow(2) * gy * wy).sum() / (wy.sum() + 1e-5)
    return (lx + ly) / 2


def height_loss(h, logit, t, w, vg):
    """Patch MAE + 0.33 WGDL on the height, BCE on the vegetation head (pixels with weight > 0)."""
    bce_w = (w > 0).float()
    bce = (F.binary_cross_entropy_with_logits(logit, vg, reduction="none") * bce_w).sum() / (bce_w.sum() + 1)
    return patch_mae(h, t, w) + 0.33 * wgdl(h, t, w) + bce


def crop(a):
    """Central core of a (B, C, 112, 112) map."""
    return a[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN].float()
