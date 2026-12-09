"""Dual-stream synoptic-local ResUNet and 24h Spatio-Temporal Attention UNet on MPS/CUDA.

Strictly chronological per rolling block (only WRF targets strictly before block start,
and only GFS context strictly before block end). Supports:
- arch="dual": Dual-stream 17x13 synoptic CNN + 70x35 high-res terrain ResUNet with FiLM
  and learned per-pixel microclimate embeddings.
- arch="stday": Full-day 24h factorized Spatio-Temporal Attention UNet (nonlinear deep
  smoother across all 24 UTC hours simultaneously + 17x13 synoptic temporal stream).
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, interpolate_gfs, split_rows, utc_hours

CLIM_RMSE = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def saturation_vapor_pressure(temp_k):
    tc = np.clip(temp_k - 273.15, -60.0, 50.0)
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def abs_hours(times):
    base = datetime(2024, 1, 1)
    return np.array([int((datetime.strptime(s, "%Y%m%d%H") - base).total_seconds() // 3600) for s in times], dtype=np.int64)


def build_static_terrain(dem, wrf_lats, wrf_lons):
    """Build 9 physically informative 3 km topographic channels (H, W) -> (9, H, W)."""
    dem = dem.astype(np.float32)
    # wrf_lats increases with row index (south->north), wrf_lons increases with col index (west->east).
    dz_dy, dz_dx = np.gradient(dem)
    slope = np.hypot(dz_dx, dz_dy)
    tpi3 = dem - uniform_filter(dem, size=3, mode="nearest")
    tpi9 = dem - uniform_filter(dem, size=9, mode="nearest")
    lap = uniform_filter(dem, size=3, mode="nearest") - dem
    lat_g = np.broadcast_to(wrf_lats[:, None], dem.shape)
    lon_g = np.broadcast_to(wrf_lons[None, :], dem.shape)

    raw_ch = [dem, dz_dx, dz_dy, slope, tpi3, tpi9, lap, lat_g, lon_g]
    norm_ch = [(c - c.mean()) / (c.std() + 1e-6) for c in raw_ch]
    # Keep raw normalized dz_dx, dz_dy separately for orographic lift computation.
    grad_scale = np.std(slope) + 1e-6
    return np.stack(norm_ch, axis=0).astype(np.float32), (dz_dx / grad_scale).astype(np.float32), (dz_dy / grad_scale).astype(np.float32)


def build_bilinear_matrices(grid):
    """Exact separable 1D bilinear interpolation matrices (70, 17) and (35, 13) for native MPS matmul."""
    glat, glon = grid["gfs_lats"].astype(np.float64), grid["gfs_lons"].astype(np.float64)
    wlat, wlon = grid["wrf_lats"].astype(np.float64), grid["wrf_lons"].astype(np.float64)

    def interp_1d_mat(src, dst):
        # src may be ascending or descending; handle both cleanly.
        order = np.argsort(src)
        s = src[order]
        mat = np.zeros((len(dst), len(src)), dtype=np.float32)
        for i, v in enumerate(dst):
            vc = np.clip(v, s[0], s[-1])
            hi = int(np.searchsorted(s, vc, side="right"))
            hi = min(max(hi, 1), len(s) - 1)
            lo = hi - 1
            t = (vc - s[lo]) / (s[hi] - s[lo])
            mat[i, order[lo]] = float(1.0 - t)
            mat[i, order[hi]] = float(t)
        return torch.from_numpy(mat)

    return interp_1d_mat(glat, wlat), interp_1d_mat(glon, wlon)


def build_synoptic_base(X):
    """Compute 10 synoptic physical channels on the 17x13 GFS grid: RH, T, U, V, speed, div, vort, ev, dTdx, dTdy."""
    rh, temp, u, v = X[..., 0], X[..., 1], X[..., 2], X[..., 3]
    speed = np.hypot(u, v)
    div = np.gradient(u, axis=2) - np.gradient(v, axis=1)
    vort = np.gradient(v, axis=2) + np.gradient(u, axis=1)
    ev = (np.clip(rh, 0.0, 100.0) / 100.0) * saturation_vapor_pressure(temp)
    dt_dx = np.gradient(temp, axis=2)
    dt_dy = -np.gradient(temp, axis=1)
    return np.stack([rh, temp, u, v, speed, div, vort, ev, dt_dx, dt_dy], axis=-1).astype(np.float32)


def build_period_context(X_ctx, times_ctx, G_ctx, S_ctx, offsets, means):
    """Build strictly-causal temporal indices and moving means within context (< end)."""
    ah = abs_hours(times_ctx)
    utc = (ah % 24).astype(np.int64)
    dates = np.array([s[:8] for s in times_ctx])
    idx_map = {int(h): i for i, h in enumerate(ah)}

    def neighbor(i, k):
        while k:
            j = idx_map.get(int(ah[i]) + k)
            if j is not None:
                return j
            k -= int(np.sign(k))
        return i

    win = np.array([[neighbor(i, k) for k in offsets] for i in range(len(times_ctx))], dtype=np.int64)

    # Moving averages on GFS interpolated grid G_ctx (N, H, W, 4).
    csum = np.concatenate([np.zeros((1, *G_ctx.shape[1:]), dtype=np.float64), np.cumsum(G_ctx, axis=0, dtype=np.float64)])
    mean_list = []
    for a, b in means:
        lo = np.searchsorted(ah, ah + a)
        hi = np.searchsorted(ah, ah + b, side="right")
        cnt = np.maximum(hi - lo, 1)[:, None, None, None]
        mean_list.append(((csum[hi] - csum[lo]) / cnt).astype(np.float32))
    m_arr = np.stack(mean_list, axis=1)  # (N, len(means), H, W, 4)

    # Same-day 00 UTC anchor, daily mean, daily T amplitude, daily mean RH (within context).
    day_init = np.empty_like(G_ctx)
    day_mean = np.empty_like(G_ctx)
    day_trange = np.empty((len(times_ctx), *G_ctx.shape[1:3], 1), dtype=np.float32)
    syn_init = np.empty_like(X_ctx)
    syn_mean = np.empty_like(X_ctx)
    for d in np.unique(dates):
        rows = np.flatnonzero(dates == d)
        h0 = rows[np.argmin(utc[rows])]
        day_init[rows] = G_ctx[h0]
        day_mean[rows] = G_ctx[rows].mean(axis=0)
        day_trange[rows, ..., 0] = np.ptp(G_ctx[rows, ..., 1], axis=0)
        syn_init[rows] = X_ctx[h0]
        syn_mean[rows] = X_ctx[rows].mean(axis=0)

    return {
        "ah": ah,
        "utc": utc,
        "dates": dates,
        "win": win,
        "means": m_arr,
        "day_init": day_init,
        "day_mean": day_mean,
        "day_trange": day_trange,
        "syn_init": syn_init,
        "syn_mean": syn_mean,
    }


# ---------------------------------------------------------------------------
# Building blocks (MPS-optimized BatchNorm2d + exact separable spectral DCT)
# ---------------------------------------------------------------------------

def _norm2d(channels, norm="bn"):
    if norm == "gn":
        groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
        return nn.GroupNorm(groups, channels)
    return nn.BatchNorm2d(channels)


class ResBlock2d(nn.Module):
    def __init__(self, cin, cout, cond_dim=0, dropout=0.0, norm="bn"):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = _norm2d(cout, norm)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _norm2d(cout, norm)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.film = nn.Linear(cond_dim, 2 * cout) if cond_dim > 0 else None
        mid = max(cout // 4, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(cout, mid, 1), nn.SiLU(), nn.Conv2d(mid, cout, 1), nn.Sigmoid()
        )

    def forward(self, x, cond=None):
        h = F.silu(self.n1(self.c1(x)))
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.25 * gamma[:, :, None, None]) + 0.25 * beta[:, :, None, None]
        h = self.drop(h)
        h = self.n2(self.c2(h))
        h = h * self.se(h)
        return F.silu(h + self.skip(x))


def dct_basis_matrix(n, modes):
    """Orthonormal Type-II DCT basis of shape (modes, n) for Neumann-boundary spectral convolutions."""
    k = np.arange(modes)[:, None]
    i = np.arange(n)[None, :]
    basis = np.cos(np.pi * (i + 0.5) * k / n) * np.sqrt(2.0 / n)
    basis[0] *= 1.0 / np.sqrt(2.0)
    return torch.from_numpy(basis.astype(np.float32))


class DCTSpectralConvNeXtBlock(nn.Module):
    """Global 2D DCT neural operator branch + 7x7 depthwise ConvNeXt branch with FiLM."""

    def __init__(self, channels, cond_dim, kh=18, kw=12, dropout=0.05):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, 2 * channels, 1)
        self.pw2 = nn.Conv2d(2 * channels, channels, 1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.film = nn.Linear(cond_dim, 2 * channels)
        # Low/mid frequency 2D DCT spectral weights (kh, kw, C, C) factored as rank-reduced per-mode mixing
        self.spec_w = nn.Parameter(torch.randn(kh, kw, channels, channels) * (0.02 / math.sqrt(channels)))

    def forward(self, x, cond, dh, dw):
        # Local 7x7 ConvNeXt branch
        h = self.bn(self.dw(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * gamma[:, :, None, None]) + 0.25 * beta[:, :, None, None]
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        # Global 2D DCT spectral branch: (B, C, H, W) -> (B, C, kh, kw) -> mix -> (B, C, H, W)
        spec = torch.matmul(torch.matmul(dh, x), dw.t())  # (B, C, kh, kw)
        spec_mixed = torch.einsum("bcij,ijcd->bdij", spec, self.spec_w)
        glob = torch.matmul(torch.matmul(dh.t(), spec_mixed), dw)
        return x + h + 0.5 * glob


class ConvNeXtBlock2d(nn.Module):
    """5x5 depthwise-separable ConvNeXt block with FiLM conditioning for wide topographic receptive field."""

    def __init__(self, cin, cout, cond_dim=0, dropout=0.0, norm="bn"):
        super().__init__()
        self.proj_in = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.dw = nn.Conv2d(cout, cout, kernel_size=5, padding=2, groups=cout, bias=False)
        self.bn = _norm2d(cout, norm)
        self.pw1 = nn.Conv2d(cout, 2 * cout, 1)
        self.pw2 = nn.Conv2d(2 * cout, cout, 1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.film = nn.Linear(cond_dim, 2 * cout) if cond_dim > 0 else None

    def forward(self, x, cond=None):
        x = self.proj_in(x)
        h = self.bn(self.dw(x))
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.25 * gamma[:, :, None, None]) + 0.25 * beta[:, :, None, None]
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + h


class ASPPBottleneck(nn.Module):
    """Multi-scale dilated context pyramid at the U-Net bottleneck."""

    def __init__(self, c, norm="bn"):
        super().__init__()
        mid = c // 2
        self.b1 = nn.Sequential(nn.Conv2d(c, mid, 1, bias=False), _norm2d(mid, norm), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(c, mid, 3, padding=2, dilation=2, bias=False), _norm2d(mid, norm), nn.GELU())
        self.b3 = nn.Sequential(nn.Conv2d(c, mid, 3, padding=4, dilation=4, bias=False), _norm2d(mid, norm), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(3 * mid, c, 1, bias=False), _norm2d(c, norm), nn.GELU())

    def forward(self, x):
        return x + self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1))


class ConvNeXtASPPUNet(nn.Module):
    """Large-kernel 5x5 ConvNeXt U-Net with ASPP bottleneck, 17x13 synoptic pyramid, and split thermo/wind heads."""

    def __init__(self, c_local, c_syn, interp_mats, h=70, w=35, width=48, pos_ch=12, dropout=0.05, norm="bn"):
        super().__init__()
        self.h, self.w = h, w
        w_lat, w_lon = interp_mats
        self.register_buffer("w_lat", w_lat)
        self.register_buffer("w_lon", w_lon)
        self.pos_emb = nn.Parameter(torch.zeros(1, pos_ch, h, w))
        nn.init.normal_(self.pos_emb, std=0.02)

        syn_ch = 24
        cond_dim = 96
        self.syn_enc = SynopticEncoder(c_syn, hidden=64, out_ch=syn_ch, cond_dim=cond_dim, norm=norm)

        cin = c_local + syn_ch + pos_ch
        self.stem = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1, bias=False), _norm2d(width, norm), nn.GELU())
        self.e1 = nn.Sequential(
            ConvNeXtBlock2d(width, width, cond_dim=cond_dim, norm=norm),
            ConvNeXtBlock2d(width, width, cond_dim=cond_dim, norm=norm),
        )
        self.down1 = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1, bias=False)
        self.e2 = nn.ModuleList([ConvNeXtBlock2d(2 * width, 2 * width, cond_dim=cond_dim, dropout=dropout, norm=norm) for _ in range(2)])
        self.down2 = nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1, bias=False)
        self.e3 = nn.ModuleList([ConvNeXtBlock2d(4 * width, 4 * width, cond_dim=cond_dim, dropout=dropout, norm=norm) for _ in range(2)])
        self.down3 = nn.Conv2d(4 * width, 5 * width, 3, stride=2, padding=1, bias=False)
        self.e4 = ConvNeXtBlock2d(5 * width, 5 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)
        self.aspp = ASPPBottleneck(5 * width, norm=norm)

        self.d3 = ConvNeXtBlock2d(5 * width + 4 * width, 4 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)
        self.d2 = ConvNeXtBlock2d(4 * width + 2 * width, 2 * width, cond_dim=cond_dim, norm=norm)
        self.d1 = ConvNeXtBlock2d(2 * width + width, width, cond_dim=cond_dim, norm=norm)
        # Dedicated thermodynamic (RH, T) and wind (U, V) heads!
        self.head_thermo = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 2, 1))
        self.head_wind = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 2, 1))

    def forward(self, x_local, x_syn):
        syn_map, cond = self.syn_enc(x_syn, self.w_lat, self.w_lon)
        pos = self.pos_emb.expand(x_local.shape[0], -1, -1, -1)
        x = torch.cat([x_local, syn_map, pos], dim=1)
        x = F.pad(x, (0, 40 - self.w, 0, 72 - self.h), mode="replicate")

        e1 = self.stem(x)
        for blk in self.e1:
            e1 = blk(e1, cond)
        e2 = self.down1(e1)
        for blk in self.e2:
            e2 = blk(e2, cond)
        e3 = self.down2(e2)
        for blk in self.e3:
            e3 = blk(e3, cond)
        e4 = self.aspp(self.e4(self.down3(e3), cond))

        u3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1), cond)
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1), cond)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1), cond)[..., : self.h, : self.w]
        return torch.cat([self.head_thermo(d1), self.head_wind(d1)], dim=1)


class ClassicPhysUNet(nn.Module):
    """Upgraded Y11-style MaxPool/ConvTranspose U-Net enriched with 17x13 synoptic stream and terrain physics."""

    def __init__(self, c_local, c_syn, interp_mats, h=70, w=35, width=48, pos_ch=8, dropout=0.0, norm="bn"):
        super().__init__()
        self.h, self.w = h, w
        w_lat, w_lon = interp_mats
        self.register_buffer("w_lat", w_lat)
        self.register_buffer("w_lon", w_lon)
        self.pos_emb = nn.Parameter(torch.zeros(1, pos_ch, h, w))
        nn.init.normal_(self.pos_emb, std=0.02)

        def cblk(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False), _norm2d(co, norm), nn.GELU(),
                nn.Conv2d(co, co, 3, padding=1, bias=False), _norm2d(co, norm), nn.GELU(),
            )

        syn_ch = 16
        self.syn_net = nn.Sequential(cblk(c_syn, 48), nn.Conv2d(48, syn_ch, 1))
        cin = c_local + syn_ch + pos_ch
        self.e1, self.e2, self.e3, self.e4 = cblk(cin, width), cblk(width, 2 * width), cblk(2 * width, 4 * width), cblk(4 * width, 6 * width)
        self.u3, self.d3 = nn.ConvTranspose2d(6 * width, 4 * width, 2, 2), cblk(8 * width, 4 * width)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, 2), cblk(4 * width, 2 * width)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * width, width, 2, 2), cblk(2 * width, width)
        self.head = nn.Conv2d(width, 4, 1)

    def forward(self, x_local, x_syn):
        syn_map = torch.matmul(torch.matmul(self.w_lat, self.syn_net(x_syn)), self.w_lon.t())
        pos = self.pos_emb.expand(x_local.shape[0], -1, -1, -1)
        x = torch.cat([x_local, syn_map, pos], dim=1)
        x = F.pad(x, (0, 40 - self.w, 0, 72 - self.h), mode="replicate")
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)[..., : self.h, : self.w]


class SynopticDCTConvNeXt(nn.Module):
    """Full-resolution 3 km 2D DCT Spectral Operator + 7x7 ConvNeXt + 17x13 Synoptic Stream."""

    def __init__(self, c_local, c_syn, interp_mats, h=70, w=35, width=44, depth=4, pos_ch=12, dropout=0.05):
        super().__init__()
        self.h, self.w = h, w
        w_lat, w_lon = interp_mats
        self.register_buffer("w_lat", w_lat)
        self.register_buffer("w_lon", w_lon)
        self.register_buffer("dh", dct_basis_matrix(h, 14))
        self.register_buffer("dw", dct_basis_matrix(w, 10))
        self.pos_emb = nn.Parameter(torch.zeros(1, pos_ch, h, w))
        nn.init.normal_(self.pos_emb, std=0.02)

        syn_ch = 24
        cond_dim = 96
        self.syn_enc = SynopticEncoder(c_syn, hidden=48, out_ch=syn_ch, cond_dim=cond_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(c_local + syn_ch + pos_ch, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([DCTSpectralConvNeXtBlock(width, cond_dim, 14, 10, dropout=dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.BatchNorm2d(width), nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, x_local, x_syn):
        syn_map, cond = self.syn_enc(x_syn, self.w_lat, self.w_lon)
        pos = self.pos_emb.expand(x_local.shape[0], -1, -1, -1)
        x = self.stem(torch.cat([x_local, syn_map, pos], dim=1))
        for blk in self.blocks:
            x = blk(x, cond, self.dh, self.dw)
        return self.head(x)


class SynopticEncoder(nn.Module):
    """Encodes the full 17x13 Pacific-Andes-Amazon GFS field into spatial + global context."""

    def __init__(self, cin, hidden=64, out_ch=24, cond_dim=96, norm="bn"):
        super().__init__()
        self.net = nn.Sequential(
            ResBlock2d(cin, hidden, norm=norm),
            ResBlock2d(hidden, hidden, norm=norm),
            ResBlock2d(hidden, hidden, norm=norm),
        )
        self.proj = nn.Conv2d(hidden, out_ch, 1)
        self.cond = nn.Sequential(nn.Linear(2 * hidden, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

    def forward(self, syn, w_lat, w_lon):
        # syn: (B, Cs, 17, 13); w_lat: (70, 17), w_lon: (35, 13)
        feat = self.net(syn)
        spatial = self.proj(feat)  # (B, out_ch, 17, 13)
        warped = torch.matmul(torch.matmul(w_lat, spatial), w_lon.t())
        g_avg = feat.mean(dim=(2, 3))
        g_max = feat.amax(dim=(2, 3))
        cond = self.cond(torch.cat([g_avg, g_max], dim=-1))
        return warped, cond


class DualStreamResUNet(nn.Module):
    """Dual-Stream Synoptic (17x13) + High-Res Topographic (70x35) ResUNet with FiLM + Pixel Embeddings."""

    def __init__(self, c_local, c_syn, interp_mats, h=70, w=35, width=48, pos_ch=12, dropout=0.05, norm="bn"):
        super().__init__()
        self.h, self.w = h, w
        w_lat, w_lon = interp_mats
        self.register_buffer("w_lat", w_lat)
        self.register_buffer("w_lon", w_lon)
        self.pos_emb = nn.Parameter(torch.zeros(1, pos_ch, h, w))
        nn.init.normal_(self.pos_emb, std=0.02)

        syn_ch = 24
        cond_dim = 96
        self.syn_enc = SynopticEncoder(c_syn, hidden=64, out_ch=syn_ch, cond_dim=cond_dim, norm=norm)

        cin = c_local + syn_ch + pos_ch
        self.e1 = ResBlock2d(cin, width, cond_dim=cond_dim, norm=norm)
        self.e2 = ResBlock2d(width, 2 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)
        self.e3 = ResBlock2d(2 * width, 4 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)
        self.e4 = ResBlock2d(4 * width, 6 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)

        self.d3 = ResBlock2d(6 * width + 4 * width, 4 * width, cond_dim=cond_dim, dropout=dropout, norm=norm)
        self.d2 = ResBlock2d(4 * width + 2 * width, 2 * width, cond_dim=cond_dim, norm=norm)
        self.d1 = ResBlock2d(2 * width + width, width, cond_dim=cond_dim, norm=norm)
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 4, 1))

    def forward(self, x_local, x_syn):
        syn_map, cond = self.syn_enc(x_syn, self.w_lat, self.w_lon)
        pos = self.pos_emb.expand(x_local.shape[0], -1, -1, -1)
        x = torch.cat([x_local, syn_map, pos], dim=1)
        # Pad 70x35 -> 72x40 for clean /8 downsampling
        x = F.pad(x, (0, 40 - self.w, 0, 72 - self.h), mode="replicate")
        e1 = self.e1(x, cond)
        e2 = self.e2(F.avg_pool2d(e1, 2), cond)
        e3 = self.e3(F.avg_pool2d(e2, 2), cond)
        e4 = self.e4(F.avg_pool2d(e3, 2), cond)

        u3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1), cond)
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1), cond)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1), cond)
        return self.head(d1)[..., : self.h, : self.w]


# ---------------------------------------------------------------------------
# Architecture 2: Full-Day 24h Spatio-Temporal Attention UNet
# ---------------------------------------------------------------------------

class SafeMHSA(nn.Module):
    """Explicit GEMM multi-head self-attention (avoids PyTorch MPS MultiheadAttention hangs)."""

    def __init__(self, channels, n_heads=4, dropout=0.05):
        super().__init__()
        self.h = n_heads
        self.d = channels // n_heads
        self.scale = self.d ** -0.5
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        # x: (N, T, C)
        n, t, c = x.shape
        qkv = self.qkv(x).reshape(n, t, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(n, t, c)
        return self.proj(out)


class TemporalMixerBlock(nn.Module):
    """Bidirectional self-attention + depthwise Conv1d across the 24 hours of a UTC day."""

    def __init__(self, channels, n_heads=4, dropout=0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = SafeMHSA(channels, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(channels)
        self.tconv = nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, 2 * channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels, channels),
        )
        self.hour_pos = nn.Parameter(torch.zeros(1, 24, channels))
        nn.init.normal_(self.hour_pos, std=0.02)

    def forward(self, x):
        # x: (B, T=24, C, H, W)
        b, t, c, h, w = x.shape
        seq = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        q = self.norm1(seq + self.hour_pos)
        seq = seq + self.attn(q)
        tc = self.tconv(seq.transpose(1, 2)).transpose(1, 2)
        seq = seq + self.ff(self.norm2(seq + 0.5 * tc))
        return seq.reshape(b, h, w, t, c).permute(0, 3, 4, 1, 2).contiguous()


class DayCycleSTUNet(nn.Module):
    """Full-day 24h Spatio-Temporal UNet acting as a nonlinear 3 km Kalman smoother."""

    def __init__(self, c_local, c_syn, interp_mats, h=70, w=35, width=40, pos_ch=12, dropout=0.06):
        super().__init__()
        self.h, self.w = h, w
        w_lat, w_lon = interp_mats
        self.register_buffer("w_lat", w_lat)
        self.register_buffer("w_lon", w_lon)
        self.pos_emb = nn.Parameter(torch.zeros(1, pos_ch, h, w))
        nn.init.normal_(self.pos_emb, std=0.02)

        syn_ch = 20
        cond_dim = 80
        self.syn_enc = SynopticEncoder(c_syn, hidden=48, out_ch=syn_ch, cond_dim=cond_dim)
        # Temporal mixer over the 24-hour global synoptic trajectory!
        self.syn_t_norm = nn.LayerNorm(cond_dim)
        self.syn_t_attn = SafeMHSA(cond_dim, 4, dropout=dropout)
        self.syn_hour_pos = nn.Parameter(torch.zeros(1, 24, cond_dim))
        nn.init.normal_(self.syn_hour_pos, std=0.02)

        cin = c_local + syn_ch + pos_ch
        self.e1 = ResBlock2d(cin, width, cond_dim=cond_dim)
        self.e2 = ResBlock2d(width, 2 * width, cond_dim=cond_dim, dropout=dropout)
        self.e3 = ResBlock2d(2 * width, 4 * width, cond_dim=cond_dim, dropout=dropout)
        self.e4 = ResBlock2d(4 * width, 4 * width, cond_dim=cond_dim, dropout=dropout)

        # Bidirectional 24h temporal mixing at 18x10 and 9x5 scales!
        self.tm3 = TemporalMixerBlock(4 * width, n_heads=4, dropout=dropout)
        self.tm4 = TemporalMixerBlock(4 * width, n_heads=4, dropout=dropout)

        self.d3 = ResBlock2d(4 * width + 4 * width, 3 * width, cond_dim=cond_dim, dropout=dropout)
        self.d2 = ResBlock2d(3 * width + 2 * width, 2 * width, cond_dim=cond_dim)
        self.d1 = ResBlock2d(2 * width + width, width, cond_dim=cond_dim)
        # Lightweight pixel-level 1D temporal refinement across the 24h output
        self.t_refine = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=4)
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 4, 1))

    def forward(self, x_local, x_syn):
        # x_local: (B, 24, C_loc, H, W), x_syn: (B, 24, C_syn, 17, 13)
        b, t = x_local.shape[:2]
        bt = b * t
        syn_map, cond = self.syn_enc(x_syn.reshape(bt, *x_syn.shape[2:]), self.w_lat, self.w_lon)
        # Mix synoptic context across the 24 hours of the day
        c_seq = cond.reshape(b, t, -1)
        cq = self.syn_t_norm(c_seq + self.syn_hour_pos)
        cond = (c_seq + self.syn_t_attn(cq)).reshape(bt, -1)

        pos = self.pos_emb.expand(bt, -1, -1, -1)
        x = torch.cat([x_local.reshape(bt, *x_local.shape[2:]), syn_map, pos], dim=1)
        x = F.pad(x, (0, 40 - self.w, 0, 72 - self.h), mode="replicate")

        e1 = self.e1(x, cond)
        e2 = self.e2(F.avg_pool2d(e1, 2), cond)
        e3 = self.e3(F.avg_pool2d(e2, 2), cond)
        e3 = self.tm3(e3.reshape(b, t, *e3.shape[1:])).reshape(bt, *e3.shape[1:])
        e4 = self.e4(F.avg_pool2d(e3, 2), cond)
        e4 = self.tm4(e4.reshape(b, t, *e4.shape[1:])).reshape(bt, *e4.shape[1:])

        u3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1), cond)
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1), cond)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1), cond)
        d1 = d1[..., : self.h, : self.w]
        # Pixelwise 3-hour temporal refinement
        d1_t = d1.reshape(b, t, -1, self.h, self.w).permute(0, 3, 4, 2, 1).reshape(b * self.h * self.w, -1, t)
        d1 = d1 + 0.25 * F.silu(self.t_refine(d1_t)).reshape(b, self.h, self.w, -1, t).permute(0, 4, 3, 1, 2).reshape(bt, -1, self.h, self.w)
        out = self.head(d1)
        return out.reshape(b, t, 4, self.h, self.w)


# ---------------------------------------------------------------------------
# Feature assembly + training
# ---------------------------------------------------------------------------

LOCAL_OFFSETS = [-24, -18, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12, 18, 24]
SYN_OFFSETS = [-24, -12, -6, -3, 0, 3, 6, 12, 24]
MEAN_WINDOWS = [(-72, 0), (-24, 0), (0, 24)]


def assemble_features(rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, *, arch="dual", extra_ctx=None, extra_stats=None):
    """Assemble strictly normalized (x_local, x_syn) for given context row indices."""
    mu, sd, bias, bsd, tr_sd, s_mu, s_sd, x_mu, x_sd, phys_mu, phys_sd = stats
    H, W = static_ch.shape[1:]
    n = len(rows)
    utc = ctx["utc"][rows]

    # Local temporal stack
    if arch in ("dual", "dct", "cnxt", "classic"):
        g_win = (G_ctx[ctx["win"][rows]] - mu) / sd  # (n, 15, H, W, 4)
        g_win = g_win.transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)
    else:
        # DayCycleSTUNet already sees all 24h via attention; use compact cross-day lags [-24, -6, -1, 0, +1, +6, +24]
        keep = [LOCAL_OFFSETS.index(k) for k in (-24, -6, -1, 0, 1, 6, 24)]
        g_win = (G_ctx[ctx["win"][rows][:, keep]] - mu) / sd
        g_win = g_win.transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)

    # Moving averages
    m = ((ctx["means"][rows] - mu) / sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)

    # Same-day cycle anchors
    d_init = ((ctx["day_init"][rows] - mu) / sd).transpose(0, 3, 1, 2)
    d_diff = ((G_ctx[rows] - ctx["day_init"][rows]) / sd).transpose(0, 3, 1, 2)
    d_mean = ((ctx["day_mean"][rows] - mu) / sd).transpose(0, 3, 1, 2)
    d_tr = (ctx["day_trange"][rows] / tr_sd).transpose(0, 3, 1, 2)

    # Local physical forcing at hour t
    g0 = G_ctx[rows]
    u0, v0 = g0[..., 2], g0[..., 3]
    spd = np.hypot(u0, v0)
    oro_lift = u0 * dz_dx[None] + v0 * dz_dy[None]
    cross_slope = -u0 * dz_dy[None] + v0 * dz_dx[None]
    ev = (np.clip(g0[..., 0], 0.0, 100.0) / 100.0) * saturation_vapor_pressure(g0[..., 1])
    # Local 2-hour tendency
    i_plus1 = LOCAL_OFFSETS.index(1)
    i_minus1 = LOCAL_OFFSETS.index(-1)
    dt_g = G_ctx[ctx["win"][rows, i_plus1]] - G_ctx[ctx["win"][rows, i_minus1]]  # t+1 minus t-1
    phys = np.concatenate([np.stack([spd, oro_lift, cross_slope, ev], axis=-1), dt_g], axis=-1)
    phys = ((phys - phys_mu) / phys_sd).transpose(0, 3, 1, 2)

    # Hourly climatology bias anchor + harmonics + midnight indicator
    b_ch = (bias[utc] / bsd).transpose(0, 3, 1, 2)
    ang = (2.0 * np.pi * utc / 24.0).astype(np.float32)
    time_feats = np.stack(
        [
            np.sin(ang), np.cos(ang),
            np.sin(2 * ang), np.cos(2 * ang),
            np.sin(3 * ang), np.cos(3 * ang),
            (utc == 0).astype(np.float32),
        ],
        axis=1,
    )[:, :, None, None] * np.ones((1, 1, H, W), dtype=np.float32)
    st = np.broadcast_to(static_ch[None], (n, *static_ch.shape))

    loc_parts = [g_win, m, d_init, d_diff, d_mean, d_tr, phys, b_ch, st, time_feats]
    if extra_ctx is not None and extra_stats is not None:
        e_mu, e_sd = extra_stats
        e_arr = ((extra_ctx[rows] - e_mu) / e_sd).transpose(0, 3, 1, 2).astype(np.float32)
        loc_parts.append(e_arr)
    x_local = np.concatenate(loc_parts, axis=1).astype(np.float32)

    # Synoptic 17x13 tensor
    if arch in ("dual", "dct", "cnxt", "classic"):
        syn_idx = [LOCAL_OFFSETS.index(k) for k in SYN_OFFSETS]
        xw = ((X_ctx[ctx["win"][rows][:, syn_idx]] - x_mu) / x_sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, 17, 13)
        si = ((ctx["syn_init"][rows] - x_mu) / x_sd).transpose(0, 3, 1, 2)
        sm = ((ctx["syn_mean"][rows] - x_mu) / x_sd).transpose(0, 3, 1, 2)
        sp = ((S_ctx[rows] - s_mu) / s_sd).transpose(0, 3, 1, 2)
        x_syn = np.concatenate([xw, si, sm, sp], axis=1).astype(np.float32)
    else:
        # Compact synoptic per hour (temporal attention in DayCycleSTUNet mixes across the 24h)
        syn_idx = [LOCAL_OFFSETS.index(k) for k in (-24, -6, 0, 6)]
        xw = ((X_ctx[ctx["win"][rows][:, syn_idx]] - x_mu) / x_sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, 17, 13)
        sp = ((S_ctx[rows] - s_mu) / s_sd).transpose(0, 3, 1, 2)
        x_syn = np.concatenate([xw, sp], axis=1).astype(np.float32)

    return x_local, x_syn


def compute_stats(train_rows, G_ctx, Y_train, X_ctx, S_ctx, ctx, dz_dx, dz_dy, wind_anchor=1.0):
    mu = G_ctx[train_rows].mean(axis=(0, 1, 2))
    sd = G_ctx[train_rows].std(axis=(0, 1, 2)) + 1e-6
    alpha = np.array([1.0, 1.0, wind_anchor, wind_anchor], dtype=np.float32)
    res = Y_train[train_rows] - alpha * G_ctx[train_rows]
    utc_tr = ctx["utc"][train_rows]
    bias = np.stack(
        [res[utc_tr == h].mean(axis=0) if np.any(utc_tr == h) else res.mean(axis=0) for h in range(24)]
    ).astype(np.float32)
    bsd = bias.std(axis=(0, 1, 2)) + 1e-6
    res_c = res - bias[utc_tr]
    rsd = res_c.std(axis=(0, 1, 2)) + 1e-6

    tr_sd = float(ctx["day_trange"][train_rows].std()) + 1e-6
    s_mu = S_ctx[train_rows].mean(axis=(0, 1, 2))
    s_sd = S_ctx[train_rows].std(axis=(0, 1, 2)) + 1e-6
    x_mu = X_ctx[train_rows].mean(axis=(0, 1, 2))
    x_sd = X_ctx[train_rows].std(axis=(0, 1, 2)) + 1e-6

    g0 = G_ctx[train_rows]
    u0, v0 = g0[..., 2], g0[..., 3]
    spd = np.hypot(u0, v0)
    oro_lift = u0 * dz_dx[None] + v0 * dz_dy[None]
    cross_slope = -u0 * dz_dy[None] + v0 * dz_dx[None]
    ev = (np.clip(g0[..., 0], 0.0, 100.0) / 100.0) * saturation_vapor_pressure(g0[..., 1])
    i_plus1 = LOCAL_OFFSETS.index(1)
    i_minus1 = LOCAL_OFFSETS.index(-1)
    dt_g = G_ctx[ctx["win"][train_rows, i_plus1]] - G_ctx[ctx["win"][train_rows, i_minus1]]
    phys = np.concatenate([np.stack([spd, oro_lift, cross_slope, ev], axis=-1), dt_g], axis=-1)
    phys_mu = phys.mean(axis=(0, 1, 2))
    phys_sd = phys.std(axis=(0, 1, 2)) + 1e-6

    stats = (mu, sd, bias, bsd, tr_sd, s_mu, s_sd, x_mu, x_sd, phys_mu, phys_sd)
    return stats, res_c, rsd


def pack_days(rows, x_loc, x_syn, ctx, y_norm=None, sw=None):
    """Group arbitrary context rows into (N_days, 24, ...) day cubes with validity masks."""
    dates = ctx["dates"][rows]
    utc = ctx["utc"][rows]
    uniq = np.unique(dates)
    n_days = len(uniq)
    xl = np.zeros((n_days, 24, *x_loc.shape[1:]), dtype=np.float32)
    xs = np.zeros((n_days, 24, *x_syn.shape[1:]), dtype=np.float32)
    valid = np.zeros((n_days, 24), dtype=np.float32)
    row_map = np.full((n_days, 24), -1, dtype=np.int64)
    yl = np.zeros((n_days, 24, *y_norm.shape[1:]), dtype=np.float32) if y_norm is not None else None
    swd = np.zeros((n_days, 24), dtype=np.float32) if sw is not None else None

    for di, d in enumerate(uniq):
        m = np.flatnonzero(dates == d)
        present_h = utc[m]
        for h in range(24):
            near = m[np.argmin(np.abs(present_h - h))]
            xl[di, h] = x_loc[near]
            xs[di, h] = x_syn[near]
        for idx in m:
            h = int(utc[idx])
            valid[di, h] = 1.0
            row_map[di, h] = idx
            if yl is not None:
                yl[di, h] = y_norm[idx]
            if swd is not None:
                swd[di, h] = sw[idx]
    return xl, xs, valid, row_map, yl, swd


def kaggle_hybrid_loss(out, target, w_sample, rsd_t, clim_t, mode="hybrid", var_weights=None):
    """Exact Kaggle normalized RMSE / MSE / hybrid loss with optional per-variable weighting."""
    sq_phys = ((out - target) * rsd_t) ** 2
    axes = tuple(i for i in range(sq_phys.ndim) if i != sq_phys.ndim - 3)
    w_sum = w_sample.sum().clamp_min(1e-6) * sq_phys.shape[-2] * sq_phys.shape[-1]
    mse_v = (sq_phys * w_sample).sum(dim=axes) / w_sum
    rmse_norm = torch.sqrt(mse_v + 1e-6) / clim_t
    mse_norm = mse_v / (clim_t ** 2)
    per_v = rmse_norm if mode == "rmse" else (mse_norm if mode == "mse" else 0.55 * rmse_norm + 0.45 * mse_norm)
    if var_weights is not None:
        return (per_v * var_weights).sum() / var_weights.sum()
    return per_v.mean()


def fit_predict_frame(train_rows, query_rows, G_ctx, Y_train, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, interp_mats, cfg, seed, device, arch="dual", extra_ctx=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    wa = float(cfg.get("wind_anchor", 1.0))
    alpha = np.array([1.0, 1.0, wa, wa], dtype=np.float32)
    stats, res_c, rsd = compute_stats(train_rows, G_ctx, Y_train, X_ctx, S_ctx, ctx, dz_dx, dz_dy, wind_anchor=wa)
    bias = stats[2]
    extra_stats = None
    if extra_ctx is not None:
        e_mu = extra_ctx[train_rows].mean(axis=(0, 1, 2), keepdims=True)
        e_sd = extra_ctx[train_rows].std(axis=(0, 1, 2), keepdims=True) + 1e-6
        extra_stats = (e_mu, e_sd)

    xl_tr, xs_tr = assemble_features(train_rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, arch=arch, extra_ctx=extra_ctx, extra_stats=extra_stats)
    xl_q, xs_q = assemble_features(query_rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, arch=arch, extra_ctx=extra_ctx, extra_stats=extra_stats)
    y_tr = (res_c / rsd).transpose(0, 3, 1, 2).astype(np.float32)

    utc_tr = ctx["utc"][train_rows]
    age = ctx["ah"][train_rows] - ctx["ah"][train_rows].max()
    sw = np.exp2(age / (24.0 * cfg["recency_days"])) if cfg["recency_days"] else np.ones(len(train_rows))
    sw = sw * np.where(utc_tr % 3 == 0, 1.15, 0.95)
    if cfg.get("non_zero_only", False):
        keep = utc_tr != 0
        xl_tr, xs_tr, y_tr, sw, utc_tr = xl_tr[keep], xs_tr[keep], y_tr[keep], sw[keep], utc_tr[keep]
    sw = (sw / sw.mean()).astype(np.float32)

    xl_tr_t = torch.from_numpy(xl_tr)
    xs_tr_t = torch.from_numpy(xs_tr)
    y_tr_t = torch.from_numpy(y_tr)
    sw_t = torch.from_numpy(sw)

    cls = {
        "dual": DualStreamResUNet,
        "dct": SynopticDCTConvNeXt,
        "cnxt": ConvNeXtASPPUNet,
        "classic": ClassicPhysUNet,
    }[arch]
    m_kw = dict(width=cfg["width"], dropout=cfg["dropout"])
    if arch in ("dual", "cnxt", "classic"):
        m_kw["norm"] = cfg.get("norm", "bn")
    model = cls(xl_tr.shape[1], xs_tr.shape[1], interp_mats, **m_kw).to(device)
    ema = cls(xl_tr.shape[1], xs_tr.shape[1], interp_mats, **m_kw).to(device)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * int(math.ceil(len(xl_tr) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    rsd_t = torch.tensor(rsd, device=device).view(1, 4, 1, 1)
    clim_t = torch.tensor(CLIM_RMSE, device=device)
    ww = float(cfg.get("wind_weight", 1.0))
    var_w_t = torch.tensor([1.0, 1.0, ww, ww], device=device) if ww != 1.0 else None
    mixup_a = float(cfg.get("mixup", 0.0))

    for ep in range(1, cfg["epochs"] + 1):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(xl_tr))
        tot_loss = 0.0
        n_b = 0
        for b in range(0, len(xl_tr), cfg["batch"]):
            idx = perm[b : b + cfg["batch"]]
            if len(idx) < 2:
                continue
            xb = xl_tr_t[idx].to(device)
            sb = xs_tr_t[idx].to(device)
            if cfg.get("noise", 0.0) > 0:
                xb = xb + cfg["noise"] * torch.randn_like(xb)
                sb = sb + cfg["noise"] * torch.randn_like(sb)
            yb = y_tr_t[idx].to(device)
            wb = sw_t[idx].to(device).view(-1, 1, 1, 1)
            if mixup_a > 0 and len(idx) >= 4 and np.random.rand() < 0.55:
                hb = utc_tr[idx.numpy()]
                partner = np.arange(len(idx))
                for hv in np.unique(hb):
                    mh = np.flatnonzero(hb == hv)
                    if len(mh) >= 2:
                        partner[mh] = np.roll(mh, 1)
                rp = torch.from_numpy(partner).to(device)
                lam = float(np.random.beta(mixup_a, mixup_a))
                xb = lam * xb + (1.0 - lam) * xb[rp]
                sb = lam * sb + (1.0 - lam) * sb[rp]
                yb = lam * yb + (1.0 - lam) * yb[rp]
                wb = lam * wb + (1.0 - lam) * wb[rp]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False) and device.type in ("cuda", "mps")):
                out = model(xb, sb)
            loss = kaggle_hybrid_loss(out.float(), yb, wb, rsd_t, clim_t, mode=cfg.get("loss", "hybrid"), var_weights=var_w_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.detach())
            n_b += 1
        # Update EMA once per epoch + sync Metal queue to avoid MPS async command-buffer stalls.
        with torch.no_grad():
            ema_d = 0.85 if ep > 5 else 0.50
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_d).add_(pm.detach(), alpha=1.0 - ema_d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if device.type == "mps":
            torch.mps.synchronize()
            if ep % 5 == 0:
                torch.mps.empty_cache()
        if ep == 1 or ep % 5 == 0 or ep == cfg["epochs"]:
            print(f"    [{arch} s={seed}] ep {ep:02d}/{cfg['epochs']} loss={tot_loss/n_b:.4f} ({time.time()-t_ep:.1f}s)", flush=True)

    ema.eval()
    ckpt_dir = cfg.get("save_ckpt_dir")
    if ckpt_dir is not None and cfg.get("is_test_period", False):
        ckpt_path = Path(ckpt_dir) / f"{arch}_s{seed}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        stat_names = ("mu", "sd", "bias", "bsd", "tr_sd", "s_mu", "s_sd", "x_mu", "x_sd", "phys_mu", "phys_sd")
        ckpt = {
            "arch": arch,
            "seed": int(seed),
            "c_local": int(xl_tr.shape[1]),
            "c_syn": int(xs_tr.shape[1]),
            "width": int(cfg["width"]),
            "dropout": float(cfg["dropout"]),
            "norm": cfg.get("norm", "bn"),
            "advection": bool(cfg.get("advection", False)),
            "add_solar": bool(cfg.get("add_solar", False)),
            "wind_anchor": float(wa),
            "local_offsets": list(LOCAL_OFFSETS),
            "syn_offsets": list(SYN_OFFSETS),
            "mean_windows": [list(w) for w in MEAN_WINDOWS],
            "rsd": rsd.astype(np.float32),
            "stats": {k: (np.asarray(v, dtype=np.float32) if not np.isscalar(v) else float(v)) for k, v in zip(stat_names, stats)},
            "extra_stats": (
                {"e_mu": extra_stats[0].astype(np.float32), "e_sd": extra_stats[1].astype(np.float32)}
                if extra_stats is not None
                else None
            ),
            "state_dict": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        }
        torch.save(ckpt, ckpt_path)
        print(f"    Saved checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    preds = []
    xl_q_t = torch.from_numpy(xl_q)
    xs_q_t = torch.from_numpy(xs_q)
    with torch.no_grad():
        for b in range(0, len(xl_q), 64):
            o = ema(xl_q_t[b : b + 64].to(device), xs_q_t[b : b + 64].to(device)).float().cpu().numpy()
            preds.append(o)
    out = np.concatenate(preds, axis=0)
    pred = alpha * G_ctx[query_rows] + bias[ctx["utc"][query_rows]] + out.transpose(0, 2, 3, 1) * rsd
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred.astype(np.float32)


def fit_predict_dual(*args, **kwargs):
    return fit_predict_frame(*args, arch="dual", **kwargs)


def fit_predict_dct(*args, **kwargs):
    return fit_predict_frame(*args, arch="dct", **kwargs)


def fit_predict_cnxt(*args, **kwargs):
    return fit_predict_frame(*args, arch="cnxt", **kwargs)


def fit_predict_classic(*args, **kwargs):
    return fit_predict_frame(*args, arch="classic", **kwargs)


def fit_predict_stday(train_rows, query_rows, G_ctx, Y_train, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, sample_grid, cfg, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    stats, res_c, rsd = compute_stats(train_rows, G_ctx, Y_train, X_ctx, S_ctx, ctx, dz_dx, dz_dy)
    bias = stats[2]

    # For stday, assemble ALL rows in context for query days (all 24 hours of each query day!)
    q_dates = set(ctx["dates"][query_rows])
    q_all_rows = np.flatnonzero(np.isin(ctx["dates"], list(q_dates)))
    q_pos_in_all = {int(r): i for i, r in enumerate(q_all_rows)}

    xl_tr, xs_tr = assemble_features(train_rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, arch="stday")
    xl_q, xs_q = assemble_features(q_all_rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, arch="stday")
    y_tr = (res_c / rsd).transpose(0, 3, 1, 2).astype(np.float32)

    age = ctx["ah"][train_rows] - ctx["ah"][train_rows].max()
    sw = np.exp2(age / (24.0 * cfg["recency_days"])) if cfg["recency_days"] else np.ones(len(train_rows))
    sw = sw * np.where(ctx["utc"][train_rows] % 3 == 0, 1.15, 0.95)
    sw = (sw / sw.mean()).astype(np.float32)

    d_xl_tr, d_xs_tr, d_val_tr, _, d_y_tr, d_sw_tr = pack_days(train_rows, xl_tr, xs_tr, ctx, y_tr, sw)
    d_xl_q, d_xs_q, _, d_map_q, _, _ = pack_days(q_all_rows, xl_q, xs_q, ctx)

    xl_t = torch.from_numpy(d_xl_tr)
    xs_t = torch.from_numpy(d_xs_tr)
    y_t = torch.from_numpy(d_y_tr)
    w_t = torch.from_numpy(d_sw_tr * d_val_tr)  # zero weight on missing hours

    model = DayCycleSTUNet(xl_tr.shape[1], xs_tr.shape[1], sample_grid, width=cfg["width"], dropout=cfg["dropout"]).to(device)
    ema = DayCycleSTUNet(xl_tr.shape[1], xs_tr.shape[1], sample_grid, width=cfg["width"], dropout=cfg["dropout"]).to(device)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * int(math.ceil(len(d_xl_tr) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    rsd_t = torch.tensor(rsd, device=device).view(1, 1, 4, 1, 1)
    clim_t = torch.tensor(CLIM_RMSE, device=device)

    for ep in range(1, cfg["epochs"] + 1):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(d_xl_tr))
        tot_loss = 0.0
        n_b = 0
        for b in range(0, len(d_xl_tr), cfg["batch"]):
            idx = perm[b : b + cfg["batch"]]
            xb = xl_t[idx].to(device)
            sb = xs_t[idx].to(device)
            if cfg.get("noise", 0.0) > 0:
                xb = xb + cfg["noise"] * torch.randn_like(xb)
                sb = sb + cfg["noise"] * torch.randn_like(sb)
            yb = y_t[idx].to(device)
            wb = w_t[idx].to(device).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, 24, 1, 1, 1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.get("amp", False) and device.type in ("cuda", "mps")):
                out = model(xb, sb)
            loss = kaggle_hybrid_loss(out.float(), yb, wb, rsd_t, clim_t, mode=cfg.get("loss", "hybrid"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.detach())
            n_b += 1
        with torch.no_grad():
            ema_d = 0.85 if ep > 5 else 0.50
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_d).add_(pm.detach(), alpha=1.0 - ema_d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if device.type == "mps":
            torch.mps.synchronize()
            if ep % 5 == 0:
                torch.mps.empty_cache()
        if ep == 1 or ep % 5 == 0 or ep == cfg["epochs"]:
            print(f"    [stday s={seed}] ep {ep:02d}/{cfg['epochs']} loss={tot_loss/n_b:.4f} ({time.time()-t_ep:.1f}s)", flush=True)

    ema.eval()
    xl_qt = torch.from_numpy(d_xl_q)
    xs_qt = torch.from_numpy(d_xs_q)
    outs = []
    with torch.no_grad():
        for b in range(0, len(d_xl_q), 4):
            outs.append(ema(xl_qt[b : b + 4].to(device), xs_qt[b : b + 4].to(device)).float().cpu().numpy())
    out_days = np.concatenate(outs, axis=0)  # (N_qdays, 24, 4, H, W)

    # Scatter back to exact query_rows order
    out_all = np.zeros((len(q_all_rows), 4, static_ch.shape[1], static_ch.shape[2]), dtype=np.float32)
    for di in range(len(d_map_q)):
        for h in range(24):
            idx = int(d_map_q[di, h])
            if idx >= 0:
                out_all[idx] = out_days[di, h]
    sel = np.array([q_pos_in_all[int(r)] for r in query_rows], dtype=np.int64)
    out = out_all[sel]
    pred = G_ctx[query_rows] + bias[ctx["utc"][query_rows]] + out.transpose(0, 2, 3, 1) * rsd
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred.astype(np.float32)


def skill_score(pred, truth):
    rmse = np.sqrt(((pred - truth) ** 2).mean(axis=(0, 1, 2)))
    return float(1.0 - np.mean(rmse / CLIM_RMSE)), rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("dual", "stday", "dct", "cnxt", "classic"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--wd", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--wind-weight", type=float, default=1.0)
    parser.add_argument("--wind-anchor", type=float, default=1.0)
    parser.add_argument("--non-zero-only", action="store_true")
    parser.add_argument("--norm", choices=("bn", "gn"), default="bn")
    parser.add_argument("--advection", action="store_true")
    parser.add_argument("--add-solar", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--loss", choices=("hybrid", "rmse", "mse"), default="hybrid")
    parser.add_argument("--recency-days", type=float, default=45.0)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--only", nargs="*", help="Only run specified period starts.")
    parser.add_argument("--save-ckpt-dir", type=Path, default=None, help="Save final official-test .pt weights + stats here.")
    parser.add_argument("--force-test-ckpt", action="store_true", help="Re-run official test period even if .npz exists to export .pt.")
    args = parser.parse_args()

    device = get_device()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"arch={args.arch} device={device} out={out_dir} seeds={args.seeds} epochs={args.epochs} width={args.width}", flush=True)

    times, raw, truth, test_period = forecast_series(args.data_dir.resolve(), include_test=True)
    with np.load(args.data_dir.resolve() / "static.npz") as z:
        dem = z["dem"]
        grid = {k: z[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}

    # Verify separable bilinear matrix alignment matches official interpolate_gfs to machine precision!
    interp_mats = build_bilinear_matrices(grid)
    test_interp = interpolate_gfs(raw[:2], grid)
    test_mat = torch.matmul(
        torch.matmul(interp_mats[0], torch.from_numpy(raw[:2].transpose(0, 3, 1, 2))),
        interp_mats[1].t(),
    ).numpy().transpose(0, 2, 3, 1)
    align_err = float(np.max(np.abs(test_interp - test_mat)))
    assert align_err < 1e-4, f"Bilinear matrix coordinate mismatch: {align_err}"
    print(f"Bilinear projection parity verified: max_diff={align_err:.2e}", flush=True)

    G_all = interpolate_gfs(raw, grid).astype(np.float32)
    S_all = build_synoptic_base(raw)
    static_ch, dz_dx, dz_dy = build_static_terrain(dem, grid["wrf_lats"], grid["wrf_lons"])

    extra_all = None
    extra_parts = []
    if args.advection:
        from train.cross_attn_unet import interp_shifted_gfs

        extra_parts.extend([
            interp_shifted_gfs(raw, grid, +0.25, 0.0) - G_all,
            interp_shifted_gfs(raw, grid, -0.25, 0.0) - G_all,
            interp_shifted_gfs(raw, grid, 0.0, +0.25) - G_all,
            interp_shifted_gfs(raw, grid, 0.0, -0.25) - G_all,
        ])
    if args.add_solar:
        from train.cross_attn_unet import build_solar_geometry

        grid_dem = {**grid, "dem": dem}
        extra_parts.append(build_solar_geometry(abs_hours(times), grid_dem))
    if extra_parts:
        extra_all = np.concatenate(extra_parts, axis=-1).astype(np.float32)
        print(f"Extra local channels enabled: {extra_all.shape[-1]} ch", flush=True)

    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if args.include_test and test_period:
        periods.append(test_period)

    cfg = dict(
        epochs=args.epochs,
        batch=args.batch,
        width=args.width,
        lr=args.lr,
        wd=args.wd,
        dropout=args.dropout,
        noise=args.noise,
        mixup=args.mixup,
        wind_weight=args.wind_weight,
        wind_anchor=args.wind_anchor,
        non_zero_only=args.non_zero_only,
        norm=args.norm,
        advection=args.advection,
        add_solar=args.add_solar,
        amp=args.amp,
        loss=args.loss,
        recency_days=args.recency_days,
        save_ckpt_dir=str(args.save_ckpt_dir.resolve()) if args.save_ckpt_dir else None,
    )
    fn = {
        "dual": fit_predict_dual,
        "stday": fit_predict_stday,
        "dct": fit_predict_dct,
        "cnxt": fit_predict_cnxt,
        "classic": fit_predict_classic,
    }[args.arch]

    errors = []
    report = {"arch": args.arch, "config": cfg, "seeds": args.seeds, "blocks": {}}
    for i, (start, end) in enumerate(periods):
        if args.only and start not in args.only:
            continue
        is_test = test_period is not None and (start, end) == test_period
        out_path = out_dir / f"{start}.npz"
        train_mask, query_mask = split_rows(times, start, end)
        stamps = times[query_mask]

        if out_path.exists() and not (is_test and args.force_test_ckpt):
            with np.load(out_path) as z:
                assert np.array_equal(z["times"], stamps)
                pred = z["predictions"]
            msg = f"{start}: cached"
        else:
            cfg["is_test_period"] = bool(is_test)
            t0 = time.time()
            # Strictly restrict GFS context to times < end!
            ctx_mask = times < end
            times_ctx = times[ctx_mask]
            raw_ctx = raw[ctx_mask]
            G_ctx = G_all[ctx_mask]
            S_ctx = S_all[ctx_mask]
            tr_c, q_c = split_rows(times_ctx, start, end)
            train_rows = np.flatnonzero(tr_c)
            query_rows = np.flatnonzero(q_c)
            assert np.array_equal(times_ctx[query_rows], stamps)
            ctx = build_period_context(raw_ctx, times_ctx, G_ctx, S_ctx, LOCAL_OFFSETS, MEAN_WINDOWS)

            seed_preds = []
            extra_ctx = extra_all[ctx_mask] if extra_all is not None else None
            for s in args.seeds:
                ts = time.time()
                kw = {"extra_ctx": extra_ctx} if args.arch in ("dual", "dct", "cnxt", "classic") else {}
                sp = fn(train_rows, query_rows, G_ctx, truth, raw_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, interp_mats, cfg, s, device, **kw)
                if not is_test:
                    sk_s, _ = skill_score(sp, truth[np.flatnonzero(query_mask)])
                    print(f"  {start} seed={s} ({time.time()-ts:.1f}s): skill={sk_s:.5f}", flush=True)
                else:
                    print(f"  {start} seed={s} ({time.time()-ts:.1f}s) done", flush=True)
                seed_preds.append(sp)
            pred = np.mean(seed_preds, axis=0).astype(np.float32)
            pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
            tmp = out_path.with_suffix(".tmp.npz")
            np.savez(tmp, times=stamps, predictions=pred)
            tmp.rename(out_path)
            msg = f"{start}: {len(stamps)}h ({time.time()-t0:.0f}s)"

        if not is_test:
            act = truth[np.flatnonzero(query_mask)]
            sk, rmse = skill_score(pred, act)
            report["blocks"][start] = {"skill": sk, "rmse": rmse.tolist()}
            if start != ROLLING_BOUNDARIES[0]:
                errors.append(((pred - act) ** 2).mean(axis=(1, 2)))
            msg += f" | skill={sk:.5f} RMSE={np.round(rmse, 4)}"
        print(msg, flush=True)

    if len(errors) == 4:
        pooled = np.concatenate(errors)
        rmse_p = np.sqrt(pooled.mean(axis=0))
        sk_p = float(1.0 - np.mean(rmse_p / CLIM_RMSE))
        report["pooled_439h"] = {"skill": sk_p, "rmse": rmse_p.tolist()}
        print(f"\n[{args.arch}] Standalone 439h skill: {sk_p:.6f} | RMSE={np.round(rmse_p, 5)}", flush=True)
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
