"""Model inputs: standardised S2 stack, S1 pass tokens, targets, split, and patch batches."""

import collections
import json
import time

import numpy as np
import rasterio
import torch

from . import io
from .sites import S1_NODATA, S2_NODATA, doy

MARGIN, CORE = 24, 64  # 10 m pixels: input margin of the 4 x 4 RDB encoder, predicted core (640 m)
WIN = CORE + 2 * MARGIN  # 112 px input window
M20, WIN20 = MARGIN // 2, WIN // 2  # the same at 20 m (S1 passes)
H_MEAN, H_STD = 11.3, 13.85  # target standardisation of THREASURE-Net (m)
W_NONVEG = 0.1  # loss weight of non-vegetation pixels
DIRECTIONS = {"ascending": 0, "descending": 1}


# ------------------------------------------------------------------------------------------------- Sentinel-2
def standardise_s2(s2, s1, train_mask):
    """Per-channel standardisation with statistics of the training pixels; no data -> 0; 24 px zero border.
    Processed date by date to keep memory low. s1: optional date-matched S1 (T, 2, H, W) in dB (early fusion)."""
    T, nc = s2.shape[0], s2.shape[1] + (0 if s1 is None else s1.shape[1])

    def date(t):
        x = s2[t].astype(np.float32)
        x[s2[t] == S2_NODATA] = np.nan
        x = np.clip(x, 0, 15000)
        return x if s1 is None else np.concatenate([x, s1[t]], 0)

    acc = np.zeros((3, nc))
    for t in range(T):
        smp = date(t)[:, train_mask]
        ok = np.isfinite(smp)
        v = np.where(ok, smp, 0)
        acc[0] += ok.sum(1)
        acc[1] += v.sum(1, dtype=np.float64)
        acc[2] += (v.astype(np.float64) ** 2).sum(1)
    mean = acc[1] / acc[0]
    std = np.sqrt(acc[2] / acc[0] - mean ** 2)
    H, W = s2.shape[2:]
    out = np.zeros((T, nc, H + 2 * MARGIN, W + 2 * MARGIN), np.float16)
    for t in range(T):
        x = (date(t) - mean[:, None, None]) / std[:, None, None]
        out[t, :, MARGIN:-MARGIN, MARGIN:-MARGIN] = np.nan_to_num(x, nan=0.0)
    return torch.from_numpy(out), mean.tolist(), std.tolist()


def standardise_s2_reference(s2, train_mask):
    """Standardisation of the THREASURE-Net reference run (train_reference.py): float32 statistics over all dates
    and training pixels at once. They differ slightly from standardise_s2, so the reference checkpoint must be
    evaluated with this function."""
    x = s2.astype(np.float32)
    x[s2 == S2_NODATA] = np.nan
    x = np.clip(x, 0, 15000)
    sample = x[:, :, train_mask]
    mean, std = np.nanmean(sample, axis=(0, 2)), np.nanstd(sample, axis=(0, 2))
    x = np.nan_to_num((x - mean[None, :, None, None]) / std[None, :, None, None], nan=0.0)
    x = np.pad(x, ((0, 0), (0, 0), (MARGIN, MARGIN), (MARGIN, MARGIN)))
    return torch.from_numpy(x.astype(np.float16)), mean.tolist(), std.tolist()


# ------------------------------------------------------------------------------------------------- Sentinel-1
S1_SELECTIONS = ("s2span", "winter_s2span", "even_s2span")
WINTER_MONTHS = (11, 12, 1, 2, 3, 4)


def s1_metadata(site):
    f = site.dir / "s1passes" / "s1passes_metadata.json"
    if not f.exists():
        raise SystemExit(f"no {f} (run scripts/prepare_s1_passes.py)")
    return json.load(open(f))


def s1_tracks(site):
    """Relative orbits of the site's passes -> embedding index (sorted)."""
    return {o: i for i, o in enumerate(sorted({int(p["relative_orbit"]) for p in s1_metadata(site)["passes"]}))}


def _like(pool, ref):
    """Passes of `pool` with as many per relative orbit as in `ref`, spread evenly in date order within each orbit.
    Matching per orbit keeps the mix of viewing geometries of `ref`."""
    out = []
    for o, k in sorted(collections.Counter(p["relative_orbit"] for p in ref).items()):
        cand = [p for p in pool if p["relative_orbit"] == o]
        if len(cand) < k:
            raise SystemExit(f"relative orbit {o}: {len(cand)} passes available, {k} needed")
        out += [cand[i] for i in np.round(np.linspace(0, len(cand) - 1, k)).astype(int)]
    return sorted(out, key=lambda p: p["datetime"])


def select_passes(passes, select, s2_dates):
    """Pass subsets of the season test (None = all passes of the year):
      's2span'         passes between the first and last S2 date used (inclusive);
      'winter_s2span'  November-April passes, as many per relative orbit as 's2span';
      'even_s2span'    passes of the whole year, as many per relative orbit as 's2span', spread evenly.
    s2_dates are 'YYYYMMDD', pass dates 'YYYY-MM-DD'."""
    if select is None:
        return passes
    if select not in S1_SELECTIONS:
        raise ValueError(f"unknown S1 selection {select!r}; known: {S1_SELECTIONS}")
    day = lambda p: p["date"].replace("-", "")  # noqa: E731
    lo, hi = min(s2_dates), max(s2_dates)
    span = [p for p in passes if lo <= day(p) <= hi]
    if select == "s2span":
        out = span
    elif select == "winter_s2span":
        out = _like([p for p in passes if int(day(p)[4:6]) in WINTER_MONTHS], span)
    else:
        out = _like(passes, span)
    if not out:
        raise SystemExit(f"S1 selection {select!r} keeps no pass (S2 dates {lo}..{hi})")
    return out


def load_s1_passes(site, train_mask_10m, tracks, select=None, s2_dates=None):
    """S1 passes at 20 m as standardised [VV, VH, VH - VV] dB tokens (P, 3, 1024, 1024) float16 with a 12 px
    border, their validity (P, 1024, 1024), and per-pass day of year, orbit and direction indices. Statistics
    come from the training pixels of the selected passes."""
    passes = sorted(s1_metadata(site)["passes"], key=lambda p: p["datetime"])
    passes = select_passes(passes, select, s2_dates)
    tm20 = train_mask_10m[::2, ::2]
    raw = []
    for p in passes:
        with rasterio.open(site.dir / "s1passes" / p["file"]) as ds:
            raw.append(ds.read())  # (2, 1000, 1000) int16, dB x 100
    acc = np.zeros((3, 3))
    for a in raw:
        ok = (a[0] != S1_NODATA) & (a[1] != S1_NODATA) & tm20
        vv, vh = a[0][ok] / 100.0, a[1][ok] / 100.0
        for i, v in enumerate((vv, vh, vh - vv)):
            acc[0, i] += v.size
            acc[1, i] += v.sum()
            acc[2, i] += (v ** 2).sum()
    mean = acc[1] / acc[0]
    std = np.sqrt(acc[2] / acc[0] - mean ** 2)
    h20, w20 = site.H // 2, site.W // 2
    if any(a.shape[1:] != (h20, w20) for a in raw):
        raise SystemExit("S1 passes must be on the site's 20 m grid")
    tok = np.zeros((len(raw), 3, h20 + 2 * M20, w20 + 2 * M20), np.float16)
    val = np.zeros((len(raw), h20 + 2 * M20, w20 + 2 * M20), bool)
    sl = (slice(M20, M20 + h20), slice(M20, M20 + w20))
    for j, a in enumerate(raw):
        ok = (a[0] != S1_NODATA) & (a[1] != S1_NODATA)
        vv, vh = a[0] / 100.0, a[1] / 100.0
        for i, v in enumerate((vv, vh, vh - vv)):
            tok[j, i][sl] = np.where(ok, (v - mean[i]) / std[i], 0)
        val[j][sl] = ok
    info = dict(
        doy=torch.tensor([doy(p["date"]) for p in passes], dtype=torch.float32),
        track=torch.tensor([tracks[p["relative_orbit"]] for p in passes]),
        dir=torch.tensor([DIRECTIONS[p["orbit_state"]] for p in passes]),
        files=[p["file"] for p in passes], dates=[p["date"] for p in passes], select=select,
        mean=mean.tolist(), std=std.tolist())
    return torch.from_numpy(tok), torch.from_numpy(val), info


# ------------------------------------------------------------------------------------------------- patches
class PatchData:
    """Inputs, targets and split of one site, and batches of 112 px windows around 64 px cores."""

    def __init__(self, site, mode, device="cuda", s1_select=None, verbose=False):
        t0 = time.time()
        log = (lambda m: print(f"  data: {m} ({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda m: None)
        if s1_select is not None and mode != "s1branch":
            raise ValueError("an S1 pass selection needs mode 's1branch'")
        self.site, self.mode, self.dev = site, mode, device
        s2, self.dates, doys = io.load_s2(site)
        self.doy = torch.tensor(doys, dtype=torch.float32)
        self.split = io.make_split(site)
        train = self.split == io.TRAIN
        s1 = io.load_s1_matched(site, self.dates) if mode == "early" else None
        self.x_all, self.mean, self.std = standardise_s2(s2, s1, train)
        del s2, s1
        log("S2 standardised")
        self.n_s2ch = 10
        self.tracks = self.s1 = self.s1_valid = self.s1_info = None
        if mode == "s1branch":
            self.tracks = s1_tracks(site)
            self.s1, self.s1_valid, self.s1_info = load_s1_passes(site, train, self.tracks, s1_select, self.dates)
            log(f"{len(self.s1_info['files'])} S1 passes loaded")
        self.target = io.load_target(site, 10)
        valid = np.isfinite(self.target)
        self.veg = valid & (self.target > 0)
        self.w_train = (np.where(train, np.where(self.veg, 1.0, W_NONVEG), 0.0) * valid).astype(np.float32)
        self.tgt_std = np.where(valid, (np.nan_to_num(self.target) - H_MEAN) / H_STD, 0).astype(np.float32)
        self.T = self.x_all.shape[0]

    def cores(self, split_value, stride, min_valid, min_veg):
        """Top-left corners of cores with enough pixels of the split part and enough vegetation in it."""
        H, W = self.split.shape
        out = []
        for r in range(0, H - CORE + 1, stride):
            for c in range(0, W - CORE + 1, stride):
                s = self.split[r:r + CORE, c:c + CORE] == split_value
                v = self.veg[r:r + CORE, c:c + CORE]
                if s.mean() >= min_valid and (v & s).mean() >= min_veg:
                    out.append((r, c))
        return out

    def test_cores(self):
        """Non-overlapping tiling of the site, kept where there are test vegetation pixels."""
        H, W = self.split.shape
        rs = list(range(0, H - CORE + 1, CORE)) + ([H - CORE] if H % CORE else [])
        cs = list(range(0, W - CORE + 1, CORE)) + ([W - CORE] if W % CORE else [])
        te = self.veg & (self.split == io.TEST)
        return [(r, c) for r in rs for c in cs if te[r:r + CORE, c:c + CORE].any()]

    def batch(self, core_list, rng=None, s1_from=None, s1_mean=False):
        """Batch on the device. rng: random rot90 / flip. s1_from: take the S1 input of these cores instead
        (permutation and shuffling controls). s1_mean: S1 input replaced by its training mean (0)."""
        xs, ts, ws, vs, s1s, s1v = [], [], [], [], [], []
        s1_from = s1_from or core_list
        for (r, c), (r1, c1) in zip(core_list, s1_from):
            x = self.x_all[:, :, r:r + WIN, c:c + WIN]
            if self.mode == "early" and (s1_mean or (r1, c1) != (r, c)):
                x = x.clone()
                x[:, self.n_s2ch:] = 0 if s1_mean else self.x_all[:, self.n_s2ch:, r1:r1 + WIN, c1:c1 + WIN]
            sl = (slice(r, r + CORE), slice(c, c + CORE))
            arrs = [x, torch.from_numpy(self.tgt_std[sl]), torch.from_numpy(self.w_train[sl]),
                    torch.from_numpy(self.veg[sl].astype(np.float32))]
            if self.mode == "s1branch":
                a, b = r1 // 2, c1 // 2
                tok = self.s1[:, :, a:a + WIN20, b:b + WIN20]
                arrs += [torch.zeros_like(tok) if s1_mean else tok, self.s1_valid[:, a:a + WIN20, b:b + WIN20]]
            if rng is not None:
                k, flip = int(rng.integers(4)), bool(rng.integers(2))
                arrs = [torch.rot90(a, k, dims=(-2, -1)) for a in arrs]
                if flip:
                    arrs = [torch.flip(a, dims=(-1,)) for a in arrs]
            xs.append(arrs[0])
            ts.append(arrs[1])
            ws.append(arrs[2])
            vs.append(arrs[3])
            if self.mode == "s1branch":
                s1s.append(arrs[4])
                s1v.append(arrs[5])

        def stack(a):
            return torch.stack(a).to(self.dev, non_blocking=True)

        out = dict(x=stack(xs).float(), t=stack(ts)[:, None], w=stack(ws)[:, None], vg=stack(vs)[:, None], s1=None)
        if self.mode == "s1branch":
            val = torch.stack(s1v)
            keep = val.flatten(2).any(-1).any(0)  # drop passes with no data anywhere in the batch (swath edges)
            info = self.s1_info
            out["s1"] = dict(tok=stack(s1s)[:, keep].float(), valid=val[:, keep].to(self.dev),
                             doy=info["doy"][keep].to(self.dev), track=info["track"][keep].to(self.dev),
                             dir=info["dir"][keep].to(self.dev))
        return out


def apply_dates(b, keep, mode):
    """keep (B, T) bool: the S2 dates each sample may use. Trunk modes get a pad mask (True = dropped); early fusion
    sets the S2 channels of dropped dates to 0 (the training mean) and keeps their S1 channels."""
    keep = keep.to(b["x"].device)
    if mode == "early":
        b["x"][:, :, :10] *= keep[:, :, None, None, None].to(b["x"].dtype)
        b["pad_mask"] = None
    else:
        b["pad_mask"] = None if bool(keep.all()) else ~keep
    return b
