"""Reading the prepared rasters, the spatial split, and the error metrics."""

import numpy as np
import rasterio
from scipy.ndimage import binary_dilation

from .sites import RES, S1_NODATA, doy

TRAIN, VAL, TEST, BUFFER = 0, 1, 2, 3
HEIGHT_BINS = [1.5, 5, 10, 15, 20, 25, 30, 60]


def load_s2(site):
    """Sentinel-2 stack (T, 10, H, W) int16 reflectance x 10000, its dates ('YYYYMMDD') and days of year."""
    files = sorted((site.dir / "s2").glob("S2_*.tif"))
    if not files:
        raise SystemExit(f"no Sentinel-2 images in {site.dir / 's2'} (run scripts/prepare_s2.py)")
    dates = [f.stem.split("_")[1] for f in files]
    stack = np.stack([rasterio.open(f).read() for f in files])
    return stack, dates, np.array([doy(d) for d in dates])


def load_s1_matched(site, dates):
    """Date-matched Sentinel-1 (T, 2, H, W) float32 VV/VH in dB (NaN = no data), one image per S2 date."""
    files = sorted((site.dir / "s1").glob("S1_[0-9]*.tif"))
    if [f.stem.split("_")[1] for f in files] != list(dates):
        raise SystemExit(f"{site.dir / 's1'} does not match the S2 dates (run scripts/prepare_s1_matched.py)")
    out = []
    for f in files:
        a = rasterio.open(f).read().astype(np.float32)
        a[a == S1_NODATA] = np.nan
        out.append(a / 100)
    return np.stack(out)


def load_target(site, res=10):
    """LiDAR P95 canopy height (m): 0 = no vegetation, NaN = not used."""
    with rasterio.open(site.dir / f"lidar_p95_{str(res).replace('.', '_')}m.tif") as ds:
        return ds.read(1)


def make_split(site, block_km=2, frac_test=0.2, frac_val=0.1, buffer_m=500, seed=0):
    """Random split of 2 km blocks into train / val / test. Training pixels closer than 500 m to a val or test
    block become buffer."""
    nb = int(round((site.xmax - site.xmin) / (block_km * 1000)))
    order = np.random.default_rng(seed).permutation(nb * nb)
    n_test, n_val = int(frac_test * nb * nb), int(frac_val * nb * nb)
    blocks = np.full(nb * nb, TRAIN, np.uint8)
    blocks[order[:n_test]] = TEST
    blocks[order[n_test:n_test + n_val]] = VAL
    bs = site.H // nb
    split = np.kron(blocks.reshape(nb, nb), np.ones((bs, bs), np.uint8))
    held_out = binary_dilation(split != TRAIN, iterations=buffer_m // RES)
    split[(split == TRAIN) & held_out] = BUFFER
    return split


def metrics(y, p):
    e = p - y
    return dict(n=int(y.size), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                bias=float(e.mean()), r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                rmae=float(np.abs(e).mean() / y.mean()))


def metrics_by_class(y, p):
    rows = []
    for lo, hi in zip(HEIGHT_BINS[:-1], HEIGHT_BINS[1:]):
        m = (y >= lo) & (y < hi)
        if m.sum() > 50:
            e = p[m] - y[m]
            rows.append(dict(cls=f"{lo:g}-{hi:g} m", n=int(m.sum()), mae=float(np.abs(e).mean()),
                             bias=float(e.mean())))
    return rows
