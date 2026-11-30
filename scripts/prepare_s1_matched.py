"""Date-matched Sentinel-1 for the early-fusion model: for each S2 date, the per-pixel median (dB) of all S1
acquisitions within +/- 6 days, all orbits, at 10 m.

Source: Planetary Computer sentinel-1-rtc (terrain-corrected gamma0, linear power). Needs the S2 images first.
Writes s1/S1_<YYYYMMDD>.tif (VV, VH, int16 dB x 100, no data -32768) in the site folder.
"""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from chm import sites
from chm.sites import S1_NODATA

WINDOW_DAYS = 6
MIN_COVER = 0.5
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def read_db(site, href):
    with rasterio.open(href) as src, WarpedVRT(src, crs=site.crs, transform=site.transform(10), width=site.W,
                                               height=site.H, resampling=Resampling.bilinear, src_nodata=src.nodata,
                                               nodata=np.nan, dtype="float32") as vrt:
        a = vrt.read(1)
    a[(a <= 0) | ~np.isfinite(a)] = np.nan
    return 10 * np.log10(a)


def to_int(a):
    return np.where(np.isfinite(a), np.clip(a * 100, -32000, 32000), S1_NODATA).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    args = ap.parse_args()
    site = sites.get(args.site)
    out_dir = site.dir / "s1"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    s2_dates = sorted(p.stem.split("_")[1] for p in (site.dir / "s2").glob("S2_*.tif"))
    if not s2_dates:
        raise SystemExit("no S2 images: run prepare_s2.py first")
    s2_dates = [date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in s2_dates]
    to_ll = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True)
    lon0, lat0 = to_ll.transform(site.xmin, site.ymin)
    lon1, lat1 = to_ll.transform(site.xmax, site.ymax)
    catalog = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    start = np.datetime64(min(s2_dates)) - np.timedelta64(WINDOW_DAYS, "D")
    end = np.datetime64(max(s2_dates)) + np.timedelta64(WINDOW_DAYS, "D")
    items = catalog.search(collections=["sentinel-1-rtc"], bbox=[lon0, lat0, lon1, lat1],
                           datetime=f"{start}/{end}").item_collection()

    acq = defaultdict(list)  # one acquisition = (day, relative orbit), possibly several slices
    for it in items:
        acq[(it.properties["datetime"][:10], it.properties["sat:relative_orbit"])].append(it)
    print(f"{len(items)} items -> {len(acq)} acquisitions", flush=True)

    def load(key):
        out = {}
        for pol in ("vv", "vh"):
            m = None
            for it in acq[key]:
                a = read_db(site, it.assets[pol].href)
                m = a if m is None else np.where(np.isnan(m), a, m)
            out[pol] = m.astype(np.float16)
        return key, out

    data = {}
    with ThreadPoolExecutor(4) as ex:
        for key, out in ex.map(load, sorted(acq)):
            cover = np.isfinite(out["vv"]).mean()
            if cover > MIN_COVER:
                data[key] = out
            print(f"  {key[0]} orbit {key[1]}: coverage {cover:.0%}", flush=True)

    profile = dict(driver="GTiff", height=site.H, width=site.W, count=2, dtype="int16", crs=site.crs,
                   transform=site.transform(10), nodata=S1_NODATA, compress="zstd", predictor=2, tiled=True)
    for d in s2_dates:
        keys = [k for k in data if abs((date.fromisoformat(k[0]) - d).days) <= WINDOW_DAYS]
        comp = [np.nanmedian(np.stack([data[k][pol].astype(np.float32) for k in keys]), axis=0) for pol in ("vv", "vh")]
        with rasterio.open(out_dir / f"S1_{d.strftime('%Y%m%d')}.tif", "w", **profile) as ds:
            ds.write(np.stack([to_int(c) for c in comp]))
            ds.descriptions = ("VV_dB_x100", "VH_dB_x100")
        print(f"  S2 date {d}: {len(keys)} S1 acquisitions", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
