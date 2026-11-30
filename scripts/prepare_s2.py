"""Sentinel-2 L2A time series, May to October of the LiDAR year, on the site grid.

THREASURE-Net uses MAJA L2A; here Sen2Cor L2A from the Microsoft Planetary Computer, screened with the scene
classification layer (SCL). As in THREASURE-Net, dates with > 50 % invalid pixels or > 10 % missing data are
dropped and at most 12 dates are kept (the least cloudy, in date order). Invalid pixels are set to -10000.
Writes s2/S2_<YYYYMMDD>.tif (10 bands, int16 reflectance x 10000) in the site folder.
"""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from chm import sites
from chm.sites import MAX_DATES, S2_BANDS, S2_NODATA

INVALID_SCL = [0, 1, 3, 8, 9, 10]  # no data, defective, cloud shadow, cloud medium / high, cirrus
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def baseline(item):
    return float(item.properties.get("s2:processing_baseline", "0"))


def read_band(site, href, resampling):
    with rasterio.open(href) as ds:
        win = from_bounds(*site.bounds, ds.transform)
        return ds.read(1, window=win, out_shape=site.shape(10), resampling=resampling, boundless=True, fill_value=0)


def mosaic(site, items, band, resampling):
    """Fill the grid from the items of one day (split granules, reprocessings)."""
    out = None
    for it in items:
        a = read_band(site, it.assets[band].href, resampling)
        if band != "SCL" and baseline(it) >= 4.0:  # processing baseline 04.00 added a +1000 reflectance offset
            a = np.where(a > 0, a.astype(np.int32) - 1000, 0)
        out = a if out is None else np.where(out == 0, a, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    args = ap.parse_args()
    site = sites.get(args.site)
    out_dir = site.dir / "s2"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    to_ll = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True)
    lon0, lat0 = to_ll.transform(site.xmin, site.ymin)
    lon1, lat1 = to_ll.transform(site.xmax, site.ymax)
    catalog = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    start, end = site.s2_period
    items = catalog.search(collections=["sentinel-2-l2a"], bbox=[lon0, lat0, lon1, lat1], datetime=f"{start}/{end}",
                           query={"eo:cloud_cover": {"lt": 80}}).item_collection()
    by_date = defaultdict(list)
    for it in items:
        if it.properties["s2:mgrs_tile"] == site.s2_tile:
            by_date[it.properties["datetime"][:10]].append(it)
    for d in by_date:
        by_date[d].sort(key=lambda it: (-baseline(it), it.properties.get("s2:nodata_pixel_percentage", 0)))
    print(f"{len(by_date)} candidate dates", flush=True)

    def screen(d):
        scl = mosaic(site, by_date[d], "SCL", Resampling.nearest)
        return d, scl, np.isin(scl, INVALID_SCL).mean(), (scl == 0).mean()

    with ThreadPoolExecutor(4) as ex:
        screened = list(ex.map(screen, sorted(by_date)))
    for d, _, invalid, nodata in screened:
        print(f"  {d}: invalid {invalid:.0%} (no data {nodata:.0%})", flush=True)
    ok = [(d, scl, invalid) for d, scl, invalid, nodata in screened if invalid <= 0.5 and nodata <= 0.1]
    ok = sorted(sorted(ok, key=lambda x: x[2])[:MAX_DATES], key=lambda x: x[0])
    print("selected:", [d for d, _, _ in ok], flush=True)

    def fetch(entry):
        d, scl, _ = entry
        bands = []
        for b in S2_BANDS:
            res = Resampling.nearest if b in ("B02", "B03", "B04", "B08") else Resampling.bilinear  # 10 m vs 20 m
            bands.append(mosaic(site, by_date[d], b, res))
        arr = np.stack(bands).astype(np.int16)
        arr[:, np.isin(scl, INVALID_SCL)] = S2_NODATA
        profile = dict(driver="GTiff", height=site.H, width=site.W, count=len(S2_BANDS), dtype="int16",
                       crs=site.crs, transform=site.transform(10), nodata=S2_NODATA, compress="zstd", predictor=2,
                       tiled=True)
        with rasterio.open(out_dir / f"S2_{d.replace('-', '')}.tif", "w", **profile) as ds:
            ds.write(arr)
            ds.descriptions = tuple(S2_BANDS)
        return d

    with ThreadPoolExecutor(4) as ex:
        for d in ex.map(fetch, ok):
            print(f"  wrote {d} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
