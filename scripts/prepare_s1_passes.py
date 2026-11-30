"""Every Sentinel-1 pass of the LiDAR year over the site, at 20 m, for the S1 branch.

Source: Planetary Computer sentinel-1-rtc (terrain-corrected gamma0, linear power, 10 m). Each pass (day + relative
orbit, slices merged) is averaged into 20 m cells in linear power, then converted to dB. Passes covering < 30 % of
the grid are dropped.
Writes s1passes/S1_<datetime>_R<orbit>.tif (VV, VH, int16 dB x 100, no data -32768) and s1passes_metadata.json.
"""

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from chm import sites
from chm.sites import S1_NODATA

RES = 20
MIN_COVER = 0.30
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def read_linear(site, href):
    n = site.shape(RES)[0]
    for attempt in range(4):
        try:
            with rasterio.open(href) as src, WarpedVRT(src, crs=site.crs, transform=site.transform(RES), width=n,
                                                       height=n, resampling=Resampling.average,
                                                       src_nodata=src.nodata, nodata=np.nan, dtype="float32") as vrt:
                a = vrt.read(1)
            a[(a <= 0) | ~np.isfinite(a)] = np.nan
            return a
        except Exception as e:  # transient read errors on the remote COGs
            print("  retry", attempt, e, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(href)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    args = ap.parse_args()
    site = sites.get(args.site)
    out_dir = site.dir / "s1passes"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    to_ll = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True)
    lon0, lat0 = to_ll.transform(site.xmin, site.ymin)
    lon1, lat1 = to_ll.transform(site.xmax, site.ymax)
    catalog = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    items = list(catalog.search(collections=["sentinel-1-rtc"], bbox=[lon0, lat0, lon1, lat1],
                                datetime=f"{site.year}-01-01T00:00:00Z/{site.year}-12-31T23:59:59Z").item_collection())
    acq = defaultdict(list)
    for it in items:
        acq[(it.properties["datetime"][:10], it.properties["sat:relative_orbit"])].append(it)
    print(f"{len(items)} items -> {len(acq)} passes", flush=True)

    def load(key):
        its = sorted(acq[key], key=lambda i: i.properties["datetime"])
        out = {}
        for pol in ("vv", "vh"):
            m = None
            for it in its:
                a = read_linear(site, pc.sign(it).assets[pol].href)
                m = a if m is None else np.where(np.isnan(m), a, m)
            out[pol] = m
        return key, its, out

    n = site.shape(RES)[0]
    profile = dict(driver="GTiff", height=n, width=n, count=2, dtype="int16", crs=site.crs,
                   transform=site.transform(RES), nodata=S1_NODATA, compress="zstd", predictor=2, tiled=True,
                   blockxsize=256, blockysize=256)
    meta, dropped = [], []
    with ThreadPoolExecutor(4) as ex:
        for key, its, out in ex.map(load, sorted(acq)):
            p0 = its[0].properties
            valid = np.isfinite(out["vv"]) & np.isfinite(out["vh"])
            cover = float(valid.mean())
            dt = p0["datetime"]
            rec = dict(datetime=dt, date=key[0], platform=p0["platform"], relative_orbit=int(key[1]),
                       orbit_state=p0["sat:orbit_state"], coverage=round(cover, 4), n_slices=len(its),
                       item_ids=[i.id for i in its])
            if cover < MIN_COVER:
                dropped.append(rec)
                continue
            fn = f"S1_{dt[:19].replace('-', '').replace(':', '')}_R{int(key[1]):03d}.tif"
            arr = []
            for pol in ("vv", "vh"):
                db = 10 * np.log10(out[pol])
                arr.append(np.where(valid, np.clip(np.round(db * 100), -32000, 32000), S1_NODATA).astype(np.int16))
            with rasterio.open(out_dir / fn, "w", **profile) as ds:
                ds.write(np.stack(arr))
                ds.descriptions = ("VV_dB_x100", "VH_dB_x100")
            rec["file"] = fn
            meta.append(rec)
            print(f"  {key[0]} R{key[1]:03d} {p0['sat:orbit_state'][:4]} coverage {cover:.1%}", flush=True)
    meta.sort(key=lambda r: r["datetime"])
    doc = dict(grid=dict(crs=site.crs, xmin=site.xmin, xmax=site.xmax, ymin=site.ymin, ymax=site.ymax, res=RES,
                         width=n, height=n),
               encoding="int16 = round(10 log10(gamma0) x 100), no data -32768; band 1 VV, band 2 VH",
               min_coverage=MIN_COVER, n_items=len(items), n_passes_found=len(acq), n_passes_kept=len(meta),
               passes=meta, dropped=dropped)
    (out_dir / "s1passes_metadata.json").write_text(json.dumps(doc, indent=1))
    print(f"kept {len(meta)}, dropped {len(dropped)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
