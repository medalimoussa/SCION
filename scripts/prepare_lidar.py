"""LiDAR HD reference heights (P95) at 10, 5 and 2.5 m on the site grid.

Source: the IGN LiDAR HD canopy height model (MNH, 0.5 m) and the 2D LiDAR HD classification map, both read from
the Géoplateforme WMS-R directly in the site's UTM zone. THREASURE-Net takes the P95 of the high-vegetation LiDAR
points of each pixel; here it is the P95 of the 0.5 m MNH pixels of the vegetation class.

Rules:
  * high vegetation = LiDAR vegetation class and MNH >= 1.5 m (buildings and other classes are excluded);
  * pixel target = P95 of its high-vegetation pixels, or 0 (no vegetation) if they cover < 5 % of the pixel;
  * inside crop parcels (RPG) of the LiDAR year, targets below 5 m are set to 0 (crops, grass);
  * pixels with < 50 % LiDAR coverage, or flown in another year, are NaN (not used).
Writes lidar_p95_<res>m.tif and lidar_flight_dates.json in the site folder.
"""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.features import rasterize
from shapely.geometry import box
from shapely.geometry import shape as to_shape

from chm import sites
from chm.sites import CROP_MAX_HEIGHT, TARGET_RES, VEG_MIN_HEIGHT

WMS = "https://data.geopf.fr/wms-r"
WFS = "https://data.geopf.fr/wfs/ows"
MNH_LAYER = "IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
CLASS_LAYER = "IGNF_LIDAR-HD_CLASS"
VEG_RGBA = (70, 150, 60, 255)  # medium and high vegetation share this colour in the class map
CHUNK = 1000  # m
PIX = 0.5  # m, MNH resolution
session = requests.Session()


def get(url, params, retries=6, expect=None, timeout=120):
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200 and (expect is None or expect in r.headers.get("content-type", "")):
                return r
            msg = f"HTTP {r.status_code} {r.headers.get('content-type')} {r.text[:200]!r}"
        except requests.RequestException as e:
            msg = repr(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed after {retries} tries: {msg}")


def wfs_features(site, typename, sub=5000, page=5000):
    """All features of a WFS layer inside the site box, fetched in sub-boxes with paging."""
    xmin, ymin, xmax, ymax = site.bounds
    crs_urn = f"urn:ogc:def:crs:{site.crs.replace(':', '::')}"
    feats = {}
    for x0 in range(xmin, xmax, sub):
        for y0 in range(ymin, ymax, sub):
            start = 0
            while True:
                r = get(WFS, dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=typename,
                                  OUTPUTFORMAT="application/json", SRSNAME=site.crs, COUNT=page, STARTINDEX=start,
                                  BBOX=f"{x0},{y0},{min(x0 + sub, xmax)},{min(y0 + sub, ymax)},{crs_urn}"))
                fs = r.json().get("features", [])
                for f in fs:
                    feats[f.get("id") or json.dumps(f["geometry"])[:200]] = f
                if len(fs) < page:
                    break
                start += page
    return list(feats.values())


def masked_p95(values, keep):
    """Row-wise 95th percentile of `values` where `keep` (numpy 'linear' method), NaN where nothing is kept."""
    s = np.sort(np.where(keep, values, np.nan), axis=1)  # NaNs last
    k = keep.sum(1)
    idx = 0.95 * np.maximum(k - 1, 0)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, np.maximum(k - 1, 0))
    v_lo = np.take_along_axis(s, lo[:, None], 1)[:, 0]
    v_hi = np.take_along_axis(s, hi[:, None], 1)[:, 0]
    p = v_lo + (v_hi - v_lo) * (idx - lo)
    p[k == 0] = np.nan
    return p


def blocks(a, bs):
    n = a.shape[0] // bs
    return a.reshape(n, bs, n, bs).transpose(0, 2, 1, 3).reshape(n * n, bs * bs), n


def process_chunk(site, x0, y0):
    """One 1 km chunk (MNH + classification) -> {res: (p95, high-vegetation fraction, valid fraction)}."""
    n = int(CHUNK / PIX)
    common = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", STYLES="", CRS=site.crs,
                  BBOX=f"{x0},{y0},{x0 + CHUNK},{y0 + CHUNK}", WIDTH=n, HEIGHT=n)
    r = get(WMS, dict(common, LAYERS=MNH_LAYER, FORMAT="image/geotiff"), expect="tiff")
    with rasterio.open(io.BytesIO(r.content)) as ds:
        mnh = ds.read(1).astype(np.float32)
        nodata = ds.nodata
    r = get(WMS, dict(common, LAYERS=CLASS_LAYER, FORMAT="image/png"), expect="png")
    veg_class = (np.array(Image.open(io.BytesIO(r.content)).convert("RGBA")) == VEG_RGBA).all(-1)
    valid = np.isfinite(mnh) & (mnh != nodata) & (mnh > -50)
    hv = valid & veg_class & (mnh >= VEG_MIN_HEIGHT)
    out = {}
    for res in TARGET_RES:
        bs = int(round(res / PIX))
        mb, nb = blocks(mnh, bs)
        hb, _ = blocks(hv, bs)
        vb, _ = blocks(valid, bs)
        hv_frac = hb.mean(1)
        p95 = np.where(hv_frac >= 0.05, masked_p95(mb, hb), 0.0)
        out[res] = (p95.reshape(nb, nb).astype(np.float32), hv_frac.reshape(nb, nb).astype(np.float32),
                    vb.mean(1).reshape(nb, nb).astype(np.float32))
    return x0, y0, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    ap.add_argument("--limit", type=int, help="process only the first N chunks (quick test)")
    args = ap.parse_args()
    site = sites.get(args.site)
    site.dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. LiDAR tiles flown in the site year, and the flight dates over the box
    tiles = wfs_features(site, "IGNF_LIDAR-HD_METADONNEE:metadata", sub=20000)
    years = {}
    for f in tiles:
        years.setdefault(f["properties"]["date_debut_acquisition"][:4], []).append(to_shape(f["geometry"]))
    print("LiDAR tiles per year:", {y: len(g) for y, g in years.items()}, flush=True)
    bbox, area = box(*site.bounds), {}
    for f in tiles:
        p = f["properties"]
        k = (p["code_mission"], p["date_debut_acquisition"][:10], p["date_fin_acquisition"][:10])
        area[k] = area.get(k, 0.0) + to_shape(f["geometry"]).intersection(bbox).area / 1e6
    rows = [dict(mission=k[0], start=k[1], end=k[2], km2=round(v, 2)) for k, v in sorted(area.items()) if v > 0]
    (site.dir / "lidar_flight_dates.json").write_text(json.dumps(dict(box_km2=bbox.area / 1e6, tiles=rows), indent=1))
    in_year = rasterize(((g, 1) for g in years.get(str(site.year), [])), out_shape=site.shape(10),
                        transform=site.transform(10), fill=0, dtype="uint8").astype(bool)

    # 2. crop parcels of the same year
    rpg = [to_shape(f["geometry"]) for f in wfs_features(site, site.rpg_layer)]
    print(f"{len(rpg)} crop parcels ({time.time() - t0:.0f} s)", flush=True)

    # 3. MNH chunks -> P95 per resolution
    arrays = {res: [np.full(site.shape(res), np.nan, np.float32) for _ in range(3)] for res in TARGET_RES}
    jobs = [(x0, y0) for y0 in range(site.ymin, site.ymax, CHUNK) for x0 in range(site.xmin, site.xmax, CHUNK)]
    jobs = jobs[:args.limit] if args.limit else jobs
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(process_chunk, site, x0, y0) for x0, y0 in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            x0, y0, out = fut.result()
            for res, vals in out.items():
                n = vals[0].shape[0]
                r0 = int(round((site.ymax - (y0 + CHUNK)) / res))
                c0 = int(round((x0 - site.xmin) / res))
                for arr, v in zip(arrays[res], vals):
                    arr[r0:r0 + n, c0:c0 + n] = v
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} chunks ({time.time() - t0:.0f} s)", flush=True)

    # 4. masks and output
    for res in TARGET_RES:
        p95, _, valid_frac = arrays[res]
        crop = rasterize(((g, 1) for g in rpg), out_shape=site.shape(res), transform=site.transform(res),
                         fill=0, dtype="uint8").astype(bool)
        flown = np.kron(in_year, np.ones((int(10 / res),) * 2, bool)) if res < 10 else in_year
        p95 = np.where(crop & (p95 < CROP_MAX_HEIGHT), 0.0, p95)
        p95 = np.where((valid_frac >= 0.5) & flown, p95, np.nan).astype(np.float32)
        profile = dict(driver="GTiff", height=p95.shape[0], width=p95.shape[1], count=1, dtype="float32",
                       crs=site.crs, transform=site.transform(res), nodata=np.nan, compress="zstd", predictor=3,
                       tiled=True)
        with rasterio.open(site.dir / f"lidar_p95_{str(res).replace('.', '_')}m.tif", "w", **profile) as ds:
            ds.write(p95, 1)
        veg = p95 > 0
        print(f"{res} m: valid {np.isfinite(p95).mean():.1%}, vegetation {veg.sum() / np.isfinite(p95).sum():.1%} "
              f"of valid, mean height {np.nanmean(np.where(veg, p95, np.nan)):.1f} m", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
