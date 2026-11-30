"""Per-site data for the figures, on the CPU:  python paper/extract_site.py --site landes

- the 10 m LiDAR target and the split of the whole site, as 2 x 2 block means (1000 x 1000);
- the site centre in longitude / latitude;
- one example 2 km test block: the block with the largest gain of SCION over S2 only (no dropout, k = 12, mean
  over seeds 0-2) among the blocks with at least the median number of vegetation pixels. On that block: an S2 true
  colour image, the LiDAR target, and the predictions of the seed-0 models with all 12 dates.
Writes paper/data/site_<site>.npz and site_<site>.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer

from chm import io, sites
from chm.data import CORE, H_MEAN, H_STD, PatchData
from chm.model import FusionNet, crop
from chm.sites import RES, S2_BANDS, S2_NODATA

OUT = Path(__file__).resolve().parent / "data"
BLOCK = 2000 // RES  # 2 km blocks in 10 m pixels


def block_stats(runs):
    """{block id: dict(n, mae_s2, mae_s1, gain)}, no dropout, k = 12, mean over seeds 0-2."""
    per = {}
    for arm in ("s2_nodrop", "s1branch_nodrop"):
        acc = {}
        for s in (0, 1, 2):
            e = json.load(open(runs / f"eval_{arm}_seed{s}.json"))
            r = next(x for x in e["results"] if x["k"] == 12 and x["variant"] == "normal")
            for bid, sa, n in zip(r["blocks"]["id"], r["blocks"]["sum_abs"], r["blocks"]["n"]):
                acc.setdefault(bid, []).append((sa / n, n))
        per[arm] = {b: (float(np.mean([m for m, _ in v])), v[0][1]) for b, v in acc.items()}
    out = {}
    for b, (m2, n) in per["s2_nodrop"].items():
        m1 = per["s1branch_nodrop"][b][0]
        out[b] = dict(n=int(n), mae_s2=m2, mae_s1=m1, gain=m2 - m1)
    return out


def predict(data, site, model, cores):
    """Heights (m) of the cores with all S2 dates, float32 on the CPU."""
    b = data.batch(cores)
    d = data.doy[None].expand(len(cores), -1)
    with torch.no_grad():
        h, _, _ = model(b["x"], d, [site.doy_lidar] * len(cores), pad_mask=None,
                        s1=b["s1"] if model.mode == "s1branch" else None)
    return (crop(h)[:, 0] * H_STD + H_MEAN).clamp(min=0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    ap.add_argument("--results", default="results")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    site = sites.get(args.site)
    runs = Path(args.results) / site.name
    OUT.mkdir(parents=True, exist_ok=True)
    data = PatchData(site, "s1branch", device="cpu", verbose=True)
    split, tgt = data.split, data.target.astype(np.float32)

    t2 = np.nanmean(tgt.reshape(site.H // 2, 2, site.W // 2, 2), axis=(1, 3))
    s2 = split[::2, ::2].astype(np.uint8)
    lon, lat = Transformer.from_crs(site.crs, "EPSG:4326", always_xy=True).transform(
        (site.xmin + site.xmax) / 2, (site.ymin + site.ymax) / 2)

    st = block_stats(runs)
    nmed = float(np.median([v["n"] for v in st.values()]))
    cand = {b: v for b, v in st.items() if v["n"] >= nmed}
    bid = max(cand, key=lambda b: cand[b]["gain"])
    nb = site.W // BLOCK
    r0, c0 = (bid // nb) * BLOCK, (bid % nb) * BLOCK
    offs = [0, 64, 128, BLOCK - CORE]
    cores = [(r0 + i, c0 + j) for i in offs for j in offs]
    preds = {}
    for run in ("s2_nodrop_seed0", "s1branch_nodrop_seed0"):
        mode = json.load(open(runs / f"{run}_train.json"))["mode"]
        model = FusionNet(mode, n_tracks=len(data.tracks))
        model.load_state_dict(torch.load(runs / f"{run}_best.pt", map_location="cpu"))
        model.eval()
        mos = np.full((BLOCK, BLOCK), np.nan, np.float32)
        for (r, c), p in zip(cores, predict(data, site, model, cores)):
            mos[r - r0:r - r0 + CORE, c - c0:c - c0 + CORE] = p
        preds[run] = mos
    sl = (slice(r0, r0 + BLOCK), slice(c0, c0 + BLOCK))
    tb, vb = tgt[sl], data.veg[sl]
    mae = {k: float(np.abs(v[vb] - tb[vb]).mean()) for k, v in preds.items()}

    raw, dates, _ = io.load_s2(site)
    ti = int(np.argmin([abs(int(d[4:6]) * 31 + int(d[6:8]) - (8 * 31 + 1)) for d in dates]))  # date closest to 1 Aug
    rgb = raw[ti][[S2_BANDS.index(b) for b in ("B04", "B03", "B02")]][:, sl[0], sl[1]].astype(np.float32)
    rgb[rgb == S2_NODATA] = np.nan
    rgb = np.moveaxis(rgb, 0, -1) / 10000.0

    np.savez_compressed(OUT / f"site_{site.name}.npz", chm20=t2.astype(np.float32), split20=s2,
                        blk_rgb=rgb.astype(np.float32), blk_lidar=tb, blk_veg=vb,
                        blk_s2=preds["s2_nodrop_seed0"], blk_s1=preds["s1branch_nodrop_seed0"])
    info = dict(site=site.name, crs=site.crs, xmin=site.xmin, ymin=site.ymin, lon=lon, lat=lat, year=site.year,
                doy_lidar=site.doy_lidar, block_id=int(bid), block_rc_10m=[int(r0), int(c0)],
                block_gain_mean3=cand[bid]["gain"], block_n_veg=cand[bid]["n"], block_mae_seed0=mae,
                rgb_date=str(dates[ti]), n_blocks_test=len(st), median_veg_px=nmed, block_stats=st,
                veg_fraction_test=float(data.veg[split == io.TEST].mean()),
                split_codes=dict(train=io.TRAIN, val=io.VAL, test=io.TEST, buffer=io.BUFFER))
    json.dump(info, open(OUT / f"site_{site.name}.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("lon", "lat", "block_id", "block_gain_mean3", "block_mae_seed0")}, indent=1))


if __name__ == "__main__":
    main()
