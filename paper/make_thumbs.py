"""Thumbnails of one Landes test window for the architecture figure (Fig. 1) and Fig. S3, on the CPU.

Picks a 640 m test core (fully in the test blocks, mostly vegetation, varied heights), runs the seed-0 date-dropout
models with all 12 S2 dates, and writes PNGs (nearest-neighbour upsampled x 8) and thumbs_info.json:
  s2_rgb_<date>.png   112 x 112 input window, true colour, common stretch
  s1_vh_<date>.png    56 x 56 S1 window (20 m), VH in dB from -22 to -8
  h_fused.png, h_s2only.png, h_aux.png, h_lidar.png   heights on the 64 x 64 core, 0-25 m
  gate.png            mean of the fusion gate over its 64 channels
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

from chm import io, sites
from chm.data import CORE, H_MEAN, H_STD, WIN, WIN20, PatchData
from chm.model import FusionNet, crop
from chm.sites import S2_BANDS

OUT = Path(__file__).resolve().parent / "figures" / "thumbs"
HMAX = 25.0
UP = 8


def save(arr01, name, up=UP):
    """arr01: (h, w) or (h, w, 3) in [0, 1]."""
    a = (np.clip(arr01, 0, 1) * 255).round().astype(np.uint8)
    Image.fromarray(a).resize((a.shape[1] * up, a.shape[0] * up), Image.NEAREST).save(OUT / name)


def pick_core(data):
    te = data.split == io.TEST
    best, best_score = None, -1
    for r, c in data.test_cores():
        if not te[r:r + CORE, c:c + CORE].all():
            continue
        t = data.target[r:r + CORE, c:c + CORE]
        v = data.veg[r:r + CORE, c:c + CORE]
        if not np.isfinite(t).all() or v.mean() < 0.6:
            continue
        score = float(np.nanstd(t[v])) * min(1.0, (t[v] > 15).mean() * 5) * min(1.0, (~v).mean() * 10 + 0.3)
        if score > best_score:
            best, best_score = (r, c), score
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    torch.set_num_threads(6)
    site = sites.get("landes")
    runs = Path(args.results) / site.name
    OUT.mkdir(parents=True, exist_ok=True)
    data = PatchData(site, "s1branch", device="cpu")
    best = pick_core(data)
    r, c = best
    b = data.batch([best])
    d = data.doy[None]
    res = {}
    for run in ("s1branch_seed0", "s2_seed0"):
        mode = json.load(open(runs / f"{run}_train.json"))["mode"]
        model = FusionNet(mode, n_tracks=len(data.tracks))
        model.load_state_dict(torch.load(runs / f"{run}_best.pt", map_location="cpu"))
        model.eval()
        with torch.no_grad():
            h, _, extra = model(b["x"], d, [site.doy_lidar], pad_mask=None, s1=b["s1"] if mode == "s1branch" else None)
        res[run] = dict(h=(crop(h)[0, 0] * H_STD + H_MEAN).clamp(min=0).numpy())
        if extra:
            res[run]["aux"] = (crop(extra["aux"])[0, 0] * H_STD + H_MEAN).clamp(min=0).numpy()
            res[run]["gate"] = crop(extra["gate"])[0].mean(0).numpy()
            res[run]["tanh_alpha"] = float(torch.tanh(model.alpha))

    t = data.target[r:r + CORE, c:c + CORE]
    v = data.veg[r:r + CORE, c:c + CORE]
    cmap = colormaps["YlGn"]
    maps = dict(h_fused=res["s1branch_seed0"]["h"], h_s2only=res["s2_seed0"]["h"], h_aux=res["s1branch_seed0"]["aux"],
                h_lidar=np.nan_to_num(t))
    mae = {k: float(np.abs(m[v] - t[v]).mean()) for k, m in maps.items() if k != "h_lidar"}
    for k, m in maps.items():
        save(cmap(np.clip(m / HMAX, 0, 1))[..., :3], f"{k}.png")
    g = res["s1branch_seed0"]["gate"]
    save(colormaps["Purples"](np.clip((g - 0.3) / 0.6, 0, 1))[..., :3], "gate.png")

    # S2 true colour, back in reflectance x 10000
    x = b["x"][0].numpy()
    mean, std = np.array(data.mean)[:10], np.array(data.std)[:10]
    refl = x * std[None, :, None, None] + mean[None, :, None, None]
    rgb_idx = [S2_BANDS.index(band) for band in ("B04", "B03", "B02")]
    lo, hi = 0.0, float(np.percentile(refl[:, rgb_idx], 99.0))
    s2_dates = []
    for ti in (0, 4, 11):
        save(((np.moveaxis(refl[ti, rgb_idx], 0, -1) - lo) / (hi - lo)) ** (1 / 1.6), f"s2_rgb_{data.dates[ti]}.png")
        s2_dates.append(str(data.dates[ti]))

    # S1 VH (dB): three passes, near days 20, 200 and 300
    tok = b["s1"]["tok"][0].numpy()
    s1m, s1s = data.s1_info["mean"], data.s1_info["std"]
    in_window = data.s1_valid[:, r // 2:r // 2 + WIN20, c // 2:c // 2 + WIN20].flatten(1).any(1)
    files = [data.s1_info["files"][i] for i in torch.nonzero(in_window).flatten().tolist()]
    doys = b["s1"]["doy"].numpy().tolist()
    dirs = b["s1"]["dir"].numpy().tolist()
    vh = tok[:, 1] * s1s[1] + s1m[1]
    s1_used = []
    for target_doy in (20, 200, 300):
        j = int(np.argmin([abs(dd - target_doy) for dd in doys]))
        save(np.clip((vh[j] + 22.0) / 14.0, 0, 1), f"s1_vh_{files[j].split('_')[1]}.png", up=UP * 2)
        s1_used.append(dict(file=files[j], doy=doys[j], direction="ascending" if dirs[j] == 0 else "descending"))

    stops = lambda cm: [[round(i / 8, 3), [round(float(u), 4) for u in cm(i / 8)[:3]]] for i in range(9)]  # noqa: E731
    info = dict(site=site.name, core_rc_10m=best, core_size_px=CORE, window_px=WIN, s2_dates_shown=s2_dates,
                s2_all_dates=[str(dd) for dd in data.dates], n_s1_passes_in_window=len(files), s1_shown=s1_used,
                s2_rgb_stretch=[lo, hi], s1_vh_stretch_db=[-22.0, -8.0], height_max_m=HMAX, height_cmap="YlGn",
                gate_cmap="Purples", gate_range=[0.3, 0.9], gate_mean=float(g.mean()),
                tanh_alpha=res["s1branch_seed0"]["tanh_alpha"], mae_on_core_m=mae,
                lidar_mean_veg_m=float(t[v].mean()), veg_fraction=float(v.mean()),
                colormap_stops=stops(cmap), gate_colormap_stops=stops(colormaps["Purples"]))
    json.dump(info, open(OUT / "thumbs_info.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("core_rc_10m", "s2_dates_shown", "mae_on_core_m", "gate_mean")}, indent=1))


if __name__ == "__main__":
    main()
