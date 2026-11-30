"""Data figures of the paper, from the result files:  python paper/make_figures.py [names...]

Reads results/<site>/ (evaluations, training logs, summary.json), paper/data/site_<site>.npz/.json
(extract_site.py), the S1 pass metadata, paper/figures/thumbs/ (make_thumbs.py), and the Natural Earth
1:50m countries (paper/data/naturalearth/ne_50m_admin_0_countries.geojson) for the locator map.
Writes paper/figures/fig_<name>.pdf and .png.
"""

import glob
import json
import os
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import (C_EARLY, C_S1, C_S2, C_SHUF, COL_W, GRID, INK, INK2, TXT_W, cmap_diverging,  # noqa: E402
                      cmap_height, setup)

from chm import sites  # noqa: E402
from chm.data import s1_metadata  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("CHM_RESULTS", "results"))
DATA = HERE / "data"
FIGS = HERE / "figures"
SITES = ("landes", "bouconne", "gerardmer")  # this order fixes the bootstrap random stream
MAP_VMAX = {"landes": 30, "bouconne": 30, "gerardmer": 45}  # m; a fifth of the Gérardmer block is above 30 m
NAME = {"landes": "Landes", "bouconne": "Bouconne", "gerardmer": "Gérardmer"}
MARK = {"landes": "o", "bouconne": "^", "gerardmer": "s"}
FILL = {"landes": INK2, "bouconne": "white", "gerardmer": "#bdbcb6"}
KS = (1, 2, 3, 6, 12)
N_BOOT = 2000


def passes(site):
    return s1_metadata(sites.get(site))["passes"]


# ------------------------------------------------------------------------------------------------- results
def evals(site):
    """{(arm, seed): evaluation} for every eval_<arm>_seed<n>.json of the site."""
    out = {}
    for f in sorted(glob.glob(str(RES / site / "eval_*_seed*.json"))):
        e = json.load(open(f))
        out[(e["arm"], e["seed"])] = e
    return out


def mae_k(e, k):
    return e["summary"][f"normal_k{k}"]["mean_mae"]


def blocks_k(e, k):
    """Block ids, |error| sums averaged over the date subsets of k, and pixel counts."""
    rs = [r for r in e["results"] if r["k"] == k and r["variant"] == "normal"]
    S = np.mean([r["blocks"]["sum_abs"] for r in rs], axis=0)
    return rs[0]["blocks"]["id"], np.array(S, float), np.array(rs[0]["blocks"]["n"], float)


def gain_boot(E, base, test, k, rng, seeds=None):
    """Seed-paired gain MAE(base) - MAE(test) with a block x seed bootstrap interval. Averaging block sums over the
    date subsets approximates the per-subset MAE average of aggregate.py (exact at k = 12)."""
    sb = sorted({s for a, s in E if a == base})
    st = sorted({s for a, s in E if a == test})
    seeds = seeds or sorted(set(sb) & set(st))
    if not seeds:
        return None
    A = [blocks_k(E[(base, s)], k) for s in seeds]
    B = [blocks_k(E[(test, s)], k) for s in seeds]
    nb = len(A[0][0])
    pa = np.array([mae_k(E[(base, s)], k) for s in seeds])
    pb = np.array([mae_k(E[(test, s)], k) for s in seeds])
    w = rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(float)
    ma = np.stack([(w * S).sum(1) / (w * N).sum(1) for _, S, N in A], 1)
    mb = np.stack([(w * S).sum(1) / (w * N).sum(1) for _, S, N in B], 1)
    sidx = rng.integers(len(seeds), size=(N_BOOT, len(seeds)))
    g = np.take_along_axis(ma, sidx, 1).mean(1) - np.take_along_axis(mb, sidx, 1).mean(1)
    lo, hi = np.percentile(g, [2.5, 97.5])
    return dict(seeds=seeds, gain=float(pa.mean() - pb.mean()), per_seed=(pa - pb).tolist(), ci=[float(lo), float(hi)])


# ------------------------------------------------------------------------------------------------- figures
def fig_kcurve():
    """Test MAE vs the number of clear S2 dates: one row per site, models trained with date dropout (left) and without
    (right, dashed). Open markers: k < 12 without date dropout, outside the training conditions. Each panel has its
    own y-scale, so that the comparison within each training regime stays readable."""
    from matplotlib.ticker import MaxNLocator
    arms = [("s2_nodrop", "S2 only, no dropout", C_S2, "--", "o"),
            ("s1branch_nodrop", "SCION, no dropout", C_S1, "--", "s"),
            ("s2", "S2 only, date dropout", C_S2, "-", "o"),
            ("s1branch", "SCION, date dropout", C_S1, "-", "s"),
            ("early_drop", "Early fusion, date dropout", C_EARLY, "-", "^")]
    layer = {"early_drop": 0, "s2": 1, "s2_nodrop": 1, "s1branch": 2, "s1branch_nodrop": 2}  # SCION drawn on top
    fig, axes = plt.subplots(len(SITES), 2, figsize=(COL_W, 3.475), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.06, hspace=0.04)
    ks = np.array(KS)
    for r, site in enumerate(SITES):
        E = evals(site)
        for arm, lab, col, ls, mk in arms:
            seeds = sorted(s for a, s in E if a == arm)
            if not seeds:
                continue
            M = np.array([[mae_k(E[(arm, s)], k) for k in KS] for s in seeds])
            m = M.mean(0)
            drop = ls == "-"
            ax, z = axes[r, 0 if drop else 1], layer[arm]
            if len(seeds) > 1:
                ax.fill_between(ks, M.min(0), M.max(0), color=col, alpha=0.13, lw=0, zorder=1)
            ax.plot(ks, m, ls=ls, color=col, zorder=3 + z)
            inside = drop | (ks == 12)  # without date dropout, only k = 12 matches the training conditions
            ax.plot(ks[inside], m[inside], ls="none", marker=mk, ms=3.6, color=col, mew=1.0, zorder=6 + z)
            ax.plot(ks[~inside], m[~inside], ls="none", marker=mk, ms=3.6, color=col, mfc="white", mew=1.0,
                    zorder=6 + z)
        for ax in axes[r]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(KS)
            ax.set_xticklabels([str(k) for k in KS])
            ax.minorticks_off()
            ax.grid(axis="x", visible=False)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axes[r, 1].text(0.97, 0.95, NAME[site], transform=axes[r, 1].transAxes, ha="right", va="top",
                        fontweight="bold")
    axes[0, 0].set_title("With date dropout", pad=3)
    axes[0, 1].set_title("Without date dropout", pad=3)
    fig.supylabel("Test MAE (m)", fontsize=8.5)
    fig.supxlabel("Number of clear Sentinel-2 dates at test time, $k$", fontsize=8.5)
    hs = [Line2D([], [], color=C_S2, marker="o", ms=3.6, label="S2 only"),
          Line2D([], [], color=C_S1, marker="s", ms=3.6, label="SCION"),
          Line2D([], [], color=C_EARLY, marker="^", ms=3.6, label="Early fusion")]
    fig.legend(handles=hs, loc="outside upper center", ncol=3, handlelength=2.0, columnspacing=1.2,
               handletextpad=0.4)
    save(fig, "kcurve")


SEASON_ARMS = [("s1win_nodrop", "Optical period"), ("s1winter_nodrop", "Nov.–Apr., same count"),
               ("s1even_nodrop", "Year-round, same count"), ("s1branch_nodrop", "All passes of the year"),
               ("s1shuf_nodrop", "Shuffled S1 (control)")]


def fig_season():
    """k = 12 gain over S2 only for each S1 pass subset. Bars: seed 0, which every subset has, with a block-bootstrap
    95 % interval. Dots: each available seed, paired with the same seed of S2 only."""
    rng = np.random.default_rng(20261117)
    fig, axes = plt.subplots(1, len(SITES), figsize=(COL_W, 1.85), sharey=True)
    ys = np.arange(len(SEASON_ARMS))[::-1]
    for ax, site in zip(axes, SITES):
        E = evals(site)
        n_all = len(passes(site))
        for y, (arm, lab) in zip(ys, SEASON_ARMS):
            if (arm, 0) not in E:
                ax.text(0.01, y, "not run", va="center", ha="left", fontsize=7.2, color=INK2, style="italic")
                continue
            g0 = gain_boot(E, "s2_nodrop", arm, 12, rng, seeds=[0])
            ga = gain_boot(E, "s2_nodrop", arm, 12, rng)
            npass = E[(arm, 0)].get("n_s1_passes", n_all)
            col = C_SHUF if arm == "s1shuf_nodrop" else C_S1
            ax.barh(y, g0["gain"], height=0.62, color=col, alpha=0.92, edgecolor="none", zorder=2)
            ax.errorbar(g0["gain"], y, xerr=[[g0["gain"] - g0["ci"][0]], [g0["ci"][1] - g0["gain"]]], fmt="none",
                        ecolor=INK, elinewidth=0.7, capsize=1.6, zorder=3)
            if len(ga["per_seed"]) > 1:
                ax.scatter(ga["per_seed"], np.full(len(ga["per_seed"]), y) + 0.0, s=9, color="white",
                           edgecolor=INK, linewidth=0.6, zorder=4)
            xt = max(g0["ci"][1], max(ga["per_seed"]), 0.0) + 0.02
            ax.text(xt, y, f"{npass}", va="center", ha="left", fontsize=7, color=INK2)
        ax.axvline(0, color=INK2, lw=0.6, zorder=1)
        ax.set_title(NAME[site], fontweight="bold", pad=2)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab in SEASON_ARMS], fontsize=7.6)
    for ax in axes:
        ax.set_xlim(-0.2, 0.5)
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_xticklabels(["0", "0.2", "0.4"])
        ax.set_xlabel("Gain (m)")
    fig.tight_layout(w_pad=0.25)
    save(fig, "season")


def fig_classes_blocks():
    """(a-c) MAE per LiDAR height class, S2 only vs SCION (no dropout, k = 12, mean of 3 seeds);
    (d) gain of each test block vs its number of vegetation pixels."""
    fig = plt.figure(figsize=(TXT_W, 1.85))
    gs = fig.add_gridspec(1, len(SITES) + 1, width_ratios=[1] * len(SITES) + [1.15], wspace=0.5)
    for j, site in enumerate(SITES):
        ax = fig.add_subplot(gs[0, j])
        s = json.load(open(RES / site / "summary.json"))
        c2 = s["arms"]["s2_nodrop"]["by_class"]["12"]
        c1 = s["arms"]["s1branch_nodrop"]["by_class"]["12"]
        cls = list(c2)
        y = np.arange(len(cls))[::-1]
        for yi, c in zip(y, cls):
            ax.plot([c2[c]["mae"], c1[c]["mae"]], [yi, yi], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
        ax.scatter([c2[c]["mae"] for c in cls], y, s=18, facecolor="white", edgecolor=C_S2, linewidth=1.1, zorder=4,
                   label="S2 only")
        ax.scatter([c1[c]["mae"] for c in cls], y, s=11, color=C_S1, marker="s", zorder=3, label="SCION")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}\n({c2[c]['n'] / 1000:.0f}k px)" if c2[c]["n"] >= 1000 else f"{c}\n({c2[c]['n']} px)"
                            for c in cls], fontsize=7.2)
        ax.set_xlabel("Test MAE (m)")
        ax.set_title(f"({'abc'[j]}) {NAME[site]}", fontsize=8.5, pad=3)
        ax.grid(axis="y", visible=False)
        if j == 0:
            ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    ax = fig.add_subplot(gs[0, len(SITES)])
    for site in SITES:
        st = json.load(open(DATA / f"site_{site}.json"))["block_stats"]
        n = np.array([v["n"] for v in st.values()]) / 1000
        g = np.array([v["gain"] for v in st.values()])
        ax.scatter(n, g, s=14, marker=MARK[site], facecolor=FILL[site], edgecolor=INK, linewidth=0.6,
                   label=NAME[site], zorder=3)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_ylim(-0.03, 0.64)
    ax.set_xlabel("Vegetation pixels ($10^3$)")
    ax.set_ylabel("Block gain (m)")
    ax.set_title(f"({'abcd'[len(SITES)]}) Gain per test block", fontsize=8.5, pad=3)
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.2, scatterpoints=1)
    save(fig, "classes_blocks")


def fig_timeline():
    """Acquisitions of the LiDAR year: S2 dates used, S1 passes by relative orbit, LiDAR flight, S2 date span."""
    nrow = [len({(p["relative_orbit"], p["orbit_state"]) for p in passes(s)}) + 1 for s in SITES]
    fig, axes = plt.subplots(len(SITES), 1, figsize=(COL_W, 0.3 + 0.155 * sum(nrow) + 0.25 * len(SITES)),
                             gridspec_kw=dict(height_ratios=nrow))
    doy = lambda d: d.timetuple().tm_yday  # noqa: E731
    for ax, site in zip(axes, SITES):
        tr = json.load(open(RES / site / "s2_nodrop_seed0_train.json"))
        year = sites.get(site).year
        d2 = [date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in tr["dates"]]
        ps = passes(site)
        orbits = sorted({(p["relative_orbit"], p["orbit_state"]) for p in ps})
        lo, hi = doy(min(d2)), doy(max(d2))
        ax.axvspan(lo, hi, color="#e9e8e4", zorder=0, lw=0)
        for x0, x1 in ((1, doy(date(year, 4, 30))), (doy(date(year, 11, 1)), 365)):
            ax.axvspan(x0, x1, facecolor="none", edgecolor="#c9c8c3", hatch="////", lw=0, zorder=0)
        rows = [f"R{o} {'asc' if st.startswith('a') else 'desc'}" for o, st in orbits] + ["S2"]
        for i, (o, st) in enumerate(orbits):
            xs = [doy(date.fromisoformat(p["date"])) for p in ps if (p["relative_orbit"], p["orbit_state"]) == (o, st)]
            ax.scatter(xs, np.full(len(xs), i), s=5, color=C_S1, zorder=3, lw=0)
        ax.scatter([doy(d) for d in d2], np.full(len(d2), len(orbits)), s=18, marker="|", color=C_S2, lw=1.2, zorder=3)
        ax.axvline(sites.get(site).doy_lidar, color=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=7.4)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlim(1, 365)
        ax.set_xticks([doy(date(year, m, 1)) for m in range(1, 13)])
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{NAME[site]} ({year}): {len(d2)} S2 dates, {len(ps)} S1 passes", fontsize=8.5, pad=2)
    fig.tight_layout(h_pad=0.5)
    save(fig, "timeline")


def fig_sites():
    """(a) locator map; (b-d) LiDAR canopy height of each site with its test and validation blocks."""
    fig = plt.figure(figsize=(TXT_W, 2.0))
    gs = fig.add_gridspec(1, len(SITES) + 2, width_ratios=[0.9] + [1] * len(SITES) + [0.06], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    geo = json.load(open(DATA / "naturalearth" / "ne_50m_admin_0_countries.geojson"))
    for f in geo["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        is_fr = f["properties"].get("ADM0_A3") == "FRA"
        for poly in polys:
            ring = np.array(poly[0])
            if ring[:, 0].max() < -6 or ring[:, 0].min() > 10.5 or ring[:, 1].max() < 41 or ring[:, 1].min() > 51.5:
                continue
            ax.fill(ring[:, 0], ring[:, 1], color="#ecebe7" if is_fr else "#f7f7f5", ec=INK2 if is_fr else "#c9c8c3",
                    lw=0.5 if is_fr else 0.3, zorder=1 if not is_fr else 2)
    lab_pos = {"landes": ((-5, 5), "right", "bottom"), "bouconne": ((5, -2), "left", "top"),
               "gerardmer": ((-5, 5), "right", "bottom")}
    for site in SITES:
        info = json.load(open(DATA / f"site_{site}.json"))
        ax.scatter(info["lon"], info["lat"], marker=MARK[site], s=26, color=INK, zorder=4)
        (dx, dy), ha, va = lab_pos[site]
        ax.annotate(NAME[site], (info["lon"], info["lat"]), xytext=(dx, dy), ha=ha, va=va,
                    textcoords="offset points", fontsize=8, zorder=5)
    ax.set_xlim(-5.5, 9.8)
    ax.set_ylim(41.2, 51.3)
    ax.set_aspect(1 / np.cos(np.radians(46)))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#c9c8c3")
    ax.grid(False)
    ax.set_title("(a) Study sites", fontsize=8.5, pad=3)
    cm = cmap_height()
    for j, site in enumerate(SITES):
        ax = fig.add_subplot(gs[0, j + 1])
        z = np.load(DATA / f"site_{site}.npz")
        info = json.load(open(DATA / f"site_{site}.json"))
        im = ax.imshow(np.ma.masked_invalid(z["chm20"]), cmap=cm, vmin=0, vmax=30, interpolation="nearest",
                       extent=(0, 20, 0, 20), origin="upper")
        sp = z["split20"][::-1]  # contour works in y-up coordinates
        X = np.linspace(0, 20, sp.shape[1])
        Y = np.linspace(0, 20, sp.shape[0])
        codes = info["split_codes"]
        ax.contour(X, Y, (sp == codes["test"]).astype(float), levels=[0.5], colors=INK, linewidths=0.7)
        ax.contour(X, Y, (sp == codes["val"]).astype(float), levels=[0.5], colors=INK, linewidths=0.6,
                   linestyles=[(0, (2, 1.2))])
        r0, c0 = info["block_rc_10m"]  # the example block of fig_maps
        ax.add_patch(Rectangle((c0 / 100, 20 - (r0 + 200) / 100), 2, 2, fill=False, ec="white", lw=1.4, zorder=5))
        ax.add_patch(Rectangle((c0 / 100, 20 - (r0 + 200) / 100), 2, 2, fill=False, ec=INK, lw=0.7, zorder=6))
        ax.set_xticks([5, 10, 15])  # no labels at the edges, where those of adjacent panels would meet
        ax.set_yticks([5, 10, 15] if j == 0 else [])
        ax.tick_params(labelsize=7.4)
        ax.set_xlabel("km")
        ax.grid(False)
        ax.set_title(f"({'bcd'[j]}) {NAME[site]}", fontsize=8.5, pad=3)
    cax = fig.add_subplot(gs[0, len(SITES) + 1])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("LiDAR HD canopy height (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7.4)
    save(fig, "sites")


def fig_maps():
    """Example 2 km test block of each site: S2 true colour, LiDAR, S2-only and SCION predictions (seed 0, no
    dropout, k = 12), and the change in absolute error (positive = SCION closer to the LiDAR)."""
    fig = plt.figure(figsize=(TXT_W, 1.375 * len(SITES)))
    gs = fig.add_gridspec(len(SITES), 8, width_ratios=[1, 1, 1, 1, 0.07, 0.22, 1, 0.07], wspace=0.06, hspace=0.18)
    hm, dm = cmap_height(), cmap_diverging()
    for i, site in enumerate(SITES):
        z = np.load(DATA / f"site_{site}.npz")
        info = json.load(open(DATA / f"site_{site}.json"))
        ref, veg = z["blk_lidar"], z["blk_veg"]
        rgb = np.clip(np.nan_to_num(z["blk_rgb"]) / np.nanpercentile(z["blk_rgb"], 99), 0, 1) ** (1 / 1.5)
        e2, e1 = np.abs(z["blk_s2"] - ref), np.abs(z["blk_s1"] - ref)
        diff = np.where(veg, e2 - e1, np.nan)
        d = info["rgb_date"]
        panels = [(rgb, None, f"S2, {d[:4]}-{d[4:6]}-{d[6:]}"),
                  (np.where(np.isfinite(ref), ref, np.nan), "h", "LiDAR HD"),
                  (z["blk_s2"], "h", f"S2 only: {e2[veg].mean():.2f} m"),
                  (z["blk_s1"], "h", f"SCION: {e1[veg].mean():.2f} m")]
        for j, (img, kind, title) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            if kind is None:
                ax.imshow(img, interpolation="nearest")
            else:
                imh = ax.imshow(np.ma.masked_invalid(img), cmap=hm, vmin=0, vmax=MAP_VMAX[site], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=7.6, pad=2)
            if j == 0:
                ax.set_ylabel(NAME[site], fontsize=8.5, fontweight="bold")
        cb = fig.colorbar(imh, cax=fig.add_subplot(gs[i, 4]), extend="max")
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label("m", fontsize=7.2, labelpad=1)
        ax = fig.add_subplot(gs[i, 6])
        imd = ax.imshow(np.ma.masked_invalid(diff), cmap=dm, vmin=-4, vmax=4, interpolation="nearest")
        ax.set_facecolor("#ffffff")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(r"|e$_{\mathrm{S2}}$| − |e$_{\mathrm{SCION}}$| (veg.)", fontsize=7.6, pad=2)
        cb = fig.colorbar(imd, cax=fig.add_subplot(gs[i, 7]), extend="both")
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label("m", fontsize=7.2, labelpad=1)
    save(fig, "maps")


def fig_window():
    """The Landes window of the architecture figure: inputs, LiDAR, and the outputs of the seed-0 date-dropout
    models. The thumbnails are upsampled by 8, so every 8th pixel is an original one."""
    tdir = FIGS / "thumbs"
    info = json.load(open(tdir / "thumbs_info.json"))
    img = lambda n: plt.imread(tdir / n)[::8, ::8]  # noqa: E731
    iso = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:8]}"  # noqa: E731
    mae = info["mae_on_core_m"]
    fig = plt.figure(figsize=(TXT_W, 2.62))
    top = fig.add_gridspec(1, 6, left=0.0, right=1.0, top=0.95, bottom=0.55, wspace=0.06)
    bot = fig.add_gridspec(1, 8, left=0.0, right=0.96, top=0.43, bottom=0.03, wspace=0.10,
                           width_ratios=[1, 1, 1, 1, 0.06, 0.34, 1, 0.06])
    names = [(f"s2_rgb_{d}.png", f"S2, {iso(d)}") for d in info["s2_dates_shown"]]
    for p in info["s1_shown"]:
        t = p["file"].split("_")[1]
        names.append((f"s1_vh_{t}.png", f"S1 VH, {iso(t)}"))
    m = (info["window_px"] - info["core_size_px"]) / 2
    for j, (n, title) in enumerate(names):
        ax = fig.add_subplot(top[0, j])
        a = img(n)
        ax.imshow(a, interpolation="nearest", **({} if a.ndim == 3 else dict(cmap="gray", vmin=0, vmax=1)))
        ax.add_patch(Rectangle((m - 0.5, m - 0.5), info["core_size_px"], info["core_size_px"], fill=False, ec="white",
                               lw=0.9, ls=(0, (3, 2))))
        ax.set_title(title, fontsize=7.6, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    outs = [("h_lidar.png", "LiDAR HD"), ("h_s2only.png", f"S2 only: {mae['h_s2only']:.2f} m"),
            ("h_aux.png", f"S1 only (aux.): {mae['h_aux']:.2f} m"), ("h_fused.png", f"SCION: {mae['h_fused']:.2f} m"),
            ("gate.png", "mean gate")]
    for col, (n, title) in zip((0, 1, 2, 3, 6), outs):
        ax = fig.add_subplot(bot[0, col])
        ax.imshow(img(n), interpolation="nearest")
        ax.set_title(title, fontsize=7.6, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    for col, stops, lo, hi, lab in ((4, "colormap_stops", 0, info["height_max_m"], "m"),
                                    (7, "gate_colormap_stops", *info["gate_range"], "")):
        cm = LinearSegmentedColormap.from_list(stops, [(a, c) for a, c in info[stops]])
        cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(lo, hi), cm), cax=fig.add_subplot(bot[0, col]))
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label(lab, fontsize=7.2, labelpad=1)
    save(fig, "window")


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"fig_{name}.pdf")
    fig.savefig(FIGS / f"fig_{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", FIGS / f"fig_{name}.pdf", flush=True)


ALL = dict(kcurve=fig_kcurve, season=fig_season, classes_blocks=fig_classes_blocks, timeline=fig_timeline,
           sites=fig_sites, maps=fig_maps, window=fig_window)

if __name__ == "__main__":
    setup()
    for n in sys.argv[1:] or ALL:
        ALL[n]()
