"""LaTeX tables of the paper, from the result files:  python paper/make_tables.py

Writes paper/tables/tab_{data,main,util,season}.tex (booktabs).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import DATA, RES, SITES, evals, gain_boot, passes  # noqa: E402

TAB = Path(__file__).resolve().parent / "tables"
TEXNAME = {"landes": "Landes", "bouconne": "Bouconne", "gerardmer": r"G\'erardmer"}
FLIGHT = {"landes": "24 Aug--9 Sep 2023", "bouconne": "29 May--1 Jun 2022", "gerardmer": "7 Mar--22 Apr 2022"}
LANDSCAPE = {"landes": "maritime-pine plantations", "bouconne": "oak forest, farmland mosaic",
             "gerardmer": "mountain forest, mainly conifers"}
MON = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ARMS_MAIN = [("Without date dropout", [("s2_nodrop", "S2 only"), ("s1branch_nodrop", "SCION (ours)"),
                                       ("s1shuf_nodrop", "SCION, shuffled S1")]),
             ("With date dropout", [("s2", "S2 only"), ("s1branch", "SCION (ours)"),
                                    ("early_drop", "Early fusion (S1 as extra bands)")])]
NCOL = 1 + 3 * len(SITES)


def F(v, n=2):
    return "--" if v is None else f"{v:.{n}f}"


def G(v, n=2):
    """Signed number with a LaTeX minus."""
    return "--" if v is None else f"{v:+.{n}f}".replace("-", "$-$")


def H(v, n=2):
    """Interval bound: LaTeX minus, no plus sign."""
    return f"{v:.{n}f}".replace("-", "$-$")


def summ(site):
    return json.load(open(RES / site / "summary.json"))


def comp(site, name, k):
    return next((c for c in summ(site)["comparisons"].get(name, {}).get("by_k", []) if c["k"] == k), None)


def tab_data():
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Study sites and data. Cores are the $64\times64$-pixel (640~m) training/evaluation units; "
         r"test pixels are LiDAR vegetation pixels (reference height $>0$) of the 2~km test blocks; vegetation share: their "
         r"fraction of all test-block pixels.}", r"\label{tab:data}",
         r"\setlength{\tabcolsep}{2pt}", r"\footnotesize",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.6cm}"
         + r">{\raggedright\arraybackslash}p{2.27cm}" * len(SITES) + "@{}}", r"\toprule",
         " & " + " & ".join(TEXNAME[s] for s in SITES) + r" \\", r"\midrule"]
    rows = {}
    for site in SITES:
        info = json.load(open(DATA / f"site_{site}.json"))
        tr = json.load(open(RES / site / "s2_nodrop_seed0_train.json"))
        e = json.load(open(RES / site / "eval_s2_nodrop_seed0.json"))
        r12 = next(r for r in e["results"] if r["k"] == 12 and r["variant"] == "normal")
        p = passes(site)
        n_orbits = len({(q["relative_orbit"], q["orbit_state"][:3]) for q in p})
        d = tr["dates"]
        rows[site] = dict(
            loc=f"{info['lat']:.2f}\\textdegree N, {abs(info['lon']):.2f}\\textdegree {'W' if info['lon'] < 0 else 'E'}",
            land=LANDSCAPE[site], flight=FLIGHT[site],
            s2=f"{len(d)} ({int(d[0][6:])} {MON[int(d[0][4:6])]}--{int(d[-1][6:])} {MON[int(d[-1][4:6])]})",
            s1=f"{len(p)} ({n_orbits} orbits)", cores=f"{tr['n_train_cores']:,}/{tr['n_val_cores']}/{e['n_test_cores']}",
            pix=f"{r12['n']:,}", veg=f"{100 * info['veg_fraction_test']:.0f}\\%")
    names = [("loc", "Center"), ("land", "Landscape"), ("flight", "LiDAR HD flight"), ("s2", "S2 clear dates"),
             ("s1", "S1 RTC passes"), ("cores", "Cores (train/val/test)"), ("pix", "Test vegetation pixels"),
             ("veg", "Vegetation share (test)")]
    for k, lab in names:
        L.append(f"{lab} & " + " & ".join(rows[s][k] for s in SITES) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def tab_main():
    ks = (12, 3, 1)
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Test MAE (m) on vegetation pixels with $k$ clear Sentinel-2 dates (mean over seeds; the number of "
         r"seeds is in brackets), and gains (m; positive = second model better) with 95\% block$\times$seed "
         r"bootstrap intervals. Models without date dropout were trained with all 12 dates, so $k<12$ is outside "
         r"their training conditions. Gains compare models trained alike: the clear-sky, matched-versus-shuffled "
         r"and shuffled-versus-S2-only rows without date dropout, the other rows with it. "
         r"\dag: one seed, the interval resamples test blocks only.}",
         r"\label{tab:main}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
         r"\begin{tabular}{@{}l" + "ccc" * len(SITES) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TEXNAME[s]}}}" for s in SITES) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(SITES))),
         "Model & " + " & ".join([r"$k=12$ & $k=3$ & $k=1$"] * len(SITES)) + r" \\", r"\midrule"]
    for gi, (glab, arms) in enumerate(ARMS_MAIN):
        if gi:
            L.append(r"\addlinespace[2pt]")
        L.append(rf"\multicolumn{{{NCOL}}}{{@{{}}l}}{{\emph{{{glab}}}}} \\")
        for arm, lab in arms:
            cells = []
            for site in SITES:
                a = summ(site)["arms"].get(arm)
                cells += [F(a["mae"][str(k)]) if a else "--" for k in ks]
                if a:
                    cells[-3] += f"$^{{[{len(a['seeds'])}]}}$"
            L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", rf"\multicolumn{{{NCOL}}}{{@{{}}l}}{{\emph{{Gains}}}} \\"]
    rng = np.random.default_rng(20261117)
    gains = [("b_s1branch_nodrop_vs_s2_nodrop", "SCION vs S2 only, clear sky"),
             ("a_s1branch_vs_s2", "SCION vs S2 only, insurance"),
             ("e_s1branch_nodrop_vs_s1shuf_nodrop", "Matched vs shuffled S1"),
             ("f_s1shuf_nodrop_vs_s2_nodrop", "Shuffled S1 vs S2 only"),
             ("c_early_drop_vs_s2", "Early fusion vs S2 only")]
    for name, lab in gains:
        cells = []
        for site in SITES:
            for k in ks:
                c = comp(site, name, k)
                cells.append("--" if c is None else G(c["gain"]) + (r"\dag" if len(c["seeds"]) == 1 else ""))
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    cells = []  # SCION vs early fusion, seed 0 (both with dropout), bootstrapped here
    for site in SITES:
        E = evals(site)
        for k in ks:
            cells.append(G(gain_boot(E, "early_drop", "s1branch", k, rng, seeds=[0])["gain"]) + r"\dag")
    L.append("SCION vs early fusion & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", rf"\multicolumn{{{NCOL}}}{{@{{}}l}}{{\emph{{95\% intervals of the two main gains}}}} \\"]
    for name, lab in gains[:2]:
        cells = []
        for site in SITES:
            for k in ks:
                c = comp(site, name, k)
                cells.append("--" if c is None else r"{\scriptsize[" + H(c["ci95"][0]) + ", " + H(c["ci95"][1]) + "]}")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def tab_util():
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{How much the models use S1 ($k=12$, mean over seeds): MAE increase (m) when the S1 input of each "
         r"test patch is replaced by that of another patch (permuted) or by its training mean, mean fusion gate "
         r"$\bar g$, $\tanh\alpha$, and MAE (m) of the S1-only auxiliary head.}", r"\label{tab:util}",
         r"\setlength{\tabcolsep}{3.2pt}", r"\footnotesize", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Site & Model & Permuted & Mean & $\bar g$ & $\tanh\alpha$ & S1-only \\", r"\midrule"]
    for site in SITES:
        s = summ(site)["arms"]
        first = True
        for arm, lab in (("s1branch_nodrop", "SCION, no dropout"), ("s1branch", "SCION, dropout"),
                         ("early_drop", "early fusion"), ("s1shuf_nodrop", "SCION, shuffled S1")):
            a = s.get(arm)
            if not a:
                continue
            L.append(f"{TEXNAME[site] if first else ''} & {lab}$^{{[{len(a['seeds'])}]}}$ & {G(a['cost_perm']['12'])} & "
                     f"{G(a['cost_mean']['12'])} & {F(a['gate'].get('12'))} & {F(a['tanh_alpha'])} & "
                     f"{F(a['aux_head_mae'])} \\\\")
            first = False
        if site != SITES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def tab_season():
    rng = np.random.default_rng(20261118)
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{S1 season and pass-count test (SCION without date dropout, $k=12$). "
         r"Gain over S2 only for seed 0, the seed run for every subset (block bootstrap 95\% interval), its share "
         r"of the full-year seed-0 gain, and the mean gain over all available seeds (number in brackets).}",
         r"\label{tab:season}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
         r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Site & S1 passes used & $n$ & Gain, seed 0 & Share & Mean gain \\", r"\midrule"]
    labs = [("s1win_nodrop", "optical period"), ("s1winter_nodrop", "Nov.--Apr., same count"),
            ("s1even_nodrop", "year-round, same count"), ("s1branch_nodrop", "all passes"),
            ("s1shuf_nodrop", "all, shuffled (control)")]
    for site in SITES:
        E = evals(site)
        full0 = gain_boot(E, "s2_nodrop", "s1branch_nodrop", 12, rng, seeds=[0])["gain"]
        n_all = len(passes(site))
        for i, (arm, lab) in enumerate(labs):
            name = TEXNAME[site] if i == 0 else ""
            if (arm, 0) not in E:
                L.append(f"{name} & {lab} & -- & not run & & \\\\")
                continue
            g0 = gain_boot(E, "s2_nodrop", arm, 12, rng, seeds=[0])
            ga = gain_boot(E, "s2_nodrop", arm, 12, rng)
            npass = E[(arm, 0)].get("n_s1_passes", n_all)
            L.append(f"{name} & {lab} & {npass} & {G(g0['gain'])} [{G(g0['ci'][0])}, {G(g0['ci'][1])}] & "
                     f"{G(g0['gain'] / full0)} & {G(ga['gain'])}$^{{[{len(ga['seeds'])}]}}$ \\\\")
        if site != SITES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    for name, fn in (("data", tab_data), ("main", tab_main), ("util", tab_util), ("season", tab_season)):
        (TAB / f"tab_{name}.tex").write_text(f"% Generated by paper/make_tables.py\n{fn()}\n")
        print("wrote", TAB / f"tab_{name}.tex")
