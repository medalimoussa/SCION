"""Aggregate the evaluations of one site into summary.json and summary.md.

Gains are gain = MAE(base) - MAE(test), so positive means the test arm is better. They are paired by seed, with
95 % intervals from a block x seed bootstrap (2000 draws): seed indices are resampled with replacement (seed i of
one arm paired with seed i of the other), and the 2 km test blocks are resampled with replacement (the same blocks
for both arms). The MAE of a run at k is the mean over its date subsets. With one seed, the interval resamples the
test blocks only.

Decision rule, fixed before the runs, on comparison (a) (both arms with date dropout):
  1. gain >= 0.1 m at some k <= 3 with a 95 % interval excluding 0,
  2. not worse at k = 12 (upper bound of the interval of the k = 12 gain >= 0),
  3. permuting S1 across test patches costs >= 0.05 m at k = 3 or k = 1 (mean over seeds).
"""

import argparse
import json
from pathlib import Path

import numpy as np

N_BOOT, KS_LOW, UTIL_KS, CLASS_KS = 2000, (3, 2, 1), (12, 3, 1), (12, 1)
REFERENCE_ARM = "threasure_reference"
ARM_ORDER = ["s2_nodrop", "s1branch_nodrop", "s1shuf_nodrop", "s1win_nodrop", "s1winter_nodrop", "s1even_nodrop",
             "s2", "s1branch", "early_drop"]
# (name, base arm, test arm, description). The order fixes the bootstrap random stream: append new ones at the end.
COMPARISONS = [
    ("a_s1branch_vs_s2", "s2", "s1branch", "SCION vs S2 only, both with date dropout"),
    ("b_s1branch_nodrop_vs_s2_nodrop", "s2_nodrop", "s1branch_nodrop", "SCION vs S2 only, both without dropout"),
    ("c_early_drop_vs_s2", "s2", "early_drop", "early fusion vs S2 only, both with dropout"),
    ("x_s1branch_nodrop_vs_s2", "s2", "s1branch_nodrop", "SCION without dropout vs S2 only with dropout"),
    ("x_s2_vs_s2_nodrop", "s2_nodrop", "s2", "effect of date dropout on the S2-only model"),
    ("e_s1branch_nodrop_vs_s1shuf_nodrop", "s1shuf_nodrop", "s1branch_nodrop", "matched vs shuffled S1, same model"),
    ("f_s1shuf_nodrop_vs_s2_nodrop", "s2_nodrop", "s1shuf_nodrop", "shuffled S1 vs S2 only"),
    ("g_s1win_nodrop_vs_s2_nodrop", "s2_nodrop", "s1win_nodrop", "S1 of the S2 date span vs S2 only"),
    ("h_s1branch_nodrop_vs_s1win_nodrop", "s1win_nodrop", "s1branch_nodrop", "all passes vs the S2 date span"),
    ("i_s1winter_nodrop_vs_s2_nodrop", "s2_nodrop", "s1winter_nodrop", "November-April S1 vs S2 only"),
    ("j_s1even_nodrop_vs_s1win_nodrop", "s1win_nodrop", "s1even_nodrop",
     "same pass count and orbit mix: year-round vs the S2 date span"),
    ("k_s1branch_nodrop_vs_s1even_nodrop", "s1even_nodrop", "s1branch_nodrop",
     "all passes vs the same count spread over the year"),
    ("l_s1winter_nodrop_vs_s1win_nodrop", "s1win_nodrop", "s1winter_nodrop",
     "same pass count and orbit mix: November-April vs the S2 date span"),
]


def load(out, site):
    runs, ref = {}, None
    for f in sorted(out.glob("eval_*.json")):
        e = json.load(open(f))
        if e["site"] != site:
            print(f"skip {f.name}: site {e['site']}")
            continue
        if e["arm"] == REFERENCE_ARM:
            ref = e
            continue
        tr_f = out / f"{e['run']}_train.json"
        e["train"] = json.load(open(tr_f)) if tr_f.exists() else {}
        runs[e["run"]] = e
    return runs, ref


def block_arrays(e, k, variant="normal"):
    """(n_subsets, n_blocks) sums of |error| and pixel counts, blocks in sorted id order."""
    rs = sorted((r for r in e["results"] if r["k"] == k and r["variant"] == variant), key=lambda r: r["subset"])
    if not rs:
        return None
    ids = rs[0]["blocks"]["id"]
    return np.array([r["blocks"]["sum_abs"] for r in rs]), np.array([r["blocks"]["n"] for r in rs], float), ids


def mae_from(S, N, w):
    """Mean over the subsets of the block-weighted MAE; w (n_boot, n_blocks): block multiplicities."""
    return ((S @ w.T) / (N @ w.T)).mean(0)


def seeds_of(runs, arm):
    return sorted(e["seed"] for e in runs.values() if e["arm"] == arm)


def gain_ci(runs, arm_a, arm_b, k, rng, ref=None):
    """Gain of arm_b over arm_a (or over the single reference evaluation `ref`) at k dates, or None."""
    seeds = seeds_of(runs, arm_b) if ref else sorted(set(seeds_of(runs, arm_a)) & set(seeds_of(runs, arm_b)))
    if not seeds:
        return None
    B = [block_arrays(runs[f"{arm_b}_seed{s}"], k) for s in seeds]
    A = [block_arrays(ref, k)] * len(seeds) if ref else [block_arrays(runs[f"{arm_a}_seed{s}"], k) for s in seeds]
    if any(x is None for x in A + B):
        return None
    ids = B[0][2]
    if any(x[2] != ids for x in A + B):
        raise ValueError("the runs were evaluated on different test blocks")
    nb = len(ids)
    one = np.ones((1, nb))
    point_a = np.array([mae_from(S, N, one)[0] for S, N, _ in A])
    point_b = np.array([mae_from(S, N, one)[0] for S, N, _ in B])
    w = rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(float)
    sidx = rng.integers(len(seeds), size=(N_BOOT, len(seeds)))
    mb = np.stack([mae_from(S, N, w) for S, N, _ in B], 1)  # (n_boot, n_seeds)
    ma = np.stack([mae_from(S, N, w) for S, N, _ in A], 1)
    g = np.take_along_axis(ma, sidx, 1).mean(1) - np.take_along_axis(mb, sidx, 1).mean(1)
    lo, hi = np.percentile(g, [2.5, 97.5])
    return dict(k=k, seeds=seeds, mae_a=point_a.tolist(), mae_b=point_b.tolist(),
                gain_per_seed=(point_a - point_b).tolist(), gain=float(point_a.mean() - point_b.mean()),
                ci95=[float(lo), float(hi)], n_blocks=nb)


def class_mae(e, k):
    """{class: (MAE averaged over the date subsets, n pixels)} at k dates."""
    acc = {}
    for r in e["results"]:
        if r["k"] == k and r["variant"] == "normal":
            for c in r["by_class"]:
                acc.setdefault(c["cls"], []).append((c["mae"], c["n"]))
    return {c: (float(np.mean([m for m, _ in v])), v[0][1]) for c, v in acc.items()}


def mean_or_none(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def summarise(runs, ref, site):
    rng = np.random.default_rng(0)
    ks = sorted({r["k"] for e in runs.values() for r in e["results"]}, reverse=True)
    table = {}
    for run, e in runs.items():
        s = e["summary"]
        table[run] = dict(arm=e["arm"], seed=e["seed"], best_val_mae=e["train"].get("best_val_mae"),
                          steps=e["train"].get("steps"), tanh_alpha=e.get("tanh_alpha"),
                          aux_head_mae=(e.get("aux_head") or {}).get("mae"),
                          mae={k: s.get(f"normal_k{k}", {}).get("mean_mae") for k in ks},
                          sd_over_subsets={k: s.get(f"normal_k{k}", {}).get("sd_mae") for k in ks},
                          cost_perm={k: s.get(f"cost_perm_k{k}") for k in UTIL_KS},
                          cost_mean={k: s.get(f"cost_mean_k{k}") for k in UTIL_KS},
                          gate={k: mean_or_none([r["gate_mean"] for r in e["results"] if r["k"] == k
                                                 and r["variant"] == "normal"]) for k in ks},
                          by_class={k: class_mae(e, k) for k in CLASS_KS if k in ks})
    by_arm = {}
    for t in table.values():
        by_arm.setdefault(t["arm"], []).append(t)
    arm_list = [a for a in ARM_ORDER if a in by_arm] + sorted(set(by_arm) - set(ARM_ORDER))
    arms = {}
    for a in arm_list:
        ts = sorted(by_arm[a], key=lambda t: t["seed"])
        classes = {k: {} for k in CLASS_KS}
        for k in CLASS_KS:
            for t in ts:
                for c, (m, n) in t["by_class"].get(k, {}).items():
                    classes[k].setdefault(c, dict(n=n, mae=[]))["mae"].append(m)
        arms[a] = dict(
            seeds=[t["seed"] for t in ts], steps=sorted({t["steps"] for t in ts if t["steps"]}),
            mae={k: mean_or_none([t["mae"][k] for t in ts]) for k in ks},
            mae_per_seed={k: [t["mae"][k] for t in ts] for k in ks},
            cost_perm={k: mean_or_none([t["cost_perm"][k] for t in ts]) for k in UTIL_KS},
            cost_mean={k: mean_or_none([t["cost_mean"][k] for t in ts]) for k in UTIL_KS},
            cost_perm_per_seed={k: [t["cost_perm"][k] for t in ts] for k in UTIL_KS},
            gate={k: mean_or_none([t["gate"][k] for t in ts]) for k in ks},
            tanh_alpha=mean_or_none([t["tanh_alpha"] for t in ts]),
            aux_head_mae=mean_or_none([t["aux_head_mae"] for t in ts]),
            by_class={k: {c: dict(n=v["n"], mae=float(np.mean(v["mae"])), mae_per_seed=v["mae"])
                          for c, v in classes[k].items()} for k in CLASS_KS if classes[k]})

    comps = {}
    for name, a, b, desc in COMPARISONS:
        comps[name] = dict(base=a, test=b, description=desc,
                           by_k=[c for k in ks if (c := gain_ci(runs, a, b, k, rng)) is not None])
    reference = None
    if ref is not None:
        reference = dict(mae_k12=next(r["mae"] for r in ref["results"] if r["k"] == 12 and r["variant"] == "normal"),
                         n=ref["results"][0]["n"])
        vs_ref = {a: c for a in arm_list if (c := gain_ci(runs, None, a, 12, rng, ref=ref)) is not None}
        comps["d_vs_reference"] = dict(base=REFERENCE_ARM, test="every arm", description="vs the THREASURE-Net "
                                       "reference run at k = 12", by_arm=vs_ref)

    main_c = {c["k"]: c for c in comps["a_s1branch_vs_s2"]["by_k"]}
    s1 = arms.get("s1branch")
    perm = {k: v for k, v in (s1["cost_perm"].items() if s1 else []) if v is not None}
    n_s2, n_s1 = len(by_arm.get("s2", [])), len(by_arm.get("s1branch", []))
    complete = n_s2 >= 3 and n_s1 >= 3 and all(k in main_c for k in (12, 3, 2, 1))
    qual = [k for k in KS_LOW if k in main_c and main_c[k]["gain"] >= 0.1 and main_c[k]["ci95"][0] > 0]
    crit = [bool(qual), bool(12 in main_c and main_c[12]["ci95"][1] >= 0), any(perm.get(k, -1) >= 0.05 for k in (3, 1))]
    verdict = "INCOMPLETE" if not complete else "GO" if all(crit) else "NO-GO"
    rule = dict(verdict=verdict, complete=complete, n_seeds_s2=n_s2, n_seeds_s1branch=n_s1,
                gain_ge_0p1_ci_excl_0_at_k_le_3=crit[0], qualifying_ks=qual, not_worse_at_k12=crit[1],
                perm_cost_ge_0p05=crit[2], perm_cost_by_k=perm,
                gain_by_k={k: dict(gain=c["gain"], ci95=c["ci95"]) for k, c in main_c.items()})
    b12 = next((c for c in comps["b_s1branch_nodrop_vs_s2_nodrop"]["by_k"] if c["k"] == 12), None)
    clear_sky = dict(gain_k12=b12["gain"], ci95=b12["ci95"], seeds=b12["seeds"]) if b12 else None
    return dict(site=site, reference=reference, runs=table, arms=arms, comparisons=comps, decision_rule=rule,
                clear_sky_k12=clear_sky, n_boot=N_BOOT), ks, arm_list


def markdown(s, ks, arm_list):
    fmt = lambda v, f="{:.3f}": "-" if v is None else f.format(v)  # noqa: E731
    ci = lambda c: f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"  # noqa: E731
    arms, rule = s["arms"], s["decision_rule"]
    L = [f"# Results: {s['site']}", ""]
    if s["reference"]:
        L += [f"THREASURE-Net reference run, 12 dates: test MAE {s['reference']['mae_k12']:.4f} m.", ""]
    L += [f"Decision rule on (a): **{rule['verdict']}** (criteria: {rule['gain_ge_0p1_ci_excl_0_at_k_le_3']}, "
          f"{rule['not_worse_at_k12']}, {rule['perm_cost_ge_0p05']}; qualifying k: {rule['qualifying_ks'] or 'none'})",
          "", "## Test MAE (m), mean over seeds of the mean over date subsets", "",
          "| arm | seeds | " + " | ".join(f"k={k}" for k in ks) + " | S1-only head | tanh(alpha) |",
          "|---|---|" + "---|" * (len(ks) + 2)]
    for a in arm_list:
        r = arms[a]
        L.append(f"| {a} | {len(r['seeds'])} | " + " | ".join(fmt(r["mae"][k]) for k in ks)
                 + f" | {fmt(r['aux_head_mae'])} | {fmt(r['tanh_alpha'], '{:.4f}')} |")
    L += ["", "## Gains (m, positive = test arm better) with 95 % block x seed bootstrap intervals", "",
          "| comparison | k | gain | 95 % interval | per seed | seeds |", "|---|---|---|---|---|---|"]
    for name, cd in s["comparisons"].items():
        items = cd["by_k"] if "by_k" in cd else [dict(c, arm=a) for a, c in cd["by_arm"].items()]
        for c in items:
            lab = f"{name} ({c['arm']})" if "arm" in c else name
            L.append(f"| {lab} | {c['k']} | {c['gain']:+.3f} | {ci(c)}{' †' if len(c['seeds']) == 1 else ''} | "
                     + ", ".join(f"{g:+.3f}" for g in c["gain_per_seed"]) + f" | {','.join(map(str, c['seeds']))} |")
    L += ["", "† one seed: the interval resamples the test blocks only.", ""]
    s1_arms = [a for a in arm_list if any(v is not None for v in arms[a]["cost_perm"].values())]
    if s1_arms:
        L += ["## Use of S1: MAE increase (m) with permuted or mean S1, and mean gate", "",
              "| arm | " + " | ".join(f"perm k={k}" for k in UTIL_KS) + " | "
              + " | ".join(f"mean k={k}" for k in UTIL_KS) + " | " + " | ".join(f"gate k={k}" for k in ks) + " |",
              "|---|" + "---|" * (2 * len(UTIL_KS) + len(ks))]
        for a in s1_arms:
            r = arms[a]
            L.append(f"| {a} | " + " | ".join(fmt(r["cost_perm"][k], "{:+.3f}") for k in UTIL_KS) + " | "
                     + " | ".join(fmt(r["cost_mean"][k], "{:+.3f}") for k in UTIL_KS) + " | "
                     + " | ".join(fmt(r["gate"][k]) for k in ks) + " |")
        L.append("")
    for k in CLASS_KS:
        cls = list(dict.fromkeys(c for a in arm_list for c in arms[a]["by_class"].get(k, {})))
        if not cls:
            continue
        L += [f"## MAE (m) per height class at k = {k}", "", "| arm | " + " | ".join(cls) + " |",
              "|---|" + "---|" * len(cls)]
        for a in arm_list:
            bc = arms[a]["by_class"].get(k, {})
            L.append(f"| {a} | " + " | ".join(fmt(bc[c]["mae"]) if c in bc else "-" for c in cls) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", help="default: results/<site>")
    args = ap.parse_args()
    out = Path(args.out or f"results/{args.site}")
    runs, ref = load(out, args.site)
    if not runs:
        raise SystemExit(f"no evaluations in {out}")
    summary, ks, arm_list = summarise(runs, ref, args.site)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    md = markdown(summary, ks, arm_list)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
