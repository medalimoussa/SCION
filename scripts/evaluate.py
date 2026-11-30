"""Evaluate one trained run on the test blocks of its site.

- Test MAE on vegetation pixels with k = 12, 6, 3, 2, 1 clear S2 dates: 10 fixed date subsets per k (one for k = 12),
  drawn from a fixed seed, so all models see the same subsets.
- For models with S1: the MAE when the S1 input of each test patch is replaced by that of another patch (a fixed
  permutation) or by its training mean, at k in --util-ks.
- MAE per height class, per-block error sums (for the block bootstrap in aggregate.py), mean gate, and the MAE of
  the S1-only auxiliary head.

--reference evaluates a train_reference.py checkpoint instead of a train.py run.
Writes <out>/eval_<run>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from chm import io, sites
from chm.data import CORE, H_MEAN, H_STD, PatchData, apply_dates, standardise_s2_reference
from chm.model import FusionNet, crop

SUBSET_SEED, PERM_SEED = 20220530, 777
BLOCK = 200  # 2 km split blocks, in 10 m pixels
REFERENCE_ARM = "threasure_reference"


def date_subsets(T, ks, n):
    out = {}
    for k in ks:
        rng = np.random.default_rng(SUBSET_SEED + k)  # one stream per k: the subsets do not depend on the other ks
        if k >= T:
            out[k] = [list(range(T))]
            continue
        seen = []
        while len(seen) < n:
            s = sorted(rng.choice(T, k, replace=False).tolist())
            if s not in seen:
                seen.append(s)
        out[k] = seen
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    ap.add_argument("--run", required=True, help="e.g. s1branch_nodrop_seed0, or a name for --reference")
    ap.add_argument("--out", help="default: results/<site>")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--reference", help="checkpoint written by train_reference.py")
    ap.add_argument("--ks", default="12,6,3,2,1")
    ap.add_argument("--n-subsets", type=int, default=10)
    ap.add_argument("--util-ks", default="12,3,1")
    ap.add_argument("--util-subsets", type=int, default=10)
    ap.add_argument("--n-cores", type=int, default=0, help="0 = all test cores (use a few for a quick test)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    site = sites.get(args.site)
    out = Path(args.out or f"results/{site.name}")
    cuda = args.device.startswith("cuda")
    if args.reference:
        tr = dict(site=site.name, mode="s2", arm=REFERENCE_ARM, seed=0)
    else:
        tr = json.load(open(out / f"{args.run}_train.json"))
        if tr["site"] != site.name:
            raise SystemExit(f"{args.run} was trained on {tr['site']}, not {site.name}")
    mode = tr["mode"]
    s1_select = tr.get("s1_select")
    t0 = time.time()

    data = PatchData(site, mode, args.device, s1_select=s1_select)
    if s1_select and data.s1_info["files"] != tr["s1_files"]:
        raise SystemExit(f"{args.run}: the S1 selection {s1_select} gives other passes than in training")
    model = FusionNet(mode, n_tracks=len(data.tracks) if data.tracks else None).to(args.device)
    if args.reference:
        model.base.load_state_dict(torch.load(args.reference, map_location=args.device))
        s2, _, _ = io.load_s2(site)
        data.x_all, _, _ = standardise_s2_reference(s2, data.split == io.TRAIN)
        del s2
    else:
        model.load_state_dict(torch.load(out / f"{args.run}_{args.ckpt}.pt", map_location=args.device))
    model.eval()

    cores = data.test_cores()
    if args.n_cores:
        cores = cores[:args.n_cores]
    n = len(cores)
    order = np.random.default_rng(PERM_SEED).permutation(n)
    s1_from = [None] * n
    for i in range(n):
        s1_from[order[i]] = cores[order[(i + 1) % n]]  # a derangement: no patch keeps its own S1
    te = data.veg & (data.split == io.TEST)
    H, W = data.split.shape
    blk = (np.arange(H)[:, None] // BLOCK) * (W // BLOCK) + np.arange(W)[None] // BLOCK
    ks = [int(k) for k in args.ks.split(",")]
    util_ks = [int(k) for k in args.util_ks.split(",")] if mode != "s2" else []
    subsets = date_subsets(data.T, sorted(set(ks + util_ks)), args.n_subsets)
    print(f"{args.run} on {site.name}: {n} test cores", flush=True)

    def predict(dates, variant):
        keep = torch.zeros(data.T, dtype=torch.bool)
        keep[dates] = True
        full = np.full((H, W), np.nan, np.float32)
        aux = np.full((H, W), np.nan, np.float32) if mode == "s1branch" else None
        g_sum, g_n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda):
            for i in range(0, n, args.batch):
                cl = cores[i:i + args.batch]
                b = data.batch(cl, s1_from=s1_from[i:i + args.batch] if variant == "perm" else None,
                               s1_mean=variant == "mean")
                b = apply_dates(b, keep[None].expand(len(cl), -1), mode)
                d = data.doy[None].expand(len(cl), -1).to(args.device)
                h, _, extra = model(b["x"], d, [site.doy_lidar] * len(cl), pad_mask=b["pad_mask"], s1=b["s1"])
                p = (crop(h)[:, 0] * H_STD + H_MEAN).clamp(min=0).cpu().numpy()
                if extra:
                    g = crop(extra["gate"])
                    g_sum += float(g.sum())
                    g_n += g.numel()
                    pa = (crop(extra["aux"])[:, 0] * H_STD + H_MEAN).clamp(min=0).cpu().numpy()
                for j, (r, c) in enumerate(cl):
                    full[r:r + CORE, c:c + CORE] = p[j]
                    if aux is not None:
                        aux[r:r + CORE, c:c + CORE] = pa[j]
        return full, aux, (g_sum / g_n if g_n else None)

    def score(full):
        m = te & np.isfinite(full)
        y, p = data.target[m], full[m]
        res = io.metrics(y, p)
        res["by_class"] = io.metrics_by_class(y, p)
        bid = blk[m]
        ids = np.unique(bid)
        res["blocks"] = dict(id=ids.tolist(), sum_abs=np.bincount(bid, np.abs(p - y))[ids].round(3).tolist(),
                             n=np.bincount(bid)[ids].tolist())
        return res

    results, aux_res = [], None
    jobs = [(k, j, "normal") for k in ks for j in range(len(subsets[k]))]
    jobs += [(k, j, v) for k in util_ks for j in range(min(args.util_subsets, len(subsets[k]))) for v in ("perm", "mean")]
    for k, j, variant in jobs:
        ts = time.time()
        full, aux, gate = predict(subsets[k][j], variant)
        r = dict(k=k, subset=j, dates=[data.dates[i] for i in subsets[k][j]], variant=variant, gate_mean=gate,
                 **score(full))
        if aux is not None and aux_res is None and variant == "normal":
            aux_res = score(aux)  # the S1-only head does not depend on the S2 dates
        results.append(r)
        print(f"k={k:>2} subset {j} {variant:>6}: MAE {r['mae']:.3f} m ({time.time() - ts:.0f} s)", flush=True)

    summary = {}
    for k, _, v in jobs:
        key = f"{v}_k{k}"
        if key not in summary:
            maes = [r["mae"] for r in results if r["k"] == k and r["variant"] == v]
            summary[key] = dict(mean_mae=float(np.mean(maes)), sd_mae=float(np.std(maes)), n_subsets=len(maes))
    for k in util_ks:
        for v in ("perm", "mean"):
            pairs = [(r["mae"], q["mae"]) for r in results for q in results if r["k"] == q["k"] == k
                     and r["subset"] == q["subset"] and r["variant"] == v and q["variant"] == "normal"]
            if pairs:
                summary[f"cost_{v}_k{k}"] = float(np.mean([a - b for a, b in pairs]))
    res = dict(run=args.run, site=site.name, arm=tr["arm"], mode=mode, seed=tr["seed"],
               ckpt=args.reference or args.ckpt, n_test_cores=n,
               tanh_alpha=torch.tanh(model.alpha).item() if mode == "s1branch" else None,
               aux_head=aux_res, summary=summary, subsets={str(k): v for k, v in subsets.items()},
               s1_perm_seed=PERM_SEED, subset_seed=SUBSET_SEED, results=results, wall_s=time.time() - t0)
    if s1_select:
        res.update(s1_select=s1_select, n_s1_passes=len(data.s1_info["files"]))
    json.dump(res, open(out / f"eval_{args.run}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
