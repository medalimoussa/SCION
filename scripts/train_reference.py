"""THREASURE-Net reference run: the S2-only model trained with the schedule of the original method, used in the
paper as a check of our S2-only baseline (Bouconne, 4000 steps).

Same model, loss and patch sampling as train.py; differences: one seed (0), no date dropout, validation every 250
steps, and the S2 standardisation of chm.data.standardise_s2_reference. Evaluate the checkpoint with
  python scripts/evaluate.py --site bouconne --run reference --reference <checkpoint>
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from chm import io, sites
from chm.data import CORE, H_MEAN, H_STD, MARGIN, WIN, W_NONVEG, standardise_s2_reference
from chm.model import ThreasureNet, height_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="bouconne", choices=list(sites.SITES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="default: results/<site>/reference.pt")
    args = ap.parse_args()
    site = sites.get(args.site)
    ckpt = Path(args.out or f"results/{site.name}/reference.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()

    s2, _, doys = io.load_s2(site)
    split = io.make_split(site)
    x_all, _, _ = standardise_s2_reference(s2, split == io.TRAIN)
    del s2
    target = io.load_target(site, 10)
    valid = np.isfinite(target)
    veg = valid & (target > 0)
    w_train = np.where(split == io.TRAIN, np.where(veg, 1.0, W_NONVEG), 0.0) * valid
    tgt_std = np.where(valid, (np.nan_to_num(target) - H_MEAN) / H_STD, 0).astype(np.float32)
    doy = torch.tensor(doys, dtype=torch.float32)

    def cores(split_value, stride, min_valid, min_veg):
        out = []
        for r in range(0, site.H - CORE + 1, stride):
            for c in range(0, site.W - CORE + 1, stride):
                s = split[r:r + CORE, c:c + CORE] == split_value
                v = veg[r:r + CORE, c:c + CORE]
                if s.mean() >= min_valid and (v & s).mean() >= min_veg:
                    out.append((r, c))
        return out

    train_cores = cores(io.TRAIN, 8, 0.25, 0.02)
    val_cores = cores(io.VAL, 32, 0.5, 0.02)

    def batch(core_list, augment):
        xs, ts, ws, vs = [], [], [], []
        for r, c in core_list:
            x = x_all[:, :, r:r + WIN, c:c + WIN]
            sl = (slice(r, r + CORE), slice(c, c + CORE))
            t, w = torch.from_numpy(tgt_std[sl]), torch.from_numpy(w_train[sl].astype(np.float32))
            vg = torch.from_numpy(veg[sl].astype(np.float32))
            if augment:
                k, flip = int(rng.integers(4)), bool(rng.integers(2))
                x, t, w, vg = (torch.rot90(a, k, dims=(-2, -1)) for a in (x, t, w, vg))
                if flip:
                    x, t, w, vg = (torch.flip(a, dims=(-1,)) for a in (x, t, w, vg))
            xs.append(x)
            ts.append(t)
            ws.append(w)
            vs.append(vg)
        st = lambda a: torch.stack(a).to(dev, non_blocking=True)  # noqa: E731
        return st(xs).float(), st(ts)[:, None], st(ws)[:, None], st(vs)[:, None]

    model = ThreasureNet(10).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))

    def val_mae():
        model.eval()
        errs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(val_cores), 4):
                cl = val_cores[i:i + 4]
                x, _, _, _ = batch(cl, augment=False)
                h, _ = model(x, doy[None].expand(len(cl), -1).to(dev), [site.doy_lidar] * len(cl))
                pred = (h[:, 0, MARGIN:-MARGIN, MARGIN:-MARGIN].float() * H_STD + H_MEAN).clamp(min=0).cpu().numpy()
                for (r, c), p in zip(cl, pred):
                    sl = (slice(r, r + CORE), slice(c, c + CORE))
                    m = veg[sl] & (split[sl] == io.VAL)
                    errs.append(np.abs(p[m] - target[sl][m]))
        model.train()
        return float(np.concatenate(errs).mean())

    best = 1e9
    model.train()
    for step in range(1, args.steps + 1):
        idx = rng.integers(len(train_cores), size=args.batch)
        x, t, w, vg = batch([train_cores[i] for i in idx], augment=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, logit = model(x, doy[None].expand(args.batch, -1).to(dev), [site.doy_lidar] * args.batch)
        h, logit = h[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN].float(), logit[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN].float()
        loss = height_loss(h, logit, t, w, vg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            v = val_mae()
            if v < best:
                best = v
                torch.save(model.state_dict(), ckpt)
            print(f"step {step:>5} | loss {loss.item():.3f} | val MAE {v:.2f} m (best {best:.2f}) | "
                  f"{time.time() - t0:.0f} s", flush=True)
    print(f"best val MAE {best:.3f} m, checkpoint {ckpt}")


if __name__ == "__main__":
    main()
