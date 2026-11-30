"""Train one model ("arm") on one site.

Arms (model mode, S2-date dropout):
  s2, s2_nodrop                 S2 trunk alone, with / without date dropout
  s1branch, s1branch_nodrop     SCION (S2 trunk + S1 branch), with / without date dropout
  early_drop                    early fusion (date-matched S1 stacked with each S2 date), with dropout
  s1shuf_nodrop                 control: SCION trained with the S1 of a random other training core
                                (validation and test use the matched S1)
  s1win_nodrop                  SCION with the S1 passes within the S2 date span only
  s1winter_nodrop               November-April passes, as many per orbit as s1win_nodrop
  s1even_nodrop                 passes of the whole year, as many per orbit as s1win_nodrop

Date dropout keeps k ~ U{1..T} random S2 dates per sample. AdamW (lr 1e-3, weight decay 1e-4), 300 warm-up steps
then cosine decay, bf16 autocast on the GPU, gradient clipping at 1, batch 4, rot90 / flip augmentation.
Validation every --eval-every steps with all S2 dates; the best checkpoint is kept.

Writes <out>/<run>_best.pt, <run>_last.pt and <run>_train.json, with run = <arm>_seed<seed>.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from chm import io, sites
from chm.data import CORE, H_MEAN, H_STD, PatchData, apply_dates
from chm.model import FusionNet, crop, height_loss, patch_mae, wgdl

ARMS = {
    "s2": ("s2", True),
    "s2_nodrop": ("s2", False),
    "s1branch": ("s1branch", True),
    "s1branch_nodrop": ("s1branch", False),
    "early_drop": ("early", True),
    "s1shuf_nodrop": ("s1branch", False),
    "s1win_nodrop": ("s1branch", False),
    "s1winter_nodrop": ("s1branch", False),
    "s1even_nodrop": ("s1branch", False),
}
S1_SHUFFLED = {"s1shuf_nodrop"}
S1_SELECT = {"s1win_nodrop": "s2span", "s1winter_nodrop": "winter_s2span", "s1even_nodrop": "even_s2span"}
AUX_WEIGHT = 0.5
WARMUP = 300


def sample_keep(rng, b, T, dropout):
    """(B, T) bool: the S2 dates kept for each sample."""
    keep = np.zeros((b, T), bool)
    for i in range(b):
        k = int(rng.integers(1, T + 1)) if dropout else T
        keep[i, rng.choice(T, k, replace=False)] = True
    return torch.from_numpy(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(sites.SITES))
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-val-cores", type=int, default=0, help="0 = all (use a few for a quick test)")
    ap.add_argument("--ckpt", default="s1", choices=["none", "s1", "all"], help="activation checkpointing")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="default: results/<site>")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    site = sites.get(args.site)
    mode, dropout = ARMS[args.arm]
    shuffle_s1 = args.arm in S1_SHUFFLED
    s1_select = S1_SELECT.get(args.arm)
    run = f"{args.arm}_seed{args.seed}"
    out = Path(args.out or f"results/{site.name}")
    out.mkdir(parents=True, exist_ok=True)
    cuda = args.device.startswith("cuda")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    data = PatchData(site, mode, args.device, s1_select=s1_select, verbose=True)
    train_cores = data.cores(io.TRAIN, 8, 0.25, 0.02)
    val_cores = data.cores(io.VAL, 32, 0.5, 0.02)
    if args.n_val_cores:
        val_cores = val_cores[:args.n_val_cores]
    print(f"{run} on {site.name}: {data.T} S2 dates, {len(train_cores)} train / {len(val_cores)} val cores", flush=True)
    if s1_select:
        print(f"S1 passes {s1_select}: {len(data.s1_info['files'])} "
              f"({data.s1_info['dates'][0]} .. {data.s1_info['dates'][-1]})", flush=True)

    model = FusionNet(mode, n_tracks=len(data.tracks) if data.tracks else None, ckpt=args.ckpt).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    print(f"{n_params / 1e6:.3f} M parameters", flush=True)
    autocast = lambda: torch.autocast("cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda)  # noqa: E731

    def forward(b, n):
        d = data.doy[None].expand(n, -1).to(args.device)
        return model(b["x"], d, [site.doy_lidar] * n, pad_mask=b.get("pad_mask"), s1=b["s1"])

    def val_mae():
        model.eval()
        errs = []
        with torch.no_grad(), autocast():
            for i in range(0, len(val_cores), 4):
                cl = val_cores[i:i + 4]
                b = data.batch(cl)
                b["pad_mask"] = None
                h, _, _ = forward(b, len(cl))
                pred = (crop(h)[:, 0] * H_STD + H_MEAN).clamp(min=0).cpu().numpy()
                for (r, c), p in zip(cl, pred):
                    sl = (slice(r, r + CORE), slice(c, c + CORE))
                    m = data.veg[sl] & (data.split[sl] == io.VAL)
                    errs.append(np.abs(p[m] - data.target[sl][m]))
        model.train()
        return float(np.concatenate(errs).mean())

    best, history, t_train, n_timed = 1e9, [], 0.0, 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(1, args.steps + 1):
        ts = time.time()
        idx = rng.integers(len(train_cores), size=args.batch)
        # drawn only for the shuffled control, so the random stream of the other arms is unchanged
        s1_from = [train_cores[i] for i in rng.integers(len(train_cores), size=args.batch)] if shuffle_s1 else None
        b = data.batch([train_cores[i] for i in idx], rng=rng, s1_from=s1_from)
        b = apply_dates(b, sample_keep(rng, args.batch, data.T, dropout), mode)
        with autocast():
            h, logit, extra = forward(b, args.batch)
        loss_main = height_loss(crop(h), crop(logit), b["t"], b["w"], b["vg"])
        loss = loss_main
        if "aux" in extra:
            ha = crop(extra["aux"])
            loss_aux = patch_mae(ha, b["t"], b["w"]) + 0.33 * wgdl(ha, b["t"], b["w"])
            loss = loss + AUX_WEIGHT * loss_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if cuda:
            torch.cuda.synchronize()
        if step > 10:  # skip the warm-up steps in the timing
            t_train += time.time() - ts
            n_timed += 1
        if step % args.eval_every == 0 or step == args.steps:
            v = val_mae()
            rec = dict(step=step, loss=loss.item(), loss_main=loss_main.item(), val_mae=v)
            if "aux" in extra:
                rec.update(loss_aux=loss_aux.item(), tanh_alpha=torch.tanh(model.alpha).item(),
                           gate_mean=float(extra["gate"].detach().float().mean()))
            history.append(rec)
            if v < best:
                best = v
                torch.save(model.state_dict(), out / f"{run}_best.pt")
            print(f"step {step:>5} | loss {loss.item():.3f} | val MAE {v:.3f} m (best {best:.3f}) | "
                  f"lr {sched.get_last_lr()[0]:.1e} | {time.time() - t0:.0f} s", flush=True)

    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    log = dict(run=run, site=site.name, arm=args.arm, mode=mode, dropout=dropout, seed=args.seed, steps=args.steps,
               batch=args.batch, lr=args.lr, aux_weight=AUX_WEIGHT if mode == "s1branch" else None,
               params_M=n_params / 1e6, best_val_mae=best, history=history, sec_per_step=t_train / max(n_timed, 1),
               peak_gpu_GB=peak, wall_s=time.time() - t0, s2_mean=data.mean, s2_std=data.std, dates=data.dates,
               n_train_cores=len(train_cores), n_val_cores=len(val_cores), ckpt=args.ckpt, tracks=data.tracks)
    if data.s1_info:
        log.update(s1_mean=data.s1_info["mean"], s1_std=data.s1_info["std"])
    if shuffle_s1:
        log["s1_shuffled"] = True
    if s1_select:
        log.update(s1_select=s1_select, n_s1_passes=len(data.s1_info["files"]), s1_files=data.s1_info["files"],
                   s1_dates=data.s1_info["dates"])
    json.dump(log, open(out / f"{run}_train.json", "w"), indent=1)
    torch.save(model.state_dict(), out / f"{run}_last.pt")
    print(f"{run}: best val MAE {best:.3f} m, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
