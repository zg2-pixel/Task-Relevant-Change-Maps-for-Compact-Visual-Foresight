# train stage 2 on htc teacher maps, keep the epoch with the best ap on htc eval (no wtc here)
# run: python scripts/train_stage2.py --labels teacher_mix --tool --seed 0 --name mixmain_s0
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, RES
from metrics import average_precision
from stage2 import augment, build, list_clips, load_split, loss_fn
from teacher_masks import pick_device

KEYS = ["m", "mv", "s", "sv", "y", "yv", "obj", "tl", "ta"]


def to_dev(d, idx, dev):
    return {k: torch.as_tensor(d[k][idx]).to(dev) for k in KEYS}


def run(net, b):
    return net(b["m"], b["mv"], b["s"], b["sv"], b["obj"], b["tl"], b["ta"])[0]


def shuffle(b):
    # same random order of the history steps for all history maps
    perm = torch.randperm(b["m"].shape[1])
    for k in ["m", "mv", "tl"]:
        b[k] = b[k][:, perm]
    return b


def predict(net, d, dev, bs=256, shuffle_time=False):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(d["s"]), bs):
            b = to_dev(d, np.arange(i, min(i + bs, len(d["s"]))), dev)
            if shuffle_time:
                b = shuffle(b)
            out.append(torch.sigmoid(run(net, b)).cpu().numpy())
    return np.concatenate(out)


def ap_per_k(pred, d):
    out = []
    for k in range(pred.shape[1]):
        v = d["yv"][:, k] > 0
        out.append(average_precision(pred[:, k][v], d["y"][:, k][v] >= 0.5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-time", action="store_true", help="ablation: scramble the order of the history maps")
    ap.add_argument("--tool", action="store_true", help="also feed where the tool / hand was")
    ap.add_argument("--action", action="store_true", help="extension: also give where the tool goes next")
    ap.add_argument("--direct", action="store_true", help="no token bottleneck")
    ap.add_argument("--recon", action="store_true", help="ablation: train the bottleneck only to rebuild the current maps")
    ap.add_argument("--norm", action="store_true", help="z-score the state map inside each frame")
    ap.add_argument("--qpos", action="store_true", help="decoder queries with the cell position only")
    ap.add_argument("--ln", action="store_true", help="layer norm inside the conv gru")
    ap.add_argument("--front", action="store_true", help="decoder also gets the 'grow the last change' rule at each cell")
    ap.add_argument("--min-visible", type=int, default=0, help="training only: drop windows with fewer visible cells (heavy occlusion)")
    ap.add_argument("--full-history", action="store_true", help="training only: keep windows whose last 4 s all line up")
    ap.add_argument("--name", default=None)
    ap.add_argument("--labels", default="teacher", help="which label set (data/labels/<this>/htc)")
    args = ap.parse_args()
    name = args.name or "tok%d_s%d" % (args.tokens, args.seed)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = pick_device()
    tr = load_split(args.labels, "htc", list_clips(args.labels, "htc", "train"))
    va = load_split(args.labels, "htc", list_clips(args.labels, "htc", "eval"))
    # cleaner training set, the val set stays as it is so runs stay comparable
    keep = (tr["sv"] > 0).sum((1, 2)) >= args.min_visible
    if args.full_history:
        keep &= np.all([(tr["mv"][:, j] > 0).any((1, 2)) for j in range(tr["mv"].shape[1])], 0)
    if not keep.all():
        tr = {k: np.asarray(v)[keep] for k, v in tr.items()}
    pos = ((tr["y"] >= 0.5) & (tr["yv"] > 0)).any((1, 2, 3))
    prior = float(((tr["y"] >= 0.5) & (tr["yv"] > 0)).sum() / max((tr["yv"] > 0).sum(), 1))
    print("train", len(pos), "windows,", int(pos.sum()), "with changes, cell prior %.4f" % prior, "| val", len(va["s"]))

    cfg = {"tokens": args.tokens, "dim": args.dim, "tool": args.tool, "action": args.action, "direct": args.direct,
           "norm": args.norm, "qpos": args.qpos, "ln": args.ln, "front": args.front,
           "min_visible": args.min_visible, "full_history": args.full_history}
    net = build(cfg)
    # start the output at the base rate (focal loss paper trick)
    if not args.direct:
        torch.nn.init.constant_(net.out[-1].bias, float(np.log(max(prior, 1e-3) / (1 - max(prior, 1e-3)))))
    else:
        torch.nn.init.constant_(net.head[-1].bias, float(np.log(max(prior, 1e-3) / (1 - max(prior, 1e-3)))))
    net = net.to(dev)
    steps_per = len(pos) // args.bs
    pi, ni = np.nonzero(pos)[0], np.nonzero(~pos)[0]

    def batches():
        # a third of every batch has some change in it (nnu-net style oversampling)
        n_pos = args.bs // 3
        idx = np.r_[np.random.choice(pi, n_pos), np.random.choice(ni, args.bs - n_pos)]
        b = augment(to_dev(tr, idx, dev))
        return shuffle(b) if args.shuffle_time else b

    log, best = [], (-1, None)
    t0 = time.time()
    first = 0
    if args.recon:
        # phase 1: encoder + tokens learn to rebuild the newest change map and the state map, nothing else
        half = args.epochs // 2
        enc = list(net.grus.parameters()) + list(net.pool.parameters()) + list(net.rq.parameters()) + list(net.rout.parameters())
        opt = torch.optim.Adam(enc, lr=args.lr)
        for ep in range(half):
            net.train()
            for _ in range(steps_per):
                b = batches()
                z, _ = net.encode(b["m"], b["mv"], b["s"], b["sv"], b["obj"], b["tl"])
                r = net.rebuild(z)
                w = torch.stack([b["mv"][:, 0], b["sv"]], 1)
                tgt = torch.stack([b["m"][:, 0], b["s"]], 1)
                loss = (F.binary_cross_entropy_with_logits(r, tgt, reduction="none") * w).sum() / w.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
            print("rebuild", ep, round(loss.item(), 4), flush=True)
        # phase 2: freeze that, only the future decoder learns
        for prm in enc:
            prm.requires_grad = False
        first = half
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, (args.epochs - first) * steps_per, eta_min=1e-7)
    for ep in range(first, args.epochs):
        net.train()
        losses = []
        for _ in range(steps_per):
            b = batches()
            loss = loss_fn(run(net, b), b["y"], b["yv"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        aps = ap_per_k(predict(net, va, dev, shuffle_time=args.shuffle_time), va)
        score = float(np.mean([a for a in aps if a is not None]))
        log.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val_ap": [round(a, 4) for a in aps]})
        print(ep, log[-1], "%.0fs" % (time.time() - t0), flush=True)
        if score > best[0]:
            best = (score, ep)
            os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
            torch.save(net.state_dict(), os.path.join(DATA, "models", name + ".pt"))
            json.dump(cfg, open(os.path.join(DATA, "models", name + ".json"), "w"))

    json.dump({"args": vars(args), "best_epoch": best[1], "best_val_ap": round(best[0], 4), "prior": prior,
               "train_windows": int(len(pos)), "val_windows": int(len(va["s"])), "log": log},
              open(os.path.join(RES, "stage2_%s.json" % name), "w"), indent=1)


if __name__ == "__main__":
    main()
