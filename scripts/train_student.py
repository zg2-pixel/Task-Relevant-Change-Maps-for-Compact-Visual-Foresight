# the student: frozen backbone + linear head (batchnorm + 1x1 conv, like the dinov2 linear probe)
# predicts per patch how coated it is and whether it is object. trained on the teacher's maps
# run: python scripts/train_student.py --backbone dino
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, RES
from metrics import average_precision
from teacher_masks import pick_device


class Head(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.bn = nn.BatchNorm2d(dim)
        self.conv = nn.Conv2d(dim, 2, 1)  # coated, object

    def forward(self, f):
        # f: b, g, g, d
        # contiguous or the mps backward of batchnorm crashes
        return self.conv(self.bn(f.permute(0, 3, 1, 2).contiguous()))


def loss_fn(out, coated, objfrac):
    # object: plain bce everywhere. coated: bce on object patches, weighted by how sure the teacher is
    lo = F.binary_cross_entropy_with_logits(out[:, 1], objfrac)
    w = (objfrac >= 0.5).float() * (2 * coated - 1).abs()
    lc = (F.binary_cross_entropy_with_logits(out[:, 0], coated, reduction="none") * w).sum() / w.sum().clamp(min=1)
    return lc + lo


def evaluate(head, d, dev):
    head.eval()
    outs, losses = [], []
    with torch.no_grad():
        for i in range(0, len(d["feats"]), 64):
            f = torch.from_numpy(d["feats"][i:i + 64]).float().to(dev)
            lg = head(f)
            losses.append(loss_fn(lg, torch.from_numpy(d["coated"][i:i + 64]).to(dev),
                                  torch.from_numpy(d["objfrac"][i:i + 64]).to(dev)).item())
            outs.append(torch.sigmoid(lg).cpu().numpy())
    o = np.concatenate(outs)
    sure = (d["objfrac"] >= 0.5) & (np.abs(d["coated"] - 0.5) >= 0.2)
    lab = d["coated"][sure] >= 0.5
    return {"val_loss": round(float(np.mean(losses)), 4), "ap_coated_vs_teacher": round(average_precision(o[:, 0][sure], lab), 4),
            "ap_object": round(average_precision(o[:, 1].ravel(), d["objfrac"].ravel() >= 0.5), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dino")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = pick_device()
    d = os.path.join(DATA, "student", args.backbone)
    tr = dict(np.load(os.path.join(d, "train.npz")))
    va = dict(np.load(os.path.join(d, "eval.npz")))
    head = Head(tr["feats"].shape[-1]).to(dev)
    # adamw 1e-3, wd 1e-4, warmup then decay, from the dinov2 linear probe config (scaled to our data)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = args.iters // 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (1 - s / args.iters) ** 0.9)
    log, best = [], (1e9, None)
    for it in range(args.iters):
        head.train()
        idx = np.random.choice(len(tr["feats"]), args.bs)
        f = torch.from_numpy(tr["feats"][idx]).float().to(dev)
        if np.random.rand() < 0.5:  # flip, same for features and targets
            f = torch.flip(f, (2,)).contiguous()
            c, o = tr["coated"][idx][:, :, ::-1].copy(), tr["objfrac"][idx][:, :, ::-1].copy()
        else:
            c, o = tr["coated"][idx], tr["objfrac"][idx]
        loss = loss_fn(head(f), torch.from_numpy(c).to(dev), torch.from_numpy(o).to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 500 == 0:
            r = evaluate(head, va, dev)
            r["iter"] = it + 1
            log.append(r)
            print(args.backbone, r, flush=True)
            if r["val_loss"] < best[0]:
                best = (r["val_loss"], it + 1)
                torch.save(head.state_dict(), os.path.join(DATA, "models", "student_%s.pt" % args.backbone))
    json.dump({"args": vars(args), "best_iter": best[1], "log": log, "train_frames": int(len(tr["feats"])),
               "val_frames": int(len(va["feats"]))}, open(os.path.join(RES, "student_%s.json" % args.backbone), "w"), indent=1)


if __name__ == "__main__":
    main()
