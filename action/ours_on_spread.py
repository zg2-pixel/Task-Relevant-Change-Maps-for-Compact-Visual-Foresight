# our stage 2 (m_ls4 setup) on the teammate's actionsense slices, same split, targets, loss, steps
# and scoring as train_forecast.py. our 32x32 output is upsampled 2x to score on 64x64 pixels
# run: python action/ours_on_spread.py <spread_pipeline dir> scripts <out dir> --hz 2 --seed 0 [--action]
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("ours")
ap.add_argument("out")
ap.add_argument("--hz", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--action", action="store_true")
ap.add_argument("--tokens", type=int, default=4)
ap.add_argument("--split", default="", help="json, e.g. another test person")
args = ap.parse_args()
sys.path.insert(0, args.pkg)
sys.path.insert(0, args.ours)
import train_forecast as tf
from common import OBJECTS, grid_frac
from maps import change, state
from stage2 import Net, augment

if args.split:
    tf.SPLIT = json.loads(args.split)
BOX = (0, 0, 256, 256)   # a slice is already a square crop around the bread, so box = whole slice
KEYS = ["m", "mv", "s", "sv", "tl", "ta", "obj"]


def our_maps(d):
    # same maps as maps.anchor_maps, frames are already lined up so no flow is needed
    z = np.load(d / "seg.npz")
    st, knife, glove = z["state"], z["knife"], z["glove"]
    src = {"p": [(s == 2).astype(np.float32) for s in st], "obj": [s > 0 for s in st],
           "known": [(s == 1) | (s == 2) for s in st]}
    i = tf.N_IN - 1
    s, sv, occ = state(src, i, BOX)
    m, mv, tl = np.zeros((3, 4, 32, 32), np.float32)
    for j in range(4):
        tl[j] = grid_frac(knife[i - j] | glove[i - j], BOX)
        m[j], mv[j] = change((src["p"][i - j - 1], src["known"][i - j - 1]), (src["p"][i - j], src["known"][i - j]),
                             src["known"][i], BOX, sv, occ)
    # where the knife goes next, max over the future frames (like the teammate's --action)
    ta = np.zeros((3, 32, 32), np.float32)
    sweep = np.zeros((32, 32), np.float32)
    for k in range(1, 4):
        sweep = np.maximum(sweep, grid_frac(knife[i + k], BOX))
        ta[k - 1] = sweep
    return {"m": m, "mv": mv, "s": s.astype(np.float32), "sv": sv.astype(np.float32), "tl": tl, "ta": ta}


def load(hz, subs):
    d, rows = tf.load_split(hz, subs)
    root = tf.DATA / f"slices_{int(hz)}hz"
    ours = [our_maps(root / r["slice"]) for r in rows]
    for k in ours[0]:
        d[k] = torch.from_numpy(np.stack([o[k] for o in ours]))
    d["obj"] = torch.full((len(rows),), OBJECTS.index("bread"), dtype=torch.long)
    return d, rows


def fwd(net, b):
    o = net(b["m"], b["mv"], b["s"], b["sv"], b["obj"], b["tl"], b["ta"])[0]
    return F.interpolate(o, scale_factor=2, mode="nearest")


def predict(net, d, dev):
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(fwd(net, {k: d[k].to(dev) for k in KEYS})).cpu().numpy()
    return p * d["bare"].numpy()[:, None]


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    sets, rows = {}, {}
    for name, subs in tf.SPLIT.items():
        sets[name], rows[name] = load(args.hz, subs)
        print(name, subs, len(rows[name]), "slices", flush=True)
    tr = sets["train"]
    net = Net(tokens=args.tokens, dim=64, tool=True, norm=True, ln=True, action=args.action).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    t0 = time.time()
    n = len(tr["s"])
    use = KEYS + ["y", "valid"]
    for step in range(args.steps):
        net.train()
        idx = np.random.randint(0, n, 16)
        b = augment({k: tr[k][idx] for k in use})
        b = {k: v.to(dev) for k, v in b.items()}
        loss = tf.loss_fn(fwd(net, b), b["y"], b["valid"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)

    th = tf.best_th(predict(net, sets["val"], dev), sets["val"])
    res = {"args": vars(args), "split": tf.SPLIT, "slices": {k: len(v) for k, v in rows.items()},
           "params": sum(p.numel() for p in net.parameters()), "threshold_from_val": th, "test": {}}
    res["test"]["model"] = tf.scores(predict(net, sets["test"], dev), sets["test"], th)
    out = Path(args.out) / "results"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{int(args.hz)}hz_{'action' if args.action else 'history'}_s{args.seed}"
    json.dump(res, open(out / f"ours_{tag}.json", "w"), indent=1)
    torch.save(net.state_dict(), out / f"ours_{tag}.pt")
    print("ours AP", [x["ap"] for x in res["test"]["model"]], "IoU", [x["iou"] for x in res["test"]["model"]])
    print("test prevalence", [x["prevalence"] for x in res["test"]["model"]], f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
