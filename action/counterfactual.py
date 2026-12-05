# counterfactual checks (teammate's notes sec 3.6) on each held-out person, knife-seen windows only
# shift: move the action 8 cells, does the forecast follow (1 = all the way, 0 = ignores it)
# swap: use the action of a window from another clip, how much ap drops
# identify: true action vs 31 fakes (15 shifted, 16 from other clips), rank of the true one by bce
# run: python action/counterfactual.py <pkg> <ours> <actions> <lopo dir> <out json> [variant] [--knife-in]
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

pkg, ours, acts, lopo, out = sys.argv[1:6]
variant = sys.argv[6] if len(sys.argv) > 6 else "hist_act"
# anything after the variant goes to train_action as is (e.g. --knife-in)
sys.argv = ["x", pkg, ours, acts, "/tmp/unused", "--variant", variant] + sys.argv[7:]
g = runpy.run_path(str(Path(__file__).with_name("train_action.py")), run_name="not_main")
SUBJ, tf, dev = g["SUBJ"], g["tf"], g["dev"]
rng = np.random.default_rng(0)


def shift(A, dy, dx):
    # move every action map, empty cells come in from the edge (the flag map stays as it is)
    B = torch.zeros_like(A)
    B[:, 5] = A[:, 5]
    h, w = A.shape[-2:]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    B[:, :5, yd, xd] = A[:, :5, ys, xs]
    return B


def run(model, d, A=None, G=None):
    b = {k: d[k] for k in g["keys"]()}
    if A is not None:
        b["A"], b["g"] = A, G
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(g["to_dev"](b))).cpu().numpy()
    return p * d["bare"].numpy()[:, None]


res = {"variant": variant, "folds": {}}
ratios, swaps, ranks = [], [], []
for test in SUBJ:
    d, rows = g["load"]([test])
    seen = d["A"][:, 5, 0, 0].numpy() > 0
    if seen.sum() < 2:
        res["folds"][test] = {"windows_with_knife": int(seen.sum())}
        continue
    clips = np.array([r["clip"] for r in rows])
    fold = {"windows_with_knife": int(seen.sum()), "shift_follow": [], "swap_ap": [], "identify_rank": []}
    for seed in range(3):
        f = Path(lopo) / f"{variant}_2hz_test{test}_s{seed}.pt"
        if not f.exists():
            continue
        model = g["build"]().to(dev)
        model.load_state_dict(torch.load(f, map_location=dev))
        p0 = run(model, d)
        # shift
        bare = d["bare"].numpy()
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
        for dy, dx in ((0, 8), (0, -8), (8, 0), (-8, 0)):
            p1 = run(model, d, shift(d["A"], dy, dx), d["g"])
            for i in np.nonzero(seen)[0]:
                w0, w1 = p0[i, 2] * bare[i], p1[i, 2] * bare[i]
                if w0.sum() < 1e-6 or w1.sum() < 1e-6:
                    continue
                c0 = np.array([(w0 * xx).sum(), (w0 * yy).sum()]) / w0.sum()
                c1 = np.array([(w1 * xx).sum(), (w1 * yy).sum()]) / w1.sum()
                fold["shift_follow"].append(float((c1 - c0) @ np.array([dx, dy]) / 64.0))
        # swap with a window from another clip (only among windows with a knife)
        idx = np.nonzero(seen)[0]
        perm = idx.copy()
        for j, i in enumerate(idx):
            other = idx[clips[idx] != clips[i]]
            perm[j] = rng.choice(other) if len(other) else i
        A2, G2 = d["A"].clone(), d["g"].clone()
        A2[idx], G2[idx] = d["A"][perm], d["g"][perm]
        p2 = run(model, d, A2, G2)
        sub = {k: v[idx] for k, v in d.items() if torch.is_tensor(v) and len(v) == len(rows)}
        fold["swap_ap"].append({"true": g["ap3"](p0[idx], sub), "swapped": g["ap3"](p2[idx], sub)})
        # identify the true action among 32
        y, v = d["y"].numpy(), d["valid"].numpy()
        for i in idx:
            cands = [(d["A"][i:i + 1], d["g"][i:i + 1])]
            for _ in range(15):
                dy, dx = rng.integers(-12, 13, 2)
                cands.append((shift(d["A"][i:i + 1], int(dy), int(dx)), d["g"][i:i + 1]))
            for j in rng.choice(idx[clips[idx] != clips[i]] if (clips[idx] != clips[i]).any() else idx, 16):
                cands.append((d["A"][j:j + 1], d["g"][j:j + 1]))
            one = {k: (v_[i:i + 1] if torch.is_tensor(v_) and len(v_) == len(rows) else v_) for k, v_ in d.items()}
            # nothing to score here, every candidate would tie
            if not (v[i] > 0).any():
                continue
            bces = []
            for A_, G_ in cands:
                p = run(model, one, A_, G_)[0]
                m = v[i] > 0
                q = np.clip(p[m], 1e-4, 1 - 1e-4)
                bces.append(float(-(y[i][m] * np.log(q) + (1 - y[i][m]) * np.log(1 - q)).mean()))
            # ties count against the true action
            fold["identify_rank"].append(1 + int((np.array(bces[1:]) <= bces[0]).sum()))
    res["folds"][test] = {"windows_with_knife": fold["windows_with_knife"],
                          "shift_follow_mean": round(float(np.mean(fold["shift_follow"])), 3) if fold["shift_follow"] else None,
                          "swap_ap": fold["swap_ap"],
                          "identify_mean_rank": round(float(np.mean(fold["identify_rank"])), 2) if fold["identify_rank"] else None,
                          "identify_top1": round(float(np.mean(np.array(fold["identify_rank"]) == 1)), 3) if fold["identify_rank"] else None,
                          "identify_top3": round(float(np.mean(np.array(fold["identify_rank"]) <= 3)), 3) if fold["identify_rank"] else None}
    ratios += fold["shift_follow"]
    ranks += fold["identify_rank"]
    print(test, res["folds"][test], flush=True)
res["shift_follow_mean"] = round(float(np.mean(ratios)), 3) if ratios else None
res["identify_mean_rank"] = round(float(np.mean(ranks)), 2) if ranks else None
res["identify_top1"] = round(float(np.mean(np.array(ranks) == 1)), 3) if ranks else None
res["note"] = "chance for identify: mean rank 16.5, top-1 0.031, top-3 0.094; shift_follow is centre move along the shift / shift size"
json.dump(res, open(out, "w"), indent=1)
print("all:", res["shift_follow_mean"], res["identify_mean_rank"], res["identify_top1"])
