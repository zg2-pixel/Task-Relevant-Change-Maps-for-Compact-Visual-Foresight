# h2: predicted +1/+2/+3 s maps vs simple guesses, against the wtc human answers.
# inputs come from our own perception (what we'd really have) or from the human masks (oracle)
# run: python scripts/eval_h2.py --inputs student_dino --model main_s0+main_s1+main_s2 --extra notool=notool_s0
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import RES
from metrics import average_precision, boot_ap_diff, coverage_mae, lovo, per_video_ap, sign_flip
from stage2 import K, list_clips, load_model, load_split
from teacher_masks import pick_device
from train_stage2 import predict


def grow(x, r):
    # spread a map r cells outwards (max over a (2r+1) square)
    if r == 0:
        return x
    t = torch.from_numpy(x)[:, None]
    return F.max_pool2d(t, 2 * r + 1, 1, r)[:, 0].numpy()


def baselines(d):
    s, sv, m0 = d["s"], d["sv"], d["m"][:, 0]
    left = (1 - s) * sv
    return {"zero": np.zeros_like(d["y"]),
            # the last change map, same for every horizon
            "persistence": np.repeat(m0[:, None], K, 1),
            # keep the last change going, but not past what's still uncoated
            "linear": np.stack([np.clip(k * m0, 0, 1 - s) for k in range(1, K + 1)], 1),
            # anything not coated yet could get coated (only knows the current state)
            "uncoated": np.repeat(left[:, None], K, 1),
            # coating grows from where it just happened into the uncoated cells next to it, k cells in k s
            # (the "front + area" idea from our teammate's fluid runs, without the area part)
            "front": np.stack([grow(m0, k) * left for k in range(1, K + 1)], 1)}


def cells(a, d, k):
    v = d["yv"][:, k] > 0
    return a[:, k][v]


def score(pred, d, vid):
    out = []
    for k in range(K):
        v = d["yv"][:, k] > 0
        p, y = pred[:, k][v], d["y"][:, k][v] >= 0.5
        vv = np.broadcast_to(vid[:, None, None], v.shape)[v]
        pv = per_video_ap(p, y, vv)
        f, th = lovo(p, y, vv)
        # windows with no new coating at all: share of their cells above the video's threshold
        change = ((d["y"][:, k] >= 0.5) & v).any((1, 2))
        quiet = np.broadcast_to(~change[:, None, None], v.shape)[v]
        thr = np.array([th.get(x, np.inf) for x in vv])
        out.append({"ap": round(average_precision(p, y), 4), "prevalence": round(float(y.mean()), 4),
                    "ap_per_video_mean": round(float(np.mean(list(pv.values()))), 4), "videos_with_pos": len(pv),
                    "f1_lovo": round(f["f1"], 4), "iou_lovo": round(f["iou"], 4),
                    "fpr_quiet_windows": round(float((p[quiet] >= thr[quiet]).mean()), 4) if quiet.any() else None,
                    "coverage_mae": round(coverage_mae(pred[:, k], d["y"][:, k], d["yv"][:, k] > 0), 4)})
    return out


def compare(a, b, d, vid):
    out = []
    for k in range(K):
        v = d["yv"][:, k] > 0
        y = d["y"][:, k][v] >= 0.5
        vv = np.broadcast_to(vid[:, None, None], v.shape)[v]
        pa, pb = a[:, k][v], b[:, k][v]
        va, vb = per_video_ap(pa, y, vv), per_video_ap(pb, y, vv)
        diff = [va[x] - vb[x] for x in sorted(va)]
        out.append({"k": k + 1, "ap_diff": round(average_precision(pa, y) - average_precision(pb, y), 4),
                    "ap_diff_95ci": [round(x, 4) for x in boot_ap_diff(pa, pb, y, vv, n=2000)],
                    "per_video_ap_diff_mean": round(float(np.mean(diff)), 4), "sign_flip_p": round(sign_flip(diff), 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="student_dino", help="label set with our own perception's maps on wtc")
    ap.add_argument("--model", default="main_s0+main_s1+main_s2")
    ap.add_argument("--extra", default="", help="more model groups: name=m1+m2,name2=m3")
    ap.add_argument("--out", default="h2_final.json")
    args = ap.parse_args()

    dev = pick_device()
    clips = list_clips("human", "wtc", drop_wtc=False)
    groups = {"model": args.model.split("+")}
    for g in filter(None, args.extra.split(",")):
        n, ms = g.split("=")
        groups[n] = ms.split("+")
    res = {}
    for inp in [args.inputs, "human"]:
        d = load_split(inp, "wtc", clips)
        vid = np.array(d["clip"])
        preds = baselines(d)
        for g, names in groups.items():
            ps = []
            for n in names:
                net, _ = load_model(n, dev)
                ps.append(predict(net, d, dev, shuffle_time=g.startswith("shuffle")))
            preds[g] = np.mean(ps, 0)
        if any(cfg_has_action(n) for n in sum(groups.values(), [])):
            # the "tool sweeps over it and it's not coated yet" guess, only fair next to the action models
            preds["sweep_x_uncoated"] = d["ta"] * ((1 - d["s"]) * d["sv"])[:, None]
        r = {m: score(p, d, vid) for m, p in preds.items()}
        simple = ["persistence", "linear", "uncoated", "front"]
        best = [max(simple, key=lambda m: r[m][k]["ap"]) for k in range(K)]
        stats = {"best_simple_per_k": best,
                 "model_vs_best_simple": [compare(preds["model"], preds[best[k]], d, vid)[k] for k in range(K)],
                 # also against each simple guess on its own, the proposal only lists the first three
                 "model_vs_each": {m: compare(preds["model"], preds[m], d, vid) for m in simple}}
        res["inputs_" + ("ours" if inp != "human" else "human")] = {"labels": inp, "windows": int(len(vid)), "methods": r, "stats": stats}
        for m, rr in r.items():
            print(inp, "%-18s" % m, "ap", [x["ap"] for x in rr], "vid", [x["ap_per_video_mean"] for x in rr],
                  "f1", [x["f1_lovo"] for x in rr], "fprq", [x["fpr_quiet_windows"] for x in rr], flush=True)
        print(inp, stats, flush=True)
    json.dump(res, open(os.path.join(RES, args.out), "w"), indent=1)


def cfg_has_action(name):
    p = os.path.join("data", "models", name + ".json")
    return os.path.exists(p) and json.load(open(p)).get("action", False)


if __name__ == "__main__":
    main()
