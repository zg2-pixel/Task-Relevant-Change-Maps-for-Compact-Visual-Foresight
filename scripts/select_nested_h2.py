# which stage 2 model to run on our own maps? picked the same fair way as the teacher:
# for every wtc clip, choose with the other 11 clips only, then score that pick on the held-out clip
# run: python scripts/select_nested_h2.py --inputs teacher_mix --groups main=mixmain_s0+mixmain_s1+mixmain_s2,norm=m_norm_s0+m_norm_s1+m_norm_s2
import argparse
import json
import os

import numpy as np

from common import RES
from metrics import average_precision
from stage2 import K, list_clips, load_model, load_split
from teacher_masks import pick_device
from train_stage2 import predict


def mean_ap(pred, d, keep):
    aps = []
    for k in range(K):
        v = (d["yv"][:, k] > 0) & keep[:, None, None]
        aps.append(average_precision(pred[:, k][v], d["y"][:, k][v] >= 0.5))
    return aps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="teacher_mix")
    ap.add_argument("--groups", default="main=mixmain_s0+mixmain_s1+mixmain_s2,norm=m_norm_s0+m_norm_s1+m_norm_s2")
    ap.add_argument("--out", default="h2_select_nested.json")
    args = ap.parse_args()
    dev = pick_device()
    d = load_split(args.inputs, "wtc", list_clips("human", "wtc", drop_wtc=False))
    vid = np.array(d["clip"])
    preds = {}
    for g in args.groups.split(","):
        n, ms = g.split("=")
        preds[n] = np.mean([predict(load_model(m, dev)[0], d, dev) for m in ms.split("+")], 0)

    folds, nested = {}, np.zeros_like(preds[n])
    for c in sorted(set(vid)):
        rest = vid != c
        score = {n: round(float(np.mean(mean_ap(p, d, rest))), 4) for n, p in preds.items()}
        pick = max(score, key=score.get)
        folds[c] = {"scores_on_other_clips": score, "picked": pick}
        nested[vid == c] = preds[pick][vid == c]
    everything = np.ones(len(vid), bool)
    res = {"inputs": args.inputs, "groups": args.groups,
           "folds_won": {n: sum(f["picked"] == n for f in folds.values()) for n in preds},
           "ap_all_clips": {n: [round(x, 4) for x in mean_ap(p, d, everything)] for n, p in preds.items()},
           "ap_nested_pick": [round(x, 4) for x in mean_ap(nested, d, everything)],
           "folds": folds}
    print(json.dumps({k: res[k] for k in ["folds_won", "ap_all_clips", "ap_nested_pick"]}))
    json.dump(res, open(os.path.join(RES, args.out), "w"), indent=1)


if __name__ == "__main__":
    main()
