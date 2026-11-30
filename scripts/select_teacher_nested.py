# which teacher makes better change labels? picked fairly: for every wtc clip, choose with the
# other 11 clips only (same leave-one-video-out idea as our thresholds)
# run: python scripts/select_teacher_nested.py --names teacher_self,teacher_self_mix,teacher_self_clipseg
import argparse
import glob
import json
import os

import numpy as np

from common import DATA, RES
from metrics import average_precision


def load(name):
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "labels", "teacher", "wtc", "*.npz"))):
        clip = os.path.basename(f)[:-4]
        a = np.load(f)
        b = np.load(f.replace(os.sep + "teacher" + os.sep, os.sep + name + os.sep))
        common = sorted(set(a["idx"]) & set(b["idx"]))
        ia = [list(a["idx"]).index(i) for i in common]
        ib = [list(b["idx"]).index(i) for i in common]
        out[clip] = []
        for k in range(3):
            v = a["yv"][ia, k] & b["yv"][ib, k]
            out[clip].append((b["y"][ib, k][v], a["y"][ia, k][v] >= 0.5))
    return out


def mean_ap(d, clips):
    aps = []
    for k in range(3):
        s = np.concatenate([d[c][k][0] for c in clips])
        y = np.concatenate([d[c][k][1] for c in clips])
        aps.append(average_precision(s, y))
    return float(np.mean(aps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="teacher_self,teacher_self_mix,teacher_self_clipseg")
    args = ap.parse_args()
    names = args.names.split(",")
    data = {n: load(n) for n in names}
    clips = sorted(data[names[0]])
    folds = {}
    for c in clips:
        rest = [o for o in clips if o != c]
        score = {n: round(mean_ap(data[n], rest), 4) for n in names}
        folds[c] = {"scores_on_other_clips": score, "picked": max(score, key=score.get)}
    wins = {n: sum(f["picked"] == n for f in folds.values()) for n in names}
    res = {"folds_won": wins, "folds": folds,
           "pooled_mean_ap_all_clips": {n: round(mean_ap(data[n], clips), 4) for n in names}}
    print(json.dumps({"folds_won": wins, "pooled": res["pooled_mean_ap_all_clips"]}))
    json.dump(res, open(os.path.join(RES, "teacher_select_wtc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
