# the teacher's own future change maps (it sees the future frames) vs the wtc human answers.
# this is about as good as training labels from that teacher can get
# run: python scripts/check_teacher_oracle.py --name teacher_self
import argparse
import glob
import json
import os

import numpy as np

from common import DATA, RES
from metrics import average_precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="teacher_self")
    ap.add_argument("--inputs", default="teacher", help="labels made with the same teacher box but human answers")
    args = ap.parse_args()
    res = {}
    for k in range(3):
        S, Y = [], []
        for f in sorted(glob.glob(os.path.join(DATA, "labels", args.inputs, "wtc", "*.npz"))):
            a = np.load(f)
            g = f.replace(os.sep + args.inputs + os.sep, os.sep + args.name + os.sep)
            if not os.path.exists(g):
                continue
            b = np.load(g)
            common = sorted(set(a["idx"]) & set(b["idx"]))
            ia = [list(a["idx"]).index(i) for i in common]
            ib = [list(b["idx"]).index(i) for i in common]
            v = a["yv"][ia, k] & b["yv"][ib, k]
            S.append(b["y"][ib, k][v])
            Y.append(a["y"][ia, k][v] >= 0.5)
        s, y = np.concatenate(S), np.concatenate(Y)
        res["k%d" % (k + 1)] = {"cells": int(len(y)), "prevalence": round(float(y.mean()), 4),
                               "teacher_future_ap": round(average_precision(s, y), 4)}
    print(args.name, res)
    path = os.path.join(RES, "teacher_oracle_wtc.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    if "k1" in old:
        old = {"teacher_self": old}
    old[args.name] = res
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
