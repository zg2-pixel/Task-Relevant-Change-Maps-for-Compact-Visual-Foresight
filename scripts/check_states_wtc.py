# teacher state maps (saved by teacher_states.py) vs the wtc human masks, per 32x32 cell.
# only for reporting how good each teacher is, picking happens on htc eval
# run: python scripts/check_states_wtc.py --files states.npz,states_clipseg.npz
import argparse
import json
import os

import numpy as np

from common import DATA, RES, grid_frac, load_clip, square_box, wtc_clips
from metrics import average_precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="states.npz")
    args = ap.parse_args()

    res = {}
    for f in args.files.split(","):
        s_all, y_all, o_all = [], [], []
        for osc, clip in wtc_clips():
            meta, imgs, masks = load_clip("wtc", clip)
            d = os.path.join(DATA, "teacher", "wtc", clip)
            if not os.path.exists(os.path.join(d, f)):
                continue
            p = np.load(os.path.join(d, f))["p"].astype(np.float32) / 255
            tm = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
            for i, m in enumerate(masks):
                known = (m == 1) | (m == 2)
                if known.sum() < 500:
                    continue
                box = square_box(m > 0)
                # only spots where the human says object and the teacher had a guess
                use = known & tm[i]
                ku = grid_frac(use, box)
                ok = ku >= 0.25 * grid_frac(m > 0, box).clip(min=1e-6)
                ok &= ku > 0
                s_all.append((grid_frac(p[i] * use, box) / np.maximum(ku, 1e-6))[ok])
                y_all.append((grid_frac((m == 2) & use, box) / np.maximum(ku, 1e-6))[ok] >= 0.5)
                o_all += [osc.split("_")[1]] * int(ok.sum())
        s, y, o = np.concatenate(s_all), np.concatenate(y_all), np.array(o_all)
        r = {"cells": int(len(y)), "coated_rate": round(float(y.mean()), 3), "ap_coated": round(average_precision(s, y), 3)}
        for ob in ["apple", "bread", "cake"]:
            k = o == ob
            r[ob] = {"cells": int(k.sum()), "coated_rate": round(float(y[k].mean()), 3),
                     "ap_coated": round(average_precision(s[k], y[k]), 3)}
        res[f] = r
        print(f, r)
    path = os.path.join(RES, "check_states_wtc.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
