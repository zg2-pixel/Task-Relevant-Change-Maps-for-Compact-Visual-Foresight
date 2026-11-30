# can clip tell coated from uncoated spots? uses the wtc human masks
# run: python scripts/check_teacher_states.py
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from clip_states import ClipStates
from common import RES, crop_box, grid_frac, load_clip, square_box, wtc_clips
from metrics import average_precision
from teacher_masks import pick_device

S = 448


def main():
    dev = pick_device()
    cs = ClipStates(dev)
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="crops7,crops11,maskclip,clearclip")
    args = ap.parse_args()
    names = args.methods.split(",")
    rows = {m: [] for m in names}
    lab_all, obj_all = [], []
    t0 = time.time()
    for osc, clip in wtc_clips():
        obj = osc.split("_")[1]
        meta, imgs, masks = load_clip("wtc", clip)
        for img, m in zip(imgs, masks):
            if (m == 1).sum() + (m == 2).sum() < 500:
                continue
            box = square_box(m > 0)
            crop = crop_box(img[..., ::-1].copy(), box, S, cv2.INTER_AREA)
            known = (m == 1) | (m == 2)
            kt = grid_frac(known, box)
            ok = kt >= 0.25
            coated = grid_frac(m == 2, box) / np.maximum(kt, 1e-6)
            for name in names:
                if name.startswith("crops"):
                    p = cs.crops(crop, obj, int(name[5:]))
                else:
                    p = cs.dense(crop, obj, S, name)
                # cell score = mean prob over the known object pixels in the cell
                pm = cv2.resize(p, (box[2] - box[0], box[3] - box[1]))
                full = np.zeros(m.shape, np.float32)
                x0, y0, x1, y1 = box
                xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, m.shape[1]), min(y1, m.shape[0])
                full[ya:yb, xa:xb] = pm[ya - y0:yb - y0, xa - x0:xb - x0]
                cell = grid_frac(full * known, box) / np.maximum(kt, 1e-6)
                rows[name].append(cell[ok])
            lab_all.append(coated[ok])
            obj_all += [obj] * int(ok.sum())
        print(clip, "%.0fs" % (time.time() - t0), flush=True)

    lab = np.concatenate(lab_all) >= 0.5
    objs = np.array(obj_all)
    res = {"cells": int(len(lab)), "coated_rate": round(float(lab.mean()), 3), "methods": {}}
    for name, v in rows.items():
        s = np.concatenate(v)
        r = {"ap_coated": round(average_precision(s, lab), 3),
             "ap_uncoated": round(average_precision(-s, ~lab), 3),
             "acc_at_0.5": round(float(((s >= 0.5) == lab).mean()), 3)}
        for o in ["apple", "bread", "cake"]:
            k = objs == o
            r[o] = {"ap_coated": round(average_precision(s[k], lab[k]), 3), "coated_rate": round(float(lab[k].mean()), 3),
                    "acc_at_0.5": round(float(((s[k] >= 0.5) == lab[k]).mean()), 3)}
        res["methods"][name] = r
        print(name, r)
    path = os.path.join(RES, "check_teacher_states.json")
    old = json.load(open(path)) if os.path.exists(path) else {"methods": {}}
    old["cells"], old["coated_rate"] = res["cells"], res["coated_rate"]
    old["methods"].update(res["methods"])
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
