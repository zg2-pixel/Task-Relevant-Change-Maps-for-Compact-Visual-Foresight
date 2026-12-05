# no-training rules on the test slices, scored like train_forecast.py (pooled ap over 64x64 pixels)
# center / bread_center: near the slice / bread middle = higher, near_spread: near the spread
# run: python action/rules.py <spread_pipeline dir> <out json>
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, sys.argv[1])
import train_forecast as tf

S04 = {"train": ["S02", "S03", "S05"], "val": ["S00"], "test": ["S04"]}


def rules(d):
    n = len(d["bare"])
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) + 0.5
    center = -np.hypot(yy - 32, xx - 32)
    out = {"center": np.repeat(center[None], n, 0)}
    bc, ns = [], []
    for i in range(n):
        bread = (d["bare"][i].numpy() + d["spread"][i].numpy()) > 0
        cy, cx = np.argwhere(bread).mean(0) + 0.5 if bread.any() else (32, 32)
        bc.append(-np.hypot(yy - cy, xx - cx))
        sp = d["spread"][i].numpy() > 0
        # distance to the nearest spread pixel (no spread yet -> flat and lowest)
        ns.append(-cv2.distanceTransform((~sp).astype(np.uint8), cv2.DIST_L2, 5) if sp.any() else np.full((64, 64), -128.0, np.float32))
    out["bread_center"] = np.stack(bc)
    out["near_spread"] = np.stack(ns)
    return {k: np.repeat(v[:, None], 3, 1) for k, v in out.items()}


def ap(pred, d):
    res = []
    for k in range(3):
        v = d["valid"][:, k].numpy() > 0
        res.append(round(tf.average_precision(pred[:, k][v], d["y"][:, k].numpy()[v] > 0), 4))
    return res


if __name__ == "__main__":
    out = {}
    for name, hz, split in (("main_2hz", 2, tf.SPLIT), ("main_1hz", 1, tf.SPLIT), ("testS04_2hz", 2, S04)):
        d, rows = tf.load_split(hz, split["test"])
        r = {k: ap(v, d) for k, v in rules(d).items()}
        r["grow_r2"] = ap(tf.baselines(d)["grow_r2"], d)
        r["prevalence"] = [round(float((d["y"][:, k].numpy()[d["valid"][:, k].numpy() > 0] > 0).mean()), 4) for k in range(3)]
        out[name] = r
        print(name, r)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
