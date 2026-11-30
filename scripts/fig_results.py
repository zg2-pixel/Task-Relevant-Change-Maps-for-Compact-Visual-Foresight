# example pictures: frame, human answer, model guess, last change
# run: python scripts/fig_results.py
import argparse
import os

import cv2
import numpy as np
import torch

from common import FRAMES, RES, crop_box
from stage2 import K, list_clips, load_model, load_split
from teacher_masks import pick_device
from train_stage2 import predict

P = 160


def heat(v, valid, color):
    out = np.full((32, 32, 3), 25, np.uint8)
    base = np.array([90, 90, 90], np.float32)
    out[valid] = (base + np.clip(v[valid], 0, 1)[:, None] * (np.array(color, np.float32) - base)).astype(np.uint8)
    return cv2.resize(out, (P, P), interpolation=cv2.INTER_NEAREST)


def tag(img, text):
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="tok4_s0,tok4_s1,tok4_s2")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--inputs", default="human", help="human (clean history) or a teacher label set")
    ap.add_argument("--plain", action="store_true", help="no words on the panels (the slide puts them on)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    put = (lambda img, s: img) if args.plain else tag

    dev = pick_device()
    d = load_split(args.inputs, "wtc", list_clips("human", "wtc", drop_wtc=False))
    ps = []
    for n in args.models.split(","):
        net, _ = load_model(n, dev)
        ps.append(predict(net, d, dev))
    pred = np.mean(ps, 0)
    boxes = {}
    for c in set(d["clip"]):
        boxes[c] = np.load(os.path.join("data", "labels", args.inputs, "wtc", c + ".npz"))["box"]

    # windows with the most new coating at +2 s, at most one per clip
    pos = ((d["y"][:, 1] >= 0.5) & (d["yv"][:, 1] > 0)).sum((1, 2))
    order, used, pick = np.argsort(-pos), set(), []
    for i in order:
        if d["clip"][i] not in used and pos[i] > 0:
            pick.append(i)
            used.add(d["clip"][i])
        if len(pick) == args.n:
            break

    rows = []
    for i in pick:
        c, t = d["clip"][i], d["idx"][i]
        img = cv2.imread(os.path.join(FRAMES, "wtc", c, "%03d.jpg" % t))
        a = list(d["idx"][j] for j in range(len(d["idx"])) if d["clip"][j] == c).index(t)
        frame = put(crop_box(img, tuple(int(x) for x in boxes[c][a]), P, cv2.INTER_AREA), "t  " + c[:11])
        row = [frame]
        for k in range(K):
            v = d["yv"][i, k] > 0
            row.append(put(heat(d["y"][i, k], v, (0, 210, 0)), "human +%ds" % (k + 1)))
            # model outputs are small and smooth, so show each map from its median (dark) to its 99th
            # percentile (bright). ap only cares about the order of the cells, so this shows what it ranks first
            lo, hi = np.percentile(pred[i, k][v], [50, 99]) if v.any() else (0.0, 1.0)
            row.append(put(heat((pred[i, k] - lo) / max(hi - lo, 1e-6), v, (0, 160, 255)), "model +%ds" % (k + 1)))
        row.append(put(heat(d["m"][i, 0], d["mv"][i, 0] > 0, (255, 140, 0)), "last change"))
        rows.append(np.hstack(row))
    out = args.out or "h2_examples_%s_inputs.jpg" % args.inputs
    cv2.imwrite(os.path.join(RES, "figs", out), np.vstack(rows))
    print("saved results/figs/" + out)


if __name__ == "__main__":
    main()
