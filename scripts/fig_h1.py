# h1 picture: one real wtc second with new coating, every method's change map, then the
# same thing after making the second frame brighter (imagenet-c brightness, severity 3)
# run: python scripts/fig_h1.py --clip 7JGtGuFq_Io_st315.0_dur40.0 --i 3
import argparse
import os

import cv2
import numpy as np
import torch

import json

from clip_states import ClipStates
from common import DATA, RES, crop_box, load_clip
from eval_h1 import perturb, scores
from maps import chain, clip_flows
from teacher_masks import pick_device
from teacher_states import SegStates, seg_texts

P = 200
SHOW = [("frame_diff", "frame diff"), ("flow_mag", "flow size"), ("feat_diff", "clip feat diff"),
        ("mix_state_diff", "ours: task map")]


def heat(v, valid, scale):
    out = np.full((32, 32, 3), 25, np.uint8)
    x = np.clip(v / max(scale, 1e-6), 0, 1)
    out[valid] = (np.array([90, 90, 90]) + x[valid][:, None] * (np.array([0, 230, 255]) - np.array([90, 90, 90]))).astype(np.uint8)
    return cv2.resize(out, (P, P), interpolation=cv2.INTER_NEAREST)


def tag(img, text):
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="7JGtGuFq_Io_st315.0_dur40.0")
    ap.add_argument("--i", type=int, default=3)
    ap.add_argument("--out", default="h1_example.jpg")
    ap.add_argument("--plain", action="store_true", help="no words on the panels (the slide puts them on)")
    args = ap.parse_args()
    put = (lambda img, s: img) if args.plain else tag
    torch.set_grad_enabled(False)
    dev = pick_device()
    cs = ClipStates(dev, "desc")
    seg = SegStates(dev)

    meta, imgs, masks = load_clip("wtc", args.clip)
    name = meta["osc"].split("_")[1]
    roles = (json.load(open(os.path.join(RES, "materials_wtc.json"))).get(args.clip) or {}).get("roles")
    texts = seg_texts(roles, name)
    lab = np.load(os.path.join(DATA, "labels", "human", "wtc", args.clip + ".npz"))
    a = list(lab["idx"]).index(args.i)
    box = tuple(int(v) for v in lab["box"][a])
    fwd, bwd = clip_flows(imgs, [m > 0 for m in masks], meta)
    p = chain(fwd, bwd, args.i, 1, masks[args.i].shape)
    obj = (masks[args.i] > 0).astype(np.float32)
    v = lab["yv"][a, 0]
    rows, scale = [], {}
    for title, nxt in [("real", imgs[args.i + 1]), ("brighter", perturb(imgs[args.i + 1], "b", 0.3))]:
        sc = scores(cs, seg, texts, name, imgs[args.i], nxt, p, obj, box)
        row = [put(crop_box(imgs[args.i], box, P, cv2.INTER_AREA), "t"),
               put(crop_box(nxt, box, P, cv2.INTER_AREA), "t + 1 s" + (" (brighter)" if title != "real" else "")),
               put(heat(lab["y"][a, 0], v, 1.0), "human: new coating")]
        for k, t in SHOW:
            # same color scale in both rows: the real pair's 99th percentile
            if title == "real":
                scale[k] = float(np.percentile(sc[k][v], 99))
            row.append(put(heat(sc[k], v, scale[k]), t))
        rows.append(np.hstack(row))
    cv2.imwrite(os.path.join(RES, "figs", args.out), np.vstack(rows))
    print("saved results/figs/" + args.out)


if __name__ == "__main__":
    main()
