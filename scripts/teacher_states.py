# teacher part 2: how coated does each spot of the object look?
# clearclip: dense clip vs our prompts. clipseg: clipseg vs the material qwen3-vl named
# (our teammate's 4 prompts), clipseg_color: plus their color cue for red / yellow stuff
# run: python scripts/teacher_states.py --dset wtc [--mode clipseg --out states_clipseg.npz]
import argparse
import glob
import json
import os
import re
import time

import cv2
import numpy as np
import torch

from clip_states import ClipStates
from common import DATA, FRAMES, RES, crop_box, load_clip, square_box
from teacher_masks import pick_device

S = 448
WIN, STRIDE = 224, 112
CLIPSEG = "CIDAS/clipseg-rd64-refined"


def diff_map(cs, crop_rgb, obj, mode):
    # cos(coated) - cos(uncoated) for every patch
    f = cs.dense_feats_sw(crop_rgb, S, WIN, STRIDE, mode)
    return (f @ cs.text[obj][1] - f @ cs.text[obj][0]).cpu().numpy()


def noun(text):
    return " ".join(re.findall(r"[a-z0-9-]+", str(text).lower())[:9])


def seg_texts(roles, obj):
    # same 4 prompts as the teammate's grounded_spread.semantic()
    mat = noun(roles.get("material", "")) if roles else ""
    if mat in ("", "unknown", "unclear", "none"):
        mat = "applied coating"
    look = noun(roles.get("appearance", "")) if roles else ""
    return [mat, "%s %s on the %s" % (look, mat, obj), "uncoated surface of the %s" % obj,
            "bare %s without the applied material" % obj]


def color_evidence(rgb, words):
    # the teammate's color cue, only for red-ish and yellow materials
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(float)
    h, s, v = hsv.transpose(2, 0, 1)
    if any(w in words for w in ("red", "purple", "berry", "maroon", "burgundy", "pink")):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
        warm = 1 / (1 + np.exp(-(lab[:, :, 1] - 139) / 3.0))
        hue = np.minimum(h, 180 - h)
        return (warm * np.exp(-np.maximum(hue - 9, 0) / 15) * np.clip(s / 49, 0, 1)).astype(np.float32)
    if "yellow" in words:
        return (np.exp(-abs(h - 27) / 12) * np.clip(s / 70, 0, 1)).astype(np.float32)
    return None


class SegStates:
    def __init__(self, dev):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        self.dev = dev
        self.proc = CLIPSegProcessor.from_pretrained(CLIPSEG)
        self.model = CLIPSegForImageSegmentation.from_pretrained(CLIPSEG).eval().to(dev)

    @torch.no_grad()
    def probs(self, crop_rgb, texts, color_words=None):
        from PIL import Image
        im = Image.fromarray(crop_rgb)
        inp = self.proc(text=texts, images=[im] * len(texts), padding=True, return_tensors="pt").to(self.dev)
        lg = self.model(**inp).logits.float().cpu().numpy()
        p = 1 / (1 + np.exp(-(lg[:2].max(0) - lg[2:].max(0))))
        if color_words is not None:
            col = color_evidence(cv2.resize(crop_rgb, p.shape[::-1], interpolation=cv2.INTER_AREA), color_words)
            if col is not None:
                p = 0.30 * p + 0.70 * col
        return p.astype(np.float32)


def frame_probs(st, img, mask, obj, args, texts=None, words=None):
    p = np.zeros(mask.shape, np.uint8)
    if mask.sum() < 200:
        return p
    box = square_box(mask)
    crop = crop_box(img[..., ::-1].copy(), box, S, cv2.INTER_AREA)
    if args.mode.startswith("clipseg"):
        pr = st.probs(crop, texts, words if args.mode == "clipseg_color" else None)
    else:
        pr = 1 / (1 + np.exp(-100 * diff_map(st, crop, obj, args.mode)))
    pr = cv2.resize(pr, (box[2] - box[0], box[3] - box[1]), interpolation=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = box
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, mask.shape[1]), min(y1, mask.shape[0])
    p[ya:yb, xa:xb] = np.round(255 * pr[ya - y0:yb - y0, xa - x0:xb - x0])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dset", default="wtc")
    ap.add_argument("--mode", default="clearclip", help="clearclip, maskclip, clipseg or clipseg_color")
    ap.add_argument("--prompts", default="desc", help="clearclip only. desc won on htc eval, see check_teacher_val.json")
    ap.add_argument("--out", default="states.npz")
    ap.add_argument("--split", default="", help="htc only: eval or train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--generic", action="store_true", help="clipseg without material names (just 'applied coating')")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = pick_device()
    if args.mode.startswith("clipseg"):
        st = SegStates(dev)
        names = {} if args.generic else json.load(open(os.path.join(RES, "materials_%s.json" % args.dset)))
    else:
        st = ClipStates(dev, args.prompts)
    clips = sorted(os.path.basename(d) for d in glob.glob(os.path.join(DATA, "teacher", args.dset, "*")))
    if args.split:
        clips = [c for c in clips if json.load(open(os.path.join(FRAMES, args.dset, c, "meta.json")))["split"] == args.split]
    if args.limit:
        clips = clips[:args.limit]
    t0 = time.time()
    for n, clip in enumerate(clips):
        d = os.path.join(DATA, "teacher", args.dset, clip)
        if os.path.exists(os.path.join(d, args.out)) or not os.path.exists(os.path.join(d, "masks.npz")):
            continue
        meta, imgs, _ = load_clip(args.dset, clip)
        masks = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
        obj = meta["osc"].split("_")[1]
        texts = words = None
        if args.mode.startswith("clipseg"):
            if clip not in names and not args.generic:
                continue
            roles = None if args.generic else names[clip]["roles"]
            texts = seg_texts(roles, obj)
            words = noun((roles or {}).get("appearance", "") + " " + (roles or {}).get("material", ""))
        p = np.stack([frame_probs(st, img, m, obj, args, texts, words) for img, m in zip(imgs, masks)])
        np.savez_compressed(os.path.join(d, args.out), p=p)
        print("[%d/%d] %s  %.0fs" % (n + 1, len(clips), clip, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
