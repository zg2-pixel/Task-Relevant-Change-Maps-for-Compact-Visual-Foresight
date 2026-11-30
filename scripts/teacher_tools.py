# teacher part 3: find the tool (knife, spatula, spoon...) and hands, grounding dino + sam 2
# the tool qwen3-vl named for the clip is asked for too. writes tools.npz next to masks.npz
# run: python scripts/teacher_tools.py --dset wtc
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

from common import DATA, FRAMES, RES, load_clip
from teacher_masks import DINO, SAM, pick_device

TOOLS = ["knife", "spatula", "spoon", "brush"]
SKIP = {"", "hand", "hands", "none", "unknown", "unclear"}


def phrases_for(roles):
    words = list(TOOLS)
    t = re.sub(r"[^a-z ]", "", str((roles or {}).get("tool", "")).lower()).strip()
    # bowls, pans and trays hold stuff, they don't put it on the object
    if t not in SKIP and not any(w in t for w in ("bowl", "pan", "tray", "plate")) and t not in words:
        words.append(t)
    return words + ["hand"]


@torch.no_grad()
def find_tools(img, phrases, obj, models, dev, box_th=0.35, text_th=0.25):
    gp, gm, sp, sm = models
    pil = Image.fromarray(img[..., ::-1])
    inp = gp(images=pil, text=". ".join(phrases) + ".", return_tensors="pt").to(dev)
    res = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=box_th,
                                                    text_threshold=text_th, target_sizes=[img.shape[:2]])[0]
    boxes = res["boxes"].cpu().numpy()
    labels = res.get("text_labels", res.get("labels"))
    tool = np.zeros(img.shape[:2], bool)
    hand = np.zeros(img.shape[:2], bool)
    if len(boxes) == 0:
        return tool, hand
    si = sp(images=pil, input_boxes=[boxes.tolist()], return_tensors="pt").to(dev)
    ms = sp.post_process_masks(sm(**si, multimask_output=False).pred_masks.cpu(), si["original_sizes"])[0][:, 0] > 0
    for m, lab in zip(ms.numpy(), labels):
        # a "tool" mask that is really the object again doesn't count (teammate's 0.72 rule)
        if obj.any() and (m & obj).sum() / max((m | obj).sum(), 1) > 0.72:
            continue
        if "hand" in str(lab):
            hand |= m
        else:
            tool |= m
    return tool, hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dset", default="wtc")
    ap.add_argument("--split", default="")
    args = ap.parse_args()

    dev = pick_device()
    models = (AutoProcessor.from_pretrained(DINO), AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(dev).eval(),
              Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM).to(dev).eval())
    names = json.load(open(os.path.join(RES, "materials_%s.json" % args.dset)))
    clips = sorted(os.path.basename(d) for d in glob.glob(os.path.join(DATA, "teacher", args.dset, "*")))
    if args.split:
        clips = [c for c in clips if json.load(open(os.path.join(FRAMES, args.dset, c, "meta.json")))["split"] == args.split]
    t0 = time.time()
    for n, clip in enumerate(clips):
        d = os.path.join(DATA, "teacher", args.dset, clip)
        if os.path.exists(os.path.join(d, "tools.npz")) or not os.path.exists(os.path.join(d, "masks.npz")):
            continue
        meta, imgs, _ = load_clip(args.dset, clip)
        objs = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
        phrases = phrases_for((names.get(clip) or {}).get("roles"))
        out = [find_tools(img, phrases, o, models, dev) for img, o in zip(imgs, objs)]
        np.savez_compressed(os.path.join(d, "tools.npz"), tool=np.stack([o[0] for o in out]),
                            hand=np.stack([o[1] for o in out]), phrases=np.array(phrases))
        print("[%d/%d] %s %s  %.0fs" % (n + 1, len(clips), clip, phrases[4:], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
