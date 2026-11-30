# teacher part 1: grounding dino finds the object by name, sam 2 cuts it out
# run: python scripts/teacher_masks.py --dset wtc
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

from common import DATA, FRAMES, RES, load_clip

DINO = "IDEA-Research/grounding-dino-tiny"
SAM = "facebook/sam2.1-hiera-small"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def find_object(img, name, models, dev, box_th, text_th):
    gp, gm, sp, sm = models
    pil = Image.fromarray(img[..., ::-1])
    inp = gp(images=pil, text=name + ".", return_tensors="pt").to(dev)
    res = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=box_th,
                                                    text_threshold=text_th, target_sizes=[img.shape[:2]])[0]
    boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
    mask = np.zeros(img.shape[:2], bool)
    if len(boxes) == 0:
        return mask, boxes, scores
    # all boxes go to sam together, wtc marks every copy of the object too
    si = sp(images=pil, input_boxes=[boxes.tolist()], return_tensors="pt").to(dev)
    out = sm(**si, multimask_output=False)
    ms = sp.post_process_masks(out.pred_masks.cpu(), si["original_sizes"])[0]
    mask = (ms[:, 0] > 0).any(0).numpy()
    return mask, boxes, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dset", default="wtc")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--box-th", type=float, default=0.35)
    ap.add_argument("--text-th", type=float, default=0.25)
    ap.add_argument("--split", default="", help="htc only: eval or train")
    ap.add_argument("--reverse", action="store_true", help="go through clips backwards (for a 2nd worker)")
    args = ap.parse_args()

    dev = pick_device()
    models = (AutoProcessor.from_pretrained(DINO), AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(dev).eval(),
              Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM).to(dev).eval())
    clips = sorted(os.path.basename(d) for d in glob.glob(os.path.join(FRAMES, args.dset, "*")))
    if args.split:
        clips = [c for c in clips if json.load(open(os.path.join(FRAMES, args.dset, c, "meta.json")))["split"] == args.split]
    if args.reverse:
        clips = clips[::-1]
    if args.limit:
        clips = clips[:args.limit]

    stats = {}
    t0 = time.time()
    for n, clip in enumerate(clips):
        out = os.path.join(DATA, "teacher", args.dset, clip)
        if os.path.exists(os.path.join(out, "masks.npz")):
            continue
        meta, imgs, gts = load_clip(args.dset, clip)
        name = meta["osc"].split("_")[1]
        masks, boxes, scores = [], [], []
        for img in imgs:
            m, b, s = find_object(img, name, models, dev, args.box_th, args.text_th)
            masks.append(m)
            boxes.append(b)
            scores.append(s)
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(os.path.join(out, "masks.npz"), masks=np.stack(masks),
                            boxes=np.array(boxes, dtype=object), scores=np.array(scores, dtype=object))
        st = {"frames": len(imgs), "no_box": int(sum(len(b) == 0 for b in boxes))}
        if gts is not None:
            ious = []
            for m, g in zip(masks, gts):
                u = (m | (g > 0)).sum()
                if u:
                    ious.append(float((m & (g > 0)).sum() / u))
            st["obj_iou_median"] = round(float(np.median(ious)), 3)
            st["obj_iou_mean"] = round(float(np.mean(ious)), 3)
        stats[clip] = st
        print("[%d/%d] %s %s  %.0fs" % (n + 1, len(clips), clip, st, time.time() - t0), flush=True)

    path = os.path.join(RES, "teacher_masks_%s.json" % args.dset)
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(stats)
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
