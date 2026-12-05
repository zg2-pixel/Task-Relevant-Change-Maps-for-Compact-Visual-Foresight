# find the knife in use in every 2 hz frame (the teammate's seg only got knives lying on the table)
# step 1 (slow): grounding dino "knife." at a low threshold, sam 2 mask per box, saved per clip
# step 2 (fast): drop knives that sit still, keep the one held by a glove, minus the glove
# run: python action/knife_inuse.py <spread_pipeline dir> <out dir> [--clips a,b] [--select-only]
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("out")
ap.add_argument("--clips", default="")
ap.add_argument("--select-only", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.pkg)
import seglib

OUT = Path(args.out)
STATIC_SCORE = 0.12    # low so the blue plastic knife counts too when finding still knives
STATIC_FRAC = 0.5      # covered in at least this share of the frames = a knife on the table
AREA = (800, 15000)    # knife px outside the gloves (frames 1200 x 600, the one in use has ~2-7k px)
MIN_ELONG = 3.0        # long side / short side of the knife pixels
MAX_IN_GLOVE = 0.5     # the glove masks often miss the knife hand, so no touch needed,
                       # just drop things that are mostly glove (like the jar in the other hand)


def detect_all(clips):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(dev).eval()
    sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
    sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval()
    t0 = time.time()
    for n, clip in enumerate(clips):
        path = OUT / "cands" / f"{clip}.npz"
        if path.exists():
            continue
        frames = sorted((seglib.DATA / "frames" / clip).glob("*.jpg"))
        masks, scores, boxes = [], [], []
        for f in frames:
            img = cv2.imread(str(f))
            pil = Image.fromarray(img[..., ::-1])
            with torch.no_grad():
                inp = gp(images=pil, text="knife.", return_tensors="pt").to(dev)
                res = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=0.12,
                                                                text_threshold=0.12, target_sizes=[img.shape[:2]])[0]
                b, s = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
                if len(b):
                    si = sp(images=pil, input_boxes=[b.tolist()], return_tensors="pt").to(dev)
                    m = sp.post_process_masks(sm(**si, multimask_output=False).pred_masks.cpu(), si["original_sizes"])[0][:, 0] > 0
                    m = m.numpy()
                else:
                    m = np.zeros((0,) + img.shape[:2], bool)
            masks.append(np.packbits(m, axis=-1))
            scores.append(s)
            boxes.append(b)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, masks=np.array(masks, dtype=object), scores=np.array(scores, dtype=object),
                            boxes=np.array(boxes, dtype=object), shape=np.array(img.shape[:2]))
        print(f"[{n + 1}/{len(clips)}] {clip} {len(frames)} frames  {time.time() - t0:.0f}s", flush=True)


def elong(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return 0.0
    ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def select(clip):
    z = np.load(OUT / "cands" / f"{clip}.npz", allow_pickle=True)
    h, w = z["shape"]
    unpack = lambda a: np.unpackbits(a, axis=-1)[..., :w].astype(bool) if len(a) else np.zeros((0, h, w), bool)
    cands = [(unpack(m), s) for m, s in zip(z["masks"], z["scores"])]
    hands = seglib.load(clip)["hand"]
    n = len(cands)
    # where knives lie still: under a confident knife mask in at least half of the frames
    freq = np.zeros((h, w), np.float32)
    for m, s in cands:
        if len(m):
            freq += m[s >= STATIC_SCORE].any(0)
    static = freq >= STATIC_FRAC * n
    knife = np.zeros((n, h, w), bool)
    score = np.zeros(n, np.float32)
    seg = seglib.load(clip)
    for k, (ms, ss) in enumerate(cands):
        bread = np.zeros((h, w), bool)
        for b in seg["bread"][k]:
            bread |= b
        zone = cv2.dilate(bread.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        best = None
        for m, s in zip(ms, ss):
            a = m.sum()
            if a == 0 or (m & static).sum() > 0.3 * a or (m & hands[k]).sum() > MAX_IN_GLOVE * a:
                continue
            free = m & ~hands[k]
            fa = free.sum()
            if not (AREA[0] <= fa <= AREA[1]) or elong(free) < MIN_ELONG:
                continue
            # a knife over the bread is more likely the one in use
            key = s + 0.3 * (free & zone).sum() / fa
            if best is None or key > best[2]:
                best = (free, s, key)
        if best is not None:
            knife[k], score[k] = best[0], best[1]
    np.savez_compressed(OUT / f"{clip}.npz", knife=np.packbits(knife, axis=-1), score=score, shape=np.array([h, w]),
                        static=np.packbits(static, axis=-1))
    return int((score > 0).sum()), n


clips = args.clips.split(",") if args.clips else sorted(p.stem for p in (seglib.DATA / "seg").glob("*.npz"))
if not args.select_only:
    detect_all(clips)
tot = [0, 0]
for c in clips:
    found, n = select(c)
    tot[0] += found
    tot[1] += n
    print(f"{c}: knife in use found in {found}/{n} frames", flush=True)
print(f"all: {tot[0]}/{tot[1]} frames")
