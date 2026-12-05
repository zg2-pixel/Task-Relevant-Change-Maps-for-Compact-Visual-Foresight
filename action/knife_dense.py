# knife in use at 8 hz from the raw clips, so the sweep between 2 hz frames is seen, not guessed.
# same prompt and picking as knife_inuse.py; gloves and bread come from the nearest 2 hz frame
# (asking for "knife. robotic glove." in one go found way fewer knives)
# run: python action/knife_dense.py <spread_pipeline dir> <out dir> [--rate 8] [--clips a,b] [--select-only]
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("out")
ap.add_argument("--rate", type=float, default=8.0)
ap.add_argument("--clips", default="")
ap.add_argument("--select-only", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.pkg)
import seglib
from segment_frames import CROP

OUT = Path(args.out)
STATIC_FRAC = 0.5
AREA = (800, 15000)
MIN_ELONG = 3.0
MAX_IN_GLOVE = 0.5


def times(clip, hz):
    # same sampling as segment_frames.sample(): which video frame goes with each sample time
    t = np.load(seglib.DATA / "clips" / f"{clip}_unix_s.npy")
    meta = json.load(open(seglib.DATA / "manifest.json"))[clip]
    rel = t - meta["start_s"]
    want = np.arange(np.ceil(rel[0] * hz) / hz, rel[-1], 1.0 / hz)
    return want, [int(np.argmin(abs(rel - w))) for w in want]


def read_frames(clip, idx):
    cap = cv2.VideoCapture(str(seglib.DATA / "clips" / f"{clip}.mp4"))
    frames, i, wanted = {}, 0, set(idx)
    while wanted:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            x0, y0, x1, y1 = CROP
            frames[i] = f[y0:y1, x0:x1]
            wanted.discard(i)
        i += 1
    return frames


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
        want, idx = times(clip, args.rate)
        frames = read_frames(clip, idx)
        # check against the 2 hz frames: every 4th sample should be the same picture
        w2, _ = times(clip, 2.0)
        k2 = np.round((want - w2[0]) / 0.5).astype(int)
        masks, scores, labels = [], [], []
        for j, fi in enumerate(idx):
            img = frames[fi]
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
            labels.append(np.zeros(len(s), bool))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, masks=np.array(masks, dtype=object), scores=np.array(scores, dtype=object),
                            is_glove=np.array(labels, dtype=object), t=want, k2=k2, shape=np.array(img.shape[:2]))
        # same picture as the 2 hz jpg?
        on = [j for j in range(len(idx)) if abs(want[j] - w2[0] - 0.5 * k2[j]) < 1e-6 and 0 <= k2[j] < len(w2)]
        j = on[len(on) // 2]
        ref = seglib.frame(clip, int(k2[j])).astype(np.float32)
        diff = float(np.abs(ref - frames[idx[j]].astype(np.float32)).mean())
        print(f"[{n + 1}/{len(clips)}] {clip} {len(idx)} frames, check vs 2 hz jpg: mean abs diff {diff:.1f}  {time.time() - t0:.0f}s", flush=True)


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
    cands = [(unpack(m), s, g) for m, s, g in zip(z["masks"], z["scores"], z["is_glove"])]
    seg = seglib.load(clip)
    n = len(cands)
    k2 = np.clip(z["k2"], 0, len(seg["bread"]) - 1)
    freq = np.zeros((h, w), np.float32)
    for m, s, g in cands:
        if len(m) and (~g).any():
            freq += m[~g].any(0)
    static = freq >= STATIC_FRAC * n
    knife = np.zeros((n, h, w), bool)
    score = np.zeros(n, np.float32)
    for k, (ms, ss, gs) in enumerate(cands):
        glove = seg["hand"][k2[k]]
        bread = np.zeros((h, w), bool)
        for b in seg["bread"][k2[k]]:
            bread |= b
        zone = cv2.dilate(bread.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        best = None
        for m, s, g in zip(ms, ss, gs):
            a = m.sum()
            if g or a == 0 or (m & static).sum() > 0.3 * a or (m & glove).sum() > MAX_IN_GLOVE * a:
                continue
            free = m & ~glove
            fa = free.sum()
            if not (AREA[0] <= fa <= AREA[1]) or elong(free) < MIN_ELONG:
                continue
            key = s + 0.3 * (free & zone).sum() / fa
            if best is None or key > best[2]:
                best = (free, s, key)
        if best is not None:
            knife[k], score[k] = best[0], best[1]
    np.savez_compressed(OUT / f"{clip}.npz", knife=np.packbits(knife, axis=-1), score=score, t=z["t"], k2=z["k2"],
                        shape=np.array([h, w]), static=np.packbits(static, axis=-1))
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
