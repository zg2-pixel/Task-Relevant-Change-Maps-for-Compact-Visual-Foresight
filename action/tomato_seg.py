# robotool tomato sauce clips (top view, 30 fps): for every 2 hz frame find the plate (circle), the
# sauce (colour), knife and hand candidates (grounding dino + sam 2) on a square crop of the plate.
# the prompt names the knife colour ("green plastic knife."), plain "knife." grabbed the spatula
# out: <out>/<episode>.npz, crops in <out>/frames/<episode>/
# run: python action/tomato_seg.py <videos dir> <out dir> [--episodes 0,18] [--every 15]
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("videos")
ap.add_argument("out")
ap.add_argument("--episodes", default="")
ap.add_argument("--every", type=int, default=15, help="video frames between samples (15 = 2 hz)")
ap.add_argument("--size", type=int, default=512)
args = ap.parse_args()
OUT = Path(args.out)


def plate_circle(frames):
    # the plate is a big light circle; take the median over the clip (it hardly moves)
    found = []
    for f in frames[::4]:
        g = cv2.medianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 5)
        cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=200, param1=100, param2=60, minRadius=140, maxRadius=240)
        if cs is not None:
            found.append(cs[0][0])
    return np.median(np.array(found), 0) if found else None


def sauce(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((h < 10) | (h > 165)) & (s > 120) & (v > 60))


def main():
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(dev).eval()
    sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
    sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval()

    def find(img, prompt):
        pil = Image.fromarray(img[..., ::-1])
        with torch.no_grad():
            inp = gp(images=pil, text=prompt, return_tensors="pt").to(dev)
            res = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=0.15, text_threshold=0.15,
                                                            target_sizes=[img.shape[:2]])[0]
            b, s = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
            if not len(b):
                return np.zeros((0,) + img.shape[:2], bool), s
            si = sp(images=pil, input_boxes=[b.tolist()], return_tensors="pt").to(dev)
            m = sp.post_process_masks(sm(**si, multimask_output=False).pred_masks.cpu(), si["original_sizes"])[0][:, 0] > 0
        return m.numpy(), s

    man = json.load(open(Path(args.videos).parent / "manifest.json"))
    color = {e["episode_index"]: ("green" if "greenknife" in e["source_episode_dir"] else "orange") for e in man["episodes"]}
    vids = sorted(Path(args.videos).glob("episode_*.mp4"))
    if args.episodes:
        keep = {int(e) for e in args.episodes.split(",")}
        vids = [v for v in vids if int(v.stem.split("_")[1]) in keep]
    t0 = time.time()
    for n, v in enumerate(vids):
        ep = v.stem
        path = OUT / f"{ep}.npz"
        if path.exists():
            continue
        cap = cv2.VideoCapture(str(v))
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                frames.append(f)
            i += 1
        c = plate_circle(frames)
        if c is None:
            print(ep, "no plate found", flush=True)
            continue
        cx, cy, r = c
        half = 1.15 * r
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        side = int(round(2 * half))
        (OUT / "frames" / ep).mkdir(parents=True, exist_ok=True)
        crops, knives, kscores, hands = [], [], [], []
        prompt = f"{color[int(ep.split('_')[1])]} plastic knife."
        for j, f in enumerate(frames):
            pad = max(0, -x0, -y0, x0 + side - f.shape[1], y0 + side - f.shape[0])
            fp = np.pad(f, ((pad, pad), (pad, pad), (0, 0))) if pad else f
            crop = cv2.resize(fp[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side], (args.size, args.size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / "frames" / ep / f"{j:03d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            km, ks = find(crop, prompt)
            hm, _ = find(crop, "hand.")
            # no hand in view -> "hand." grabs the plate; real hands come from the edge and aren't huge
            edge = np.zeros(crop.shape[:2], bool)
            edge[:3], edge[-3:], edge[:, :3], edge[:, -3:] = True, True, True, True
            hm = [m for m in hm if m.mean() < 0.25 and (m & edge).any()]
            knives.append(np.packbits(km, axis=-1))
            kscores.append(ks)
            hands.append(np.packbits(np.any(hm, 0) if hm else np.zeros(crop.shape[:2], bool), axis=-1))
            crops.append(sauce(crop))
        np.savez_compressed(path, knife=np.array(knives, dtype=object), knife_scores=np.array(kscores, dtype=object),
                            hand=np.stack(hands), sauce=np.packbits(np.stack(crops), axis=-1), circle=np.array([cx, cy, r]),
                            crop=np.array([x0, y0, side]), size=args.size, every=args.every, prompt=prompt)
        print(f"[{n + 1}/{len(vids)}] {ep} {len(frames)} frames  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
