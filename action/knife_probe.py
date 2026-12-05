# every knife-like box grounding dino finds on a few frames, to pick how to find the knife in use
# run: python action/knife_probe.py <spread_pipeline dir> <out jpg>
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(0, sys.argv[1])
import seglib

dev = "mps" if torch.backends.mps.is_available() else "cpu"
gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(dev).eval()
picks = [("S02_jelly_r2", 8), ("S02_jelly_r2", 12), ("S02_almond_butter_r1", 25), ("S04_jelly_r1", 15),
         ("S00_almond_butter_r1", 30), ("S03_jelly_r1", 40), ("S05_almond_butter_r1", 20), ("S04_almond_butter_r3", 12)]
prompts = ["butter knife.", "knife.", "silver knife in a gloved hand."]
cols = [(0, 0, 255), (0, 200, 0), (255, 0, 255)]
tiles = []
for clip, k in picks:
    img = seglib.frame(clip, k)
    seg = seglib.load(clip)
    o = img.copy()
    cs, _ = cv2.findContours(seg["hand"][k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cs, -1, (0, 230, 230), 2)
    pil = Image.fromarray(img[..., ::-1])
    for p, col in zip(prompts, cols):
        with torch.no_grad():
            inp = gp(images=pil, text=p, return_tensors="pt").to(dev)
            res = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=0.12, text_threshold=0.12,
                                                            target_sizes=[img.shape[:2]])[0]
        for b, s in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()):
            x0, y0, x1, y1 = b.astype(int)
            cv2.rectangle(o, (x0, y0), (x1, y1), col, 2)
            cv2.putText(o, f"{s:.2f}", (x0 + 3, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        print(clip, k, p, [round(float(s), 2) for s in res["scores"].cpu().numpy()], flush=True)
    cv2.putText(o, f"{clip} {k}", (10, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    tiles.append(cv2.resize(o, (600, 300)))
grid = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0)
cv2.imwrite(sys.argv[2], grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
