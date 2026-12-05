# one clip's frames: knife in use (blue), gloves (yellow), knives lying still (red outline)
# run: python action/fig_knife_inuse.py <spread_pipeline dir> <knife dir> <clip> <out jpg> [every]
import sys

import cv2
import numpy as np

sys.path.insert(0, sys.argv[1])
import seglib

clip, out = sys.argv[3], sys.argv[4]
every = int(sys.argv[5]) if len(sys.argv) > 5 else 2
z = np.load(f"{sys.argv[2]}/{clip}.npz")
h, w = z["shape"]
knife = np.unpackbits(z["knife"], axis=-1)[..., :w].astype(bool)
static = np.unpackbits(z["static"], axis=-1)[..., :w].astype(bool)
hands = seglib.load(clip)["hand"]
tiles = []
for k in range(0, len(knife), every):
    o = seglib.frame(clip, k).copy()
    o[knife[k]] = (0.3 * o[knife[k]] + 0.7 * np.array([255, 60, 0])).astype(np.uint8)
    for m, col in ((hands[k], (0, 230, 230)), (static, (0, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, col, 2)
    cv2.putText(o, f"{k} score {z['score'][k]:.2f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    tiles.append(cv2.resize(o, (400, 200)))
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
