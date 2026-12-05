# bigger tiles of just the board from the keyframes s01_browse.py saved, every ~2 s
# run: python action/s01_board.py <s01 dir> <t_from_min> <t_to_min> <every_s>
import sys
from pathlib import Path

import cv2
import numpy as np

d, t0, t1, every = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
clock = np.loadtxt(next(d.glob("*.txt")))
clock = clock[:, 0] + 1e-9 * clock[:, 1]
rel = (clock - clock[0]) / 60
files = sorted(d.glob("k*.jpg"), key=lambda p: int(p.stem[1:]))
tiles, last = [], -1e9
for f in files:
    i = int(f.stem[1:])
    if t0 <= rel[i] <= t1 and (rel[i] - last) * 60 >= every:
        last = rel[i]
        img = cv2.imread(str(f))[330:930, 250:1450]
        img = cv2.resize(img, (480, 240))
        cv2.putText(img, f"{rel[i]:.2f}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(img)
while len(tiles) % 5:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[r:r + 5], 1) for r in range(0, len(tiles), 5)]
for s in range(0, len(rows), 7):
    cv2.imwrite(str(d / f"board_{t0:05.2f}_{s // 7}.jpg"), np.concatenate(rows[s:s + 7], 0), [cv2.IMWRITE_JPEG_QUALITY, 75])
print(len(tiles), "tiles")
