# S01's top view has no activity labels (its wearable log stopped), so find the spreading by eye:
# grab a keyframe every few seconds (range requests, like the fetch script) and tile them with times
# run: python action/s01_browse.py <spread_pipeline dir> <out dir> [every_s] [t_from_min] [t_to_min]
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

pkg, out = sys.argv[1], Path(sys.argv[2])
every = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
t_from = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
t_to = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
sys.path.insert(0, pkg)
from fetch_actionsense_spread import clock_of, get, index_entries

AVI = "https://data.csail.mit.edu/ActionNet/external_data/2022-06-13_experiment_S01/PG3_2022-06-13-18-06-52.avi"
out.mkdir(parents=True, exist_ok=True)
clock = clock_of(AVI[:-4] + ".txt", out)
rel = (clock - clock[0]) / 60.0
entries = index_entries(AVI, len(clock))
print("frames", len(clock), "entries", len(entries), "minutes", round(rel[-1], 1), flush=True)
keys = [i for i, e in enumerate(entries[:len(clock)]) if e[2]]
print("keyframes", len(keys), "median gap", int(np.median(np.diff(keys))) if len(keys) > 1 else None, flush=True)
picked, last = [], -1e9
for i in keys:
    if t_from <= rel[i] <= t_to and (rel[i] - last) * 60 >= every:
        picked.append(i)
        last = rel[i]
tiles = []
for i in picked:
    jpg = out / f"k{i:06d}.jpg"
    if not jpg.exists():
        p, n, _ = entries[i]
        with tempfile.TemporaryDirectory() as td:
            m4v = Path(td) / "f.m4v"
            m4v.write_bytes(get(AVI, (p, p + n - 1)))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "m4v", "-i", str(m4v), "-frames:v", "1", str(jpg)], check=True)
    img = cv2.imread(str(jpg))
    small = cv2.resize(img, (320, 240))
    cv2.putText(small, f"{rel[i]:.2f} min  #{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(small)
while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles), 8)]
for s in range(0, len(rows), 6):
    cv2.imwrite(str(out / f"sheet_{t_from:05.1f}_{s // 6:02d}.jpg"), np.concatenate(rows[s:s + 6], 0), [cv2.IMWRITE_JPEG_QUALITY, 70])
print("picked", len(picked), "sheets", (len(rows) + 5) // 6)
