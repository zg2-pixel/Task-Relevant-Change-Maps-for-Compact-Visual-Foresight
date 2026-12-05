# what the teammate's seg calls knife (blue), gloves (yellow) and bread (white) on a few frames
# run: python action/fig_knife.py <spread_pipeline dir> <out jpg>
import sys

import cv2
import numpy as np

sys.path.insert(0, sys.argv[1])
import seglib

outs = []
for clip, k in (("S02_jelly_r2", 12), ("S02_almond_butter_r1", 25), ("S04_jelly_r1", 15)):
    s = seglib.load(clip)
    o = seglib.frame(clip, k).copy()
    kn = s["knife"][k]
    o[kn] = (0.4 * o[kn] + 0.6 * np.array([255, 80, 0])).astype(np.uint8)
    for m, col in [(s["hand"][k], (0, 230, 230))] + [(b, (255, 255, 255)) for b in s["bread"][k]]:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, col, 3)
    cv2.putText(o, f"{clip} frame {k}: knife px {int(kn.sum())}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    outs.append(cv2.resize(o, (900, 450)))
cv2.imwrite(sys.argv[2], np.concatenate(outs, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
