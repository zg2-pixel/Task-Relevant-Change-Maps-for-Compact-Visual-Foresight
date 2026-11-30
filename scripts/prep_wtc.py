# wtc test clips -> 480 wide frames, masks, times and cut scores
# run: python scripts/prep_wtc.py
import json
import os

import cv2
import numpy as np
from PIL import Image

from common import FRAMES, RES, WTC, hist_jump, hsv_hist, resize_w, wtc_clips


def main():
    summary = {}
    for osc, clip in wtc_clips():
        d = os.path.join(WTC, osc)
        cap = cv2.VideoCapture(os.path.join(d, "clips", clip + ".mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        gray, hists = [], []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            im = resize_w(im)
            gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32))
            hists.append(hsv_hist(im))
        jump = np.array([0.0] + [hist_jump(hists[i - 1], hists[i]) for i in range(1, len(hists))])

        names = sorted(f[:-4] for f in os.listdir(os.path.join(d, "JPEGImages_1fps", clip)) if f.endswith(".jpg"))
        out = os.path.join(FRAMES, "wtc", clip)
        os.makedirs(out, exist_ok=True)
        idx = []
        for i, n in enumerate(names):
            img = resize_w(cv2.imread(os.path.join(d, "JPEGImages_1fps", clip, n + ".jpg")))
            m = np.array(Image.open(os.path.join(d, "gt", "masks", clip, n + ".png")))
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(out, "%03d.jpg" % i), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            Image.fromarray(m).save(os.path.join(out, "m%03d.png" % i))
            # jpg frame numbers are a bit off from the mp4, so match by pixels
            f = int(n[5:])
            lo, hi = max(0, f - 12), min(len(gray), f + 13)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            idx.append(lo + int(np.abs(np.stack(gray[lo:hi]) - g).mean(axis=(1, 2)).argmin()))

        # biggest hist jump between two neighboring 1 fps frames
        cut = [float(jump[idx[i] + 1:idx[i + 1] + 1].max()) if idx[i + 1] > idx[i] else 0.0
               for i in range(len(idx) - 1)]
        times = [int(n[5:]) / fps for n in names]
        meta = {"dset": "wtc", "osc": osc, "clip": clip, "fps": fps, "names": names,
                "times": [round(t, 3) for t in times], "cut": [round(c, 4) for c in cut]}
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        summary[clip] = {"osc": osc, "frames": len(names), "cuts": int(sum(c > 0.3 for c in cut)),
                         "gaps": int(sum(b - a > 1.5 for a, b in zip(times[:-1], times[1:])))}
        print(clip, summary[clip], flush=True)

    json.dump(summary, open(os.path.join(RES, "prep_wtc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
