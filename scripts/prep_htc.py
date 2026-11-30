# htc clips -> one 480 wide frame per second + cut scores
# run: python scripts/prep_htc.py
import argparse
import json
import os

import cv2
import numpy as np

from common import FRAMES, HTC, RES, hist_jump, hsv_hist, htc_rows, resize_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wtc_ids = set(l.strip() for l in open(os.path.join(RES, "wtc_eval_ids.txt")) if l.strip())
    summary = {}
    for split in ["eval", "train"]:
        rows = htc_rows(split)
        if args.limit:
            rows = rows[:args.limit]
        for r in rows:
            src = os.path.join(HTC, "clips", r["video_name"] + ".mp4")
            if not os.path.exists(src):
                continue
            cap = cv2.VideoCapture(src)
            fps = cap.get(cv2.CAP_PROP_FPS)
            hists, keep = [], {}
            i = 0
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                im = resize_w(im)
                hists.append(hsv_hist(im))
                s = int(round(i / fps))
                # keep the frame closest to each whole second
                if abs(i / fps - s) < 0.5 / fps + 1e-6 and s not in keep:
                    keep[s] = (i, im)
                i += 1
            jump = np.array([0.0] + [hist_jump(hists[k - 1], hists[k]) for k in range(1, len(hists))])

            out = os.path.join(FRAMES, "htc", r["video_name"])
            os.makedirs(out, exist_ok=True)
            secs = sorted(keep)
            idx = []
            for j, s in enumerate(secs):
                cv2.imwrite(os.path.join(out, "%03d.jpg" % j), keep[s][1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                idx.append(keep[s][0])
            cut = [float(jump[idx[k] + 1:idx[k + 1] + 1].max()) for k in range(len(idx) - 1)]
            meta = {"dset": "htc", "split": split, "osc": r["osc"], "clip": r["video_name"],
                    "video_id": r["video_id"], "in_wtc": r["video_id"] in wtc_ids, "fps": fps,
                    "times": [float(s) for s in secs], "cut": [round(c, 4) for c in cut]}
            json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
            summary[r["video_name"]] = {"split": split, "osc": r["osc"], "in_wtc": meta["in_wtc"],
                                        "frames": len(secs), "cuts": int(sum(c > 0.3 for c in cut))}
            print(split, r["video_name"], summary[r["video_name"]], flush=True)

    json.dump(summary, open(os.path.join(RES, "prep_htc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
