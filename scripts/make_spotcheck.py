# sheets for checking stage 1 by hand (ta question 3): 60 random htc moments, 10 per sheet.
# each row: frame t-1 | frame t with the object outline | teacher "how coated" map | teacher "newly coated
# in the last second" cells. half the rows are moments where the teacher saw some change.
# writes results/spotcheck/sheet_1.jpg ... and an empty results/spotcheck/answers.csv to fill in
# run: python scripts/make_spotcheck.py --labels teacher_mix
import argparse
import csv
import os

import cv2
import numpy as np

from common import DATA, FRAMES, RES, crop_box
from stage2 import list_clips

P = 240


def heat(v, color):
    out = np.full((32, 32, 3), 40, np.uint8)
    base = np.array([90, 90, 90], np.float32)
    out[:] = (base + np.clip(v, 0, 1)[..., None] * (np.array(color, np.float32) - base)).astype(np.uint8)
    return cv2.resize(out, (P, P), interpolation=cv2.INTER_NEAREST)


def tag(img, text, y=22):
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="teacher_mix")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    rng = np.random.default_rng(824)
    pool_change, pool_rest = [], []
    for c in list_clips(args.labels, "htc"):
        d = np.load(os.path.join(DATA, "labels", args.labels, "htc", c + ".npz"))
        for a, i in enumerate(d["idx"]):
            if i == 0 or not d["mv"][a, 0].any():
                continue
            (pool_change if (d["m"][a, 0] >= 0.5).any() else pool_rest).append((c, a, int(i)))
    pick = [pool_change[j] for j in rng.choice(len(pool_change), args.n // 2, replace=False)]
    pick += [pool_rest[j] for j in rng.choice(len(pool_rest), args.n - args.n // 2, replace=False)]
    rng.shuffle(pick)

    out_dir = os.path.join(RES, "spotcheck")
    os.makedirs(out_dir, exist_ok=True)
    rows, sheet = [], 1
    with open(os.path.join(out_dir, "answers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "clip", "frame", "object_ok (y/n)", "coated_map_ok (most/some/no)",
                    "red_cells_really_new (all/most/some/none/no red)", "missed_new_coating (y/n)", "notes"])
        for n, (c, a, i) in enumerate(pick, 1):
            d = np.load(os.path.join(DATA, "labels", args.labels, "htc", c + ".npz"))
            box = tuple(int(x) for x in d["box"][a])
            obj = np.load(os.path.join(DATA, "teacher", "htc", c, "masks.npz"), allow_pickle=True)["masks"][i]
            prev = cv2.imread(os.path.join(FRAMES, "htc", c, "%03d.jpg" % (i - 1)))
            cur = cv2.imread(os.path.join(FRAMES, "htc", c, "%03d.jpg" % i))
            outline = cur.copy()
            cnts, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(outline, cnts, -1, (0, 255, 0), 2)
            s = d["s"][a] * d["sv"][a]
            m = (d["m"][a, 0] >= 0.5) * d["mv"][a, 0]
            row = [tag(crop_box(prev, box, P, cv2.INTER_AREA), "#%d  t-1" % n),
                   tag(crop_box(outline, box, P, cv2.INTER_AREA), "t, object"),
                   tag(heat(s, (0, 140, 255)), "how coated (orange)"),
                   tag(heat(m.astype(np.float32), (0, 0, 255)), "new in last 1 s (red)")]
            rows.append(np.hstack(row))
            w.writerow([n, c, i, "", "", "", "", ""])
            if len(rows) == 10 or n == len(pick):
                cv2.imwrite(os.path.join(out_dir, "sheet_%d.jpg" % sheet), np.vstack(rows))
                rows, sheet = [], sheet + 1
    print("wrote", sheet - 1, "sheets to", out_dir)


if __name__ == "__main__":
    main()
