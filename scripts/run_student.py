# run the trained student on every frame (htc + wtc) and save its coated map like a teacher state file,
# so the label / eval scripts can use it. object box still comes from the teacher's object mask
# run: python scripts/run_student.py --backbone dino
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch

from common import DATA, crop_box, load_clip, square_box
from student_feats import S, Backbone
from teacher_masks import pick_device
from train_student import Head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dino")
    ap.add_argument("--dset", default="htc,wtc")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = pick_device()
    bb = Backbone(args.backbone, dev)
    head = Head().to(dev).eval()
    head.load_state_dict(torch.load(os.path.join(DATA, "models", "student_%s.pt" % args.backbone), map_location=dev))
    out_name = "states_student_%s.npz" % args.backbone
    t0 = time.time()
    for dset in args.dset.split(","):
        clips = sorted(os.path.basename(d) for d in glob.glob(os.path.join(DATA, "teacher", dset, "*")))
        for n, clip in enumerate(clips):
            d = os.path.join(DATA, "teacher", dset, clip)
            if os.path.exists(os.path.join(d, out_name)) or not os.path.exists(os.path.join(d, "masks.npz")):
                continue
            obj = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
            _, imgs, _ = load_clip(dset, clip)
            p = np.zeros(obj.shape, np.uint8)
            todo = [i for i in range(len(obj)) if obj[i].sum() >= 200]
            for s in range(0, len(todo), 16):
                chunk = todo[s:s + 16]
                boxes = [square_box(obj[i]) for i in chunk]
                crops = [crop_box(imgs[i][..., ::-1].copy(), b, S, cv2.INTER_AREA) for i, b in zip(chunk, boxes)]
                pr = torch.sigmoid(head(bb(crops).float())[:, 0]).cpu().numpy()
                for i, b, q in zip(chunk, boxes, pr):
                    big = cv2.resize(q, (b[2] - b[0], b[3] - b[1]), interpolation=cv2.INTER_LINEAR)
                    x0, y0, x1, y1 = b
                    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, obj.shape[2]), min(y1, obj.shape[1])
                    p[i, ya:yb, xa:xb] = np.round(255 * big[ya - y0:yb - y0, xa - x0:xb - x0])
            np.savez_compressed(os.path.join(d, out_name), p=p)
            if n % 20 == 0:
                print(dset, "[%d/%d] %s  %.0fs" % (n + 1, len(clips), clip, time.time() - t0), flush=True)
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
