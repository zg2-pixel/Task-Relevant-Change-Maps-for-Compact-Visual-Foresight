# stuff the other scripts share: paths, frame lists, the 32x32 grid, cut scores
import csv
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FRAMES = os.path.join(DATA, "frames")
WTC = os.path.join(DATA, "WhereToChange", "eval", "WTC-HowTo")
HTC = os.path.join(DATA, "HowToChange")
OBJECTS = ["apple", "bread", "cake"]
G = 32      # output map is G x G
W = 480     # everything is resized to this width
CUT = 0.3   # hist jump above this = shot cut (picked by eye on wtc, see results/figs/top_jumps.jpg)


def resize_w(img, interp=cv2.INTER_AREA):
    h = int(round(img.shape[0] * W / img.shape[1]))
    return cv2.resize(img, (W, h), interpolation=interp)


def hsv_hist(img):
    # 30 hue x 32 sat bins, img should already be 480 wide
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, None).flatten()


def hist_jump(a, b):
    return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def htc_rows(split, objects=OBJECTS):
    keep = {"coating_" + o for o in objects}
    with open(os.path.join(ROOT, "lists", "htc_coating_%s.csv" % split), newline="") as f:
        return [r for r in csv.DictReader(f) if r["osc"] in keep]


def wtc_clips():
    out = []
    for o in OBJECTS:
        for d in sorted(glob.glob(os.path.join(WTC, "coating_" + o, "JPEGImages_1fps", "*"))):
            out.append(("coating_" + o, os.path.basename(d)))
    return out


def load_clip(dset, clip):
    # frames saved by prep_wtc.py / prep_htc.py
    d = os.path.join(FRAMES, dset, clip)
    meta = json.load(open(os.path.join(d, "meta.json")))
    imgs = [cv2.imread(os.path.join(d, "%03d.jpg" % i)) for i in range(len(meta["times"]))]
    masks = None
    if dset == "wtc":
        masks = [np.array(Image.open(os.path.join(d, "m%03d.png" % i))) for i in range(len(imgs))]
    return meta, imgs, masks


def bbox(obj):
    ys, xs = np.nonzero(obj)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def square_box(obj, pad=1.1):
    # square around the object, long side x 1.1
    x0, y0, x1, y1 = bbox(obj)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = pad * max(x1 - x0, y1 - y0)
    return (int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(cx + s / 2)), int(round(cy + s / 2)))


def crop_box(x, box, size, interp):
    # crop a box (pad with zeros if it sticks out), resize to size x size
    x0, y0, x1, y1 = box
    pad = max(0, -x0, -y0, x1 - x.shape[1], y1 - x.shape[0])
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad)) + ((0, 0),) * (x.ndim - 2))
    return cv2.resize(x[y0 + pad:y1 + pad, x0 + pad:x1 + pad], (size, size), interpolation=interp)


def grid_frac(x, box):
    # fraction of each of the G x G cells covered by x (x is 0/1 or soft)
    return crop_box(x.astype(np.float32), box, G, cv2.INTER_AREA)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def dis_flow(a, b):
    # dense flow from gray a to gray b, so a(x) ~ b(x + flow(x))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(a, b, None)


def fit_motion(fl, obj, thresh=3.0):
    # one shift + rotate + scale for the whole object, ransac skips the junk flow
    # (fresh coating, spatula, hands). returns a 2x3 matrix or None
    ys, xs = np.nonzero(obj)
    if len(xs) < 100:
        return None
    step = max(1, len(xs) // 4000)
    xs, ys = xs[::step], ys[::step]
    src = np.stack([xs, ys], 1).astype(np.float32)
    dst = src + fl[ys, xs]
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thresh)
    # give up if under 30% agree (0.1 like opencv videostab was worse, see check_align)
    if A is None or inl.mean() < 0.3:
        return None
    return A


def hybrid_flow(fl, A, thresh=3.0):
    # dense flow, but where it's more than thresh px off the overall motion, use that instead
    if A is None:
        return fl
    h, w = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    sx = A[0, 0] * gx + A[0, 1] * gy + A[0, 2] - gx
    sy = A[1, 0] * gx + A[1, 1] * gy + A[1, 2] - gy
    bad = np.hypot(fl[..., 0] - sx, fl[..., 1] - sy) > thresh
    out = fl.copy()
    out[bad] = np.stack([sx, sy], -1)[bad]
    return out


def compose(A, B):
    # apply B first, then A (both 2x3)
    a = np.vstack([A, [0, 0, 1]])
    b = np.vstack([B, [0, 0, 1]])
    return (a @ b)[:2]


def warp_labels(m, A, shape, border=255):
    # out(x) = m(A x), pixels that come from outside the frame get the border value
    return cv2.warpAffine(m, A.astype(np.float32), (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=border)


def warp_flow(x, fl, border=255):
    h, w = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(x, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)
