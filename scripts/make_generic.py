# plain change history for the "task maps -> generic change maps" ablation (proposal sec 5).
# copies a label set and only swaps m for the aligned frame difference (h1's frame_diff),
# so windows, state maps, tool maps and answers stay exactly the same
# run: python scripts/make_generic.py --base teacher_mix --dset htc --name framediff
import argparse
import glob
import json
import os

import cv2
import numpy as np

from common import DATA, G, RES, grid_frac, load_clip
from maps import L_HIST, chain, clip_flows, human_source


def pull_img(img, obj, p):
    # frame + its object mask seen from the anchor frame through the point map p
    x = cv2.remap(img.astype(np.float32), p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    k = cv2.remap(obj.astype(np.uint8), p[..., 0], p[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return x, k


def diff_hist(imgs, objs, fwd, bwd, i, box):
    # m[j] = how much the picture changed between i-j-1 and i-j, both seen in frame i (same chains as maps.py)
    shape = objs[i].shape
    back = [chain(fwd, bwd, i, -j, shape) if i - j >= 0 else None for j in range(L_HIST + 1)]
    m = np.zeros((L_HIST, G, G), np.float32)
    ok = np.zeros(L_HIST, bool)
    for j in range(L_HIST):
        if back[j] is None or back[j + 1] is None:
            break
        a, ka = pull_img(imgs[i - j - 1], objs[i - j - 1], back[j + 1])
        b, kb = pull_img(imgs[i - j], objs[i - j], back[j])
        known = objs[i] & ka & kb
        d = np.abs(b - a).max(-1) / 255
        m[j] = grid_frac(d * known, box) / np.maximum(grid_frac(known, box), 1e-6)
        ok[j] = True
    return m, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="teacher_mix", help="label set to copy everything else from")
    ap.add_argument("--dset", default="htc")
    ap.add_argument("--name", default="framediff")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(DATA, "labels", args.name, args.dset)
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA, "labels", args.base, args.dset, "*.npz")))
    if args.limit:
        files = files[:args.limit]

    summary, broken = {}, 0
    for f in files:
        clip = os.path.basename(f)[:-4]
        meta, imgs, masks = load_clip(args.dset, clip)
        # the object masks the base set was built from, so the flows match
        if args.base.startswith("human"):
            objs = human_source(masks)["obj"]
        else:
            objs = list(np.load(os.path.join(DATA, "teacher", args.dset, clip, "masks.npz"), allow_pickle=True)["masks"])
        fwd, bwd = clip_flows(imgs, objs, meta)
        d = dict(np.load(f))
        m = np.zeros_like(d["m"])
        for a, i in enumerate(d["idx"]):
            box = tuple(int(v) for v in d["box"][a])
            m[a], ok = diff_hist(imgs, objs, fwd, bwd, int(i), box)
            # a valid base cell on a step where our chain broke would mean the flows don't match
            broken += int(d["mv"][a][~ok].any())
            m[a] *= d["mv"][a]
        d["m"] = m
        np.savez_compressed(os.path.join(out_dir, clip + ".npz"), **d)
        v = d["mv"] > 0
        summary[clip] = {"anchors": int(len(d["idx"])), "mean_m_valid": round(float(m[v].mean()), 4) if v.any() else None}
        print(clip, summary[clip], flush=True)

    tot = {"clips": len(summary), "anchors": sum(s["anchors"] for s in summary.values()), "broken_steps": broken}
    print(tot)
    json.dump({"base": args.base, "total": tot, "clips": summary},
              open(os.path.join(RES, "labels_%s_%s.json" % (args.name, args.dset)), "w"), indent=1)


if __name__ == "__main__":
    main()
