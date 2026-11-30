# which way of lining up two frames works best? checked on the wtc masks
# run: python scripts/check_align.py
import argparse
import json
import os

import cv2
import numpy as np

from common import (CUT, RES, compose, dis_flow, fit_motion, gray, hybrid_flow, load_clip,
                    warp_flow, warp_labels, wtc_clips)

EYE = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def coat_iou(prev, cur):
    # coated pixels before (moved into this frame) vs coated pixels now
    ok = (prev != 255) & (cur > 0)
    a, b = (prev == 2) & ok, (cur == 2) & ok
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyb", type=float, default=6.0, help="px, see hybrid_flow in common.py")
    ap.add_argument("--out", default="check_align.json")
    args = ap.parse_args()

    def hybrid(fl, A):
        return hybrid_flow(fl, A, args.hyb)

    out = {"hyb": args.hyb, "pairs": [], "summary": {}}
    for osc, clip in wtc_clips():
        meta, imgs, masks = load_clip("wtc", clip)
        g = [gray(x) for x in imgs]
        for i in range(len(imgs) - 1):
            dt = meta["times"][i + 1] - meta["times"][i]
            if meta["cut"][i] > CUT or dt > 1.5:
                continue
            a, b = masks[i], masks[i + 1]
            fl = dis_flow(g[i + 1], g[i])  # from b back to a
            A = fit_motion(fl, b > 0)
            p = {"clip": clip, "i": i,
                 "identity": coat_iou(a, b),
                 "dense": coat_iou(warp_flow(a, fl), b),
                 "similarity": coat_iou(warp_labels(a, A if A is not None else EYE, b.shape), b),
                 "hybrid": coat_iou(warp_flow(a, hybrid(fl, A)), b),
                 "fit_failed": A is None}
            # object and camera basically still: no alignment is the truth here, so check
            # how many of the real new-coating pixels each method keeps
            conv = (a == 1) & (b == 2)
            if A is not None and np.abs(A[:, :2] - EYE[:, :2]).max() < 0.01 and np.abs(A[:, 2]).max() < 1.0 and conv.sum() > 50:
                p["still_conv_px"] = int(conv.sum())
                for m, aw in [("dense", warp_flow(a, fl)), ("hybrid", warp_flow(a, hybrid(fl, A)))]:
                    p["still_recall_" + m] = float(((aw == 1) & (b == 2) & conv).sum() / conv.sum())
            out["pairs"].append(p)

        # 2 s and 3 s apart: chain the 1 s fits, or chain dense flow (the old way)
        for k in [2, 3]:
            for i in range(len(imgs) - k):
                span = range(i, i + k)
                if any(meta["cut"][j] > CUT for j in span) or meta["times"][i + k] - meta["times"][i] > k + 0.5:
                    continue
                fls = {j: dis_flow(g[j + 1], g[j]) for j in span}
                fits = {j: fit_motion(fls[j], masks[j + 1] > 0) for j in span}
                A = EYE
                ok = all(fits[j] is not None for j in span)
                if ok:
                    for j in span:
                        A = compose(A, fits[j])  # point in j+1 -> point in i
                # chain the 1 s flows, or one flow straight across k s
                h, w = g[i].shape
                grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
                pd, ph = grid.copy(), grid.copy()
                for j in range(i + k - 1, i - 1, -1):
                    pd = pd + cv2.remap(fls[j], pd[..., 0], pd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    fh = hybrid(fls[j], fits[j])
                    ph = ph + cv2.remap(fh, ph[..., 0], ph[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                chain = [cv2.remap(masks[i], q[..., 0], q[..., 1], cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255) for q in (pd, ph)]
                direct = warp_flow(masks[i], dis_flow(g[i + k], g[i]))
                out["pairs"].append({"clip": clip, "i": i, "k": k,
                                     "identity": coat_iou(masks[i], masks[i + k]),
                                     "similarity": coat_iou(warp_labels(masks[i], A, masks[i].shape), masks[i + k]) if ok else None,
                                     "dense_chain": coat_iou(chain[0], masks[i + k]),
                                     "hybrid_chain": coat_iou(chain[1], masks[i + k]),
                                     "dense_direct": coat_iou(direct, masks[i + k])})
        print(clip, len(out["pairs"]), flush=True)

    for k in [1, 2, 3]:
        ps = [p for p in out["pairs"] if p.get("k", 1) == k]
        s = {"pairs": len(ps)}
        for m in ["identity", "dense", "similarity", "hybrid", "dense_chain", "hybrid_chain", "dense_direct"]:
            v = [p[m] for p in ps if p.get(m) is not None]
            if v:
                s[m] = {"n": len(v), "median": round(float(np.median(v)), 3), "mean": round(float(np.mean(v)), 3)}
        if k == 1:
            s["fit_failed"] = sum(p["fit_failed"] for p in ps)
            st = [p for p in ps if "still_conv_px" in p]
            s["still_pairs_with_new_coating"] = len(st)
            for m in ["dense", "hybrid"]:
                v = [p["still_recall_" + m] for p in st]
                if v:
                    s["still_recall_" + m] = {"median": round(float(np.median(v)), 3), "mean": round(float(np.mean(v)), 3),
                                              "pixel_weighted": round(float(sum(p["still_recall_" + m] * p["still_conv_px"] for p in st)
                                                                            / sum(p["still_conv_px"] for p in st)), 3)}
        out["summary"]["k%d" % k] = s
    json.dump(out, open(os.path.join(RES, args.out), "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
