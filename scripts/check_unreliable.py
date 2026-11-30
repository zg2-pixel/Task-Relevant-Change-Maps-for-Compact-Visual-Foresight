# do the "can't line this up" marks catch real misalignment? (ta question 2)
# on wtc, a coated pixel that looks uncoated 1 s later almost always means the frames are not lined up,
# so compare that "reversal" rate in cells we keep vs cells we throw out
# run: python scripts/check_unreliable.py
import json
import os

import cv2
import numpy as np

from common import RES, dis_flow, fit_motion, gray, grid_frac, hybrid_flow, load_clip, square_box, wtc_clips
from maps import HYB, step_ok


def main():
    res = {"pairs": 0}
    kept = {"coated": 0, "reversed": 0, "cells": 0}
    dropped = {"coated": 0, "reversed": 0, "cells": 0}
    by_reason = {}
    for osc, clip in wtc_clips():
        meta, imgs, masks = load_clip("wtc", clip)
        g = [gray(x) for x in imgs]
        for i in range(len(imgs) - 1):
            if not step_ok(meta, i):
                continue
            a, b = masks[i], masks[i + 1]
            if (b > 0).sum() < 200:
                continue
            res["pairs"] += 1
            fl = dis_flow(g[i + 1], g[i])  # frame i+1 -> where it was in frame i
            A = fit_motion(fl, b > 0)
            hf = hybrid_flow(fl, A, HYB)
            h, w = fl.shape[:2]
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            prev = cv2.remap(a, gx + hf[..., 0], gy + hf[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            box = square_box(b > 0)
            occ = grid_frac(b > 0, box)
            known = (b > 0) & ((prev == 1) | (prev == 2))
            kn = grid_frac(known, box)
            # the rule the label maker uses: a cell counts only if most of it can be found in the other frame
            ok = (occ >= 0.25) & (kn >= 0.5 * occ)
            # extra flag: most of the cell had its dense flow replaced by the overall motion
            if A is not None:
                sx = A[0, 0] * gx + A[0, 1] * gy + A[0, 2] - gx
                sy = A[1, 0] * gx + A[1, 1] * gy + A[1, 2] - gy
                replaced = np.hypot(fl[..., 0] - sx, fl[..., 1] - sy) > HYB
            else:
                replaced = np.zeros(b.shape, bool)
            rep = grid_frac(replaced & (b > 0), box) / np.maximum(occ, 1e-6)
            was = grid_frac((prev == 2) & (b > 0), box)
            rev = grid_frac((prev == 2) & (b == 1), box)
            cells = occ >= 0.25
            for name, sel in [("kept", cells & ok), ("dropped_unknown", cells & ~ok)]:
                bucket = kept if name == "kept" else dropped
                bucket["coated"] += float(was[sel].sum())
                bucket["reversed"] += float(rev[sel].sum())
                bucket["cells"] += int(sel.sum())
            for name, sel in [("kept_flow_mostly_replaced", cells & ok & (rep > 0.5)),
                              ("kept_flow_mostly_dense", cells & ok & (rep <= 0.5)),
                              ("fit_failed", cells & ok & (A is None))]:
                r = by_reason.setdefault(name, {"coated": 0, "reversed": 0, "cells": 0})
                r["coated"] += float(was[sel].sum())
                r["reversed"] += float(rev[sel].sum())
                r["cells"] += int(sel.sum())
        print(clip, res["pairs"], flush=True)

    def rate(d):
        return round(d["reversed"] / max(d["coated"], 1e-6), 4)
    res["kept"] = dict(kept, reversal_rate=rate(kept))
    res["dropped_unknown"] = dict(dropped, reversal_rate=rate(dropped))
    res["kept_split"] = {k: dict(v, reversal_rate=rate(v)) for k, v in by_reason.items()}
    print(json.dumps({k: v for k, v in res.items()}, indent=1))
    json.dump(res, open(os.path.join(RES, "check_unreliable.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
