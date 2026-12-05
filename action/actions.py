# knife sweep maps for every slice (teammate's notes sec 3.4), from the knife-in-use masks.
# blade spots between samples are filled in on a straight line, weighted by how much is on the bread
# out: <out>/slices_<r>hz/<slice>.npz, A (6, 64, 64) = sweep at step 1/2/3, dx, dy, knife seen,
# g (5,) = path length, speed, time on bread, turn, share of steps with a knife
# run: python action/actions.py <spread_pipeline dir> <knife dir> <out dir>
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

pkg, kdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, pkg)
import seglib
from make_slices import N_IN, SIZE, crop

GRID = 64
N_SUB = 6      # in-between blade positions per pair of samples
WIDTH = 10     # px at 256, about one blade width
MIN_PX = 30    # fewer knife pixels than this (at 256) = no knife seen


def blade(km, glove, host):
    # middle -> tip of the knife. the glove masks often miss the knife hand, so the handle is
    # just the end farther from the middle of the bread
    ys, xs = np.nonzero(km)
    if len(xs) < MIN_PX:
        return None
    P = np.stack([xs, ys], 1).astype(np.float32)
    mu = P.mean(0)
    e = np.linalg.svd(P - mu, full_matrices=False)[2][0]
    t = (P - mu) @ e
    a, b = mu + np.quantile(t, 0.02) * e, mu + np.quantile(t, 0.98) * e
    hy, hx = np.nonzero(host)
    c = np.array([hx.mean(), hy.mean()]) if len(hx) else np.array([SIZE / 2, SIZE / 2])
    a_is_handle = np.linalg.norm(a - c) > np.linalg.norm(b - c)
    tip = b if a_is_handle else a
    return np.stack([(a + b) / 2, tip])


def draw(seg):
    m = np.zeros((SIZE, SIZE), np.uint8)
    p0, p1 = np.round(seg).astype(int)
    cv2.line(m, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1, WIDTH)
    return m.astype(bool)


def contact(seg, host):
    d = draw(seg)
    return float(np.clip((d & host).sum() / max(d.sum(), 1) / 0.5, 0, 1))


def aligned(masks, ks, anchor, run_id, to_ref, box, shape):
    # same lining-up as make_slices: frames outside the run use the anchor frame's transform
    i = run_id[anchor]
    h, w = shape
    res = []
    for k in ks:
        M = to_ref[k] if run_id[k] == i else to_ref[anchor]
        full = cv2.warpAffine(masks[k].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
        res.append(crop(full, box, cv2.INTER_NEAREST).astype(bool))
    return res


def slice_action(d, cache):
    z = np.load(d / "seg.npz")
    clip, ks, box = str(z["clip"]), z["frame_index"], tuple(int(v) for v in z["crop_box"])
    if clip not in cache:
        kz = np.load(kdir / f"{clip}.npz")
        h, w = kz["shape"]
        st = np.load(seglib.DATA / "state" / f"{clip}.npz")
        cache[clip] = (np.unpackbits(kz["knife"], axis=-1)[..., :w].astype(bool), seglib.load(clip)["hand"], st)
    knife, hands, st = cache[clip]
    host = z["state"][N_IN - 1] > 0
    # every 2 hz sample from the anchor to the last future frame (1 hz slices also get in-betweens)
    frames = list(range(int(ks[N_IN - 1]), int(ks[-1]) + 1))
    anchor = int(ks[N_IN - 1])
    km = aligned(knife, frames, anchor, st["run_id"], st["to_ref"], box, st["shape"])
    gm = aligned(hands, frames, anchor, st["run_id"], st["to_ref"], box, st["shape"])
    segs = {f: blade(k, g, host) for f, k, g in zip(frames, km, gm)}
    S = np.zeros((3, SIZE, SIZE), np.float32)
    D = np.zeros((2, SIZE, SIZE), np.float32)
    W = np.zeros((SIZE, SIZE), np.float32)
    path, turns, seen = 0.0, [], []
    for k in range(1, 4):
        span = [f for f in frames if ks[N_IN - 2 + k] <= f <= ks[N_IN - 1 + k]]
        got = [f for f in span if segs[f] is not None]
        seen.append(len(got) / len(span))
        for f0, f1 in zip(got[:-1], got[1:]):
            s0, s1 = segs[f0], segs[f1]
            p0, p1 = contact(s0, host), contact(s1, host)
            v = s1.mean(0) - s0.mean(0)
            path += float(np.linalg.norm(v))
            a0, a1 = [np.degrees(np.arctan2(*(s[1] - s[0])[::-1])) for s in (s0, s1)]
            turns.append(abs((a1 - a0 + 180) % 360 - 180))
            unit = v / np.linalg.norm(v) if np.linalg.norm(v) > 1 else np.zeros(2)
            for u in np.linspace(0, 1, N_SUB + 2):
                hit = draw((1 - u) * s0 + u * s1) * ((1 - u) * p0 + u * p1)
                S[k - 1] = np.maximum(S[k - 1], hit)
                D += unit[:, None, None] * hit
                W += hit
        if len(got) == 1:
            S[k - 1] = np.maximum(S[k - 1], draw(segs[got[0]]) * contact(segs[got[0]], host))
    D = D / np.maximum(W, 1e-6)
    small = lambda a: cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA)
    m = float(np.mean(seen))
    A = np.stack([small(S[0]), small(S[1]), small(S[2]), small(D[0]), small(D[1]), np.full((GRID, GRID), m, np.float32)])
    size = np.sqrt(max(host.sum(), 1))
    # samples are 0.5 s apart; time on the bread = contact summed over the future samples
    touch = 0.5 * sum(contact(segs[f], host) for f in frames[1:] if segs[f] is not None)
    g = np.array([path / size, path / size / (0.5 * (len(frames) - 1)), touch, np.mean(turns) / 90 if turns else 0.0, m],
                 np.float32)
    kn = np.stack([small(k.astype(np.float32)) for k in aligned(knife, [int(k) for k in ks], anchor, st["run_id"], st["to_ref"], box, st["shape"])])
    return A.astype(np.float16), g, kn.astype(np.float16)


cache = {}
for rate in (2, 1):
    root = seglib.DATA / f"slices_{rate}hz"
    dst = out / f"slices_{rate}hz"
    dst.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "slices.csv")))
    seen_any = 0
    for r in rows:
        A, g, kn = slice_action(root / r["slice"], cache)
        np.savez_compressed(dst / f"{r['slice']}.npz", A=A, g=g, knife=kn)
        seen_any += g[-1] > 0
    print(f"{rate} hz: {len(rows)} slices, knife seen in some future step for {seen_any}", flush=True)
