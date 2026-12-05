# same maps as actions.py, but with the 8 hz knife from knife_dense.py, so each 0.5 s step sees
# the blade ~4 times instead of a straight-line guess. 8 hz frames use the nearest 2 hz alignment
# run: python action/actions_dense.py <spread_pipeline dir> <dense knife dir> <out dir>
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

pkg, kdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, pkg)
sys.path.insert(0, str(Path(__file__).parent))
import seglib
from make_slices import N_IN, SIZE, crop

GRID = 64
N_SUB = 2      # in-betweens per pair of 8 hz samples
WIDTH = 10
MIN_PX = 30


def blade(km, host):
    # middle -> tip; the handle is the end farther from the middle of the bread (as in actions.py)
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
    tip = b if np.linalg.norm(a - c) > np.linalg.norm(b - c) else a
    return np.stack([(a + b) / 2, tip])


def draw(seg):
    m = np.zeros((SIZE, SIZE), np.uint8)
    p0, p1 = np.round(seg).astype(int)
    cv2.line(m, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1, WIDTH)
    return m.astype(bool)


def contact(seg, host):
    d = draw(seg)
    return float(np.clip((d & host).sum() / max(d.sum(), 1) / 0.5, 0, 1))


def slice_action(d, cache):
    z = np.load(d / "seg.npz")
    clip, ks, box = str(z["clip"]), [int(k) for k in z["frame_index"]], tuple(int(v) for v in z["crop_box"])
    if clip not in cache:
        kz = np.load(kdir / f"{clip}.npz")
        h, w = kz["shape"]
        st = np.load(seglib.DATA / "state" / f"{clip}.npz")
        cache[clip] = (np.unpackbits(kz["knife"], axis=-1)[..., :w].astype(bool), kz["t"], kz["k2"], st, seglib.load(clip)["t_s"])
    knife, td, k2, st, t2 = cache[clip]
    run_id, to_ref, (h, w) = st["run_id"], st["to_ref"], st["shape"]
    anchor = ks[N_IN - 1]
    i = run_id[anchor]
    host = z["state"][N_IN - 1] > 0
    n2 = len(t2)

    def seg_at(j):
        k = int(np.clip(k2[j], 0, n2 - 1))
        M = to_ref[k] if run_id[k] == i else to_ref[anchor]
        full = cv2.warpAffine(knife[j].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
        return blade(crop(full, box, cv2.INTER_NEAREST).astype(bool), host)

    # t2 are real frame times, up to ~40 ms off the 8 hz grid, so match loosely (under half a step)
    eps = 0.05
    S = np.zeros((3, SIZE, SIZE), np.float32)
    D = np.zeros((2, SIZE, SIZE), np.float32)
    W = np.zeros((SIZE, SIZE), np.float32)
    path, turns, seen, touch, cache_seg = 0.0, [], [], 0.0, {}
    for k in range(1, 4):
        t_lo, t_hi = t2[ks[N_IN - 2 + k]], t2[ks[N_IN - 1 + k]]
        span = [j for j in range(len(td)) if t_lo - eps <= td[j] <= t_hi + eps]
        for j in span:
            if j not in cache_seg:
                cache_seg[j] = seg_at(j)
        got = [j for j in span if cache_seg[j] is not None]
        seen.append(len(got) / max(len(span), 1))
        for j0, j1 in zip(got[:-1], got[1:]):
            s0, s1 = cache_seg[j0], cache_seg[j1]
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
            S[k - 1] = np.maximum(S[k - 1], draw(cache_seg[got[0]]) * contact(cache_seg[got[0]], host))
    fut = [j for j in cache_seg if td[j] > t2[anchor] + eps and cache_seg[j] is not None]
    dt = float(np.median(np.diff(td))) if len(td) > 1 else 0.125
    touch = dt * sum(contact(cache_seg[j], host) for j in fut)
    D = D / np.maximum(W, 1e-6)
    small = lambda a: cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA)
    m = float(np.mean(seen))
    A = np.stack([small(S[0]), small(S[1]), small(S[2]), small(D[0]), small(D[1]), np.full((GRID, GRID), m, np.float32)])
    size = np.sqrt(max(host.sum(), 1))
    total_t = t2[ks[-1]] - t2[anchor]
    g = np.array([path / size, path / size / max(total_t, 1e-3), touch, np.mean(turns) / 90 if turns else 0.0, m], np.float32)
    # knife masks at the 8 slice frames (for figures), from the 8 hz sample at the same time
    kn = []
    for k in ks:
        j = int(np.argmin(np.abs(td - t2[k])))
        kk = int(np.clip(k2[j], 0, n2 - 1))
        M = to_ref[kk] if run_id[kk] == i else to_ref[anchor]
        full = cv2.warpAffine(knife[j].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
        kn.append(small(crop(full, box, cv2.INTER_NEAREST).astype(np.float32)))
    return A.astype(np.float16), g, np.stack(kn).astype(np.float16)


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
