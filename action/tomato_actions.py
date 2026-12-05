# knife sweep maps for the tomato slices, same recipe as actions.py (the plate plays the bread,
# knife masks in seg.npz are already lined up with the current frame)
# out: <tomato dir>/actions/slices_2hz/<slice>.npz with A (6, 64, 64), g (5,), knife (8, 64, 64)
# run: python action/tomato_actions.py <tomato dir>
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(sys.argv[1])
SIZE, GRID, N_IN, N_SUB, WIDTH, MIN_PX = 256, 64, 5, 6, 10, 30


def blade(km, host):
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


small = lambda a: cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA)
src = root / "slices_2hz"
dst = root / "actions" / "slices_2hz"
dst.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(src / "slices.csv")))
seen_any = 0
for r in rows:
    z = np.load(src / r["slice"] / "seg.npz")
    host = z["state"][N_IN - 1] > 0
    segs = [blade(k, host) for k in z["knife"]]
    S = np.zeros((3, SIZE, SIZE), np.float32)
    D = np.zeros((2, SIZE, SIZE), np.float32)
    W = np.zeros((SIZE, SIZE), np.float32)
    path, turns, seen = 0.0, [], []
    for k in range(1, 4):
        s0, s1 = segs[N_IN - 2 + k], segs[N_IN - 1 + k]
        seen.append(((s0 is not None) + (s1 is not None)) / 2)
        if s0 is not None and s1 is not None:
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
        elif s0 is not None or s1 is not None:
            s = s0 if s0 is not None else s1
            S[k - 1] = np.maximum(S[k - 1], draw(s) * contact(s, host))
    D = D / np.maximum(W, 1e-6)
    m = float(np.mean(seen))
    A = np.stack([small(S[0]), small(S[1]), small(S[2]), small(D[0]), small(D[1]), np.full((GRID, GRID), m, np.float32)])
    size = np.sqrt(max(host.sum(), 1))
    touch = 0.5 * sum(contact(segs[j], host) for j in range(N_IN, 8) if segs[j] is not None)
    g = np.array([path / size, path / size / 1.5, touch, np.mean(turns) / 90 if turns else 0.0, m], np.float32)
    kn = np.stack([small(k.astype(np.float32)) for k in z["knife"]])
    np.savez_compressed(dst / f"{r['slice']}.npz", A=A.astype(np.float16), g=g, knife=kn.astype(np.float16))
    seen_any += m > 0
print(len(rows), "slices, knife seen in some future step for", seen_any)
