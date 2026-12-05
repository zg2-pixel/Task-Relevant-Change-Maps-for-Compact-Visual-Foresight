# tomato clips -> 8-frame slices in the actionsense format (f0..f7.jpg, seg.npz, slices.csv)
# state on the plate: 1 bare, 2 sauce, 3 hidden (hand / knife). the plate gets pushed around,
# so each frame is lined up with the current one (dense flow on the plate + one shift / turn / scale)
# run: python action/tomato_slices.py <tomato dir> scripts action [--episodes 0,18]
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("ours")
ap.add_argument("runs")
ap.add_argument("--episodes", default="")
args = ap.parse_args()
sys.path.insert(0, args.ours)
sys.path.insert(0, args.runs)
from common import compose, dis_flow, fit_motion, gray

ROOT = Path(args.root)
SEG, OUT = ROOT / "seg", ROOT / "slices_2hz"
SIZE, GRID, N_IN, N_OUT = 256, 64, 5, 3
AREA = (600, 20000)        # knife px at the 512 crop
MIN_ELONG = 3.0
STATIC_FRAC = 0.5
man = json.load(open(ROOT / "manifest.json"))
person = {e["episode_index"]: ("T_green" if "greenknife" in e["source_episode_dir"] else "T_orange") for e in man["episodes"]}


def elong(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return 0.0
    ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def plate_mask(img, prev):
    g = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=300, param1=100, param2=60, minRadius=180, maxRadius=250)
    c = cs[0][0] if cs is not None else prev
    m = np.zeros(img.shape[:2], np.uint8)
    if c is not None:
        cv2.circle(m, (int(c[0]), int(c[1])), int(0.95 * c[2]), 1, -1)
    return m.astype(bool), c


def episode(ep_path, rows):
    z = np.load(ep_path, allow_pickle=True)
    S = int(z["size"])
    un = lambda a: np.unpackbits(a, axis=-1)[..., :S].astype(bool)
    ep = ep_path.stem
    idx = int(ep.split("_")[1])
    imgs = [cv2.imread(str(SEG / "frames" / ep / f"{j:03d}.jpg")) for j in range(len(z["hand"]))]
    n = len(imgs)
    sauce = un(z["sauce"])
    hands = un(z["hand"])
    cands = [(un(k) if len(k) else np.zeros((0, S, S), bool), s) for k, s in zip(z["knife"], z["knife_scores"])]
    freq = np.zeros((S, S), np.float32)
    for m, s in cands:
        if len(m):
            freq += m.any(0)
    static = freq >= STATIC_FRAC * n
    plates, knife, prev = [], np.zeros((n, S, S), bool), None
    for j in range(n):
        p, prev = plate_mask(imgs[j], prev)
        plates.append(p)
        best = None
        for m, s in zip(*cands[j]):
            a = m.sum()
            if a == 0 or (m & static).sum() > 0.3 * a or (m & hands[j]).sum() > 0.5 * a:
                continue
            free = m & ~hands[j]
            if AREA[0] <= free.sum() <= AREA[1] and elong(free) >= MIN_ELONG and (best is None or s > best[1]):
                best = (free, s)
        if best is not None:
            knife[j] = best[0]
    hide = [cv2.dilate((hands[j] | knife[j]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for j in range(n)]
    state = np.zeros((n, S, S), np.uint8)
    for j in range(n):
        s = np.where(plates[j], 1, 0).astype(np.uint8)
        s[plates[j] & sauce[j]] = 2
        s[plates[j] & hide[j]] = 3
        state[j] = s
    ok = np.array([plates[j].sum() > 0 and (plates[j] & ~hide[j]).sum() >= 0.5 * plates[j].sum() for j in range(n)])
    # one shift / turn / scale between neighbours, fit on visible plate (sauce and knife are outliers)
    g = [gray(x) for x in imgs]
    fwd, bwd = {}, {}
    for j in range(n - 1):
        fwd[j] = fit_motion(dis_flow(g[j], g[j + 1]), plates[j] & ~hide[j])
        bwd[j] = fit_motion(dis_flow(g[j + 1], g[j]), plates[j + 1] & ~hide[j + 1])
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)

    def to(t, j):
        # map from frame t coordinates to frame j coordinates (None if a link is missing)
        M = I.copy()
        rng = range(t, j) if j > t else range(t - 1, j - 1, -1)
        for a in rng:
            step = fwd.get(a) if j > t else bwd.get(a)
            if step is None:
                return None
            M = compose(step, M)
        return M

    def warp(m, M, nearest=True):
        return cv2.warpAffine(m, M, (S, S), flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP,
                              borderValue=0)

    made = 0
    for t in range(N_IN - 1, n - N_OUT):
        ks = list(range(t - N_IN + 1, t + N_OUT + 1))
        Ms = [to(t, j) for j in ks]
        good = [bool(ok[j] and Ms[i] is not None) for i, j in enumerate(ks)]
        if not (good[N_IN - 1] and sum(good[:N_IN]) >= 4 and sum(good[N_IN:]) >= 2):
            continue
        inner = state[t] > 0
        sts, kn, hd, fr = [], [], [], []
        for i, j in enumerate(ks):
            M = Ms[i] if Ms[i] is not None else I
            st = warp(state[j], M) if good[i] else np.where(inner, 3, 0).astype(np.uint8)
            st[~inner] = 0
            sts.append(cv2.resize(st, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST))
            kn.append(cv2.resize(warp(knife[j].astype(np.uint8), M), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool))
            hd.append(cv2.resize(warp(hands[j].astype(np.uint8), M), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool))
            fr.append(cv2.resize(warp(imgs[j], M, nearest=False), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        sts = np.stack(sts)
        bare = sts[N_IN - 1] == 1
        if bare.sum() < 200:
            continue
        sid = f"{ep}_t{t:03d}"
        dd = OUT / sid
        dd.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(fr):
            cv2.imwrite(str(dd / f"f{i}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.savez_compressed(dd / "seg.npz", state=sts, knife=np.stack(kn), glove=np.stack(hd), ok=np.array(good),
                            frame_index=np.array(ks), clip=ep, subject=person[idx], kind="tomato", rate_hz=2.0,
                            codes="0 outside plate, 1 bare, 2 sauce, 3 hidden")
        fut = sts[N_IN:]
        new = bare & (fut == 2).any(0)
        rows.append({"slice": sid, "clip": ep, "subject": person[idx], "kind": "tomato", "rate_hz": 2.0, "t_start_s": round(ks[0] / 2, 2),
                     "ok_in": sum(good[:N_IN]), "ok_out": sum(good[N_IN:]),
                     "coverage_now": round(float((sts[N_IN - 1] == 2).sum() / max((sts[N_IN - 1] > 0).sum(), 1)), 4),
                     "new_px": int(new.sum()), "judged_bare_px": int((bare & ((fut == 2).any(0) | (fut == 1).all(0))).sum()),
                     "new_share_of_bare": round(float(new.sum() / max(bare.sum(), 1)), 4), "clip_spread_on_board": True})
        made += 1
    return made, int(knife.reshape(n, -1).any(1).sum()), n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eps = sorted(SEG.glob("episode_*.npz"))
    if args.episodes:
        keep = {int(e) for e in args.episodes.split(",")}
        eps = [e for e in eps if int(e.stem.split("_")[1]) in keep]
    rows = []
    for e in eps:
        made, kf, n = episode(e, rows)
        print(f"{e.stem}: {made} slices, knife found in {kf}/{n} frames", flush=True)
    with open(OUT / "slices.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("total", len(rows), "slices")


if __name__ == "__main__":
    main()
