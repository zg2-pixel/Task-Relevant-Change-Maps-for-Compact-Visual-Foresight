# per-pixel states of a clip -> the 32x32 maps we train / test on
# a source has, per frame: p = how coated (0..1), obj = object mask, known = pixels we trust
import cv2
import numpy as np

from common import CUT, G, dis_flow, fit_motion, gray, grid_frac, hybrid_flow, square_box

L_HIST = 4   # history maps, 4 past steps like most forecasting papers (see design notes)
K = 3        # horizons +1, +2, +3 s
HYB = 6.0    # px, picked with scripts/check_align.py


def human_source(masks):
    return {"p": [(m == 2).astype(np.float32) for m in masks], "obj": [m > 0 for m in masks],
            "known": [(m == 1) | (m == 2) for m in masks]}


def step_ok(meta, i):
    # frames i and i+1 are 1 s apart and there is no cut in between
    return meta["times"][i + 1] - meta["times"][i] < 1.5 and meta["cut"][i] <= CUT


def clip_flows(imgs, objs, meta):
    # flow for every neighbor pair. fwd[i]: i -> i+1, bwd[i]: i+1 -> i
    g = [gray(x) for x in imgs]
    fwd, bwd = {}, {}
    for i in range(len(imgs) - 1):
        if not step_ok(meta, i):
            continue
        f = dis_flow(g[i], g[i + 1])
        fwd[i] = hybrid_flow(f, fit_motion(f, objs[i]), HYB)
        b = dis_flow(g[i + 1], g[i])
        bwd[i] = hybrid_flow(b, fit_motion(b, objs[i + 1]), HYB)
    return fwd, bwd


def chain(fwd, bwd, i, k, shape):
    # where each pixel of frame i ends up in frame i+k (k can be negative), None if broken
    h, w = shape
    p = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
    step = 1 if k > 0 else -1
    for a in range(i, i + k, step):
        f = fwd.get(a) if step > 0 else bwd.get(a - 1)
        if f is None:
            return None
        p = p + cv2.remap(f, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return p


def pull(src, j, p):
    # source frame j seen from another frame through the point map p (None = same frame)
    if p is None:
        return src["p"][j], src["known"][j]
    pp = cv2.remap(src["p"][j], p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    kk = cv2.remap(src["known"][j].astype(np.uint8), p[..., 0], p[..., 1], cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return pp, kk


def state(src, i, box):
    # coated share per cell + which cells count (enough object, mostly known)
    occ = grid_frac(src["obj"][i], box)
    kt = grid_frac(src["known"][i], box)
    ok = (occ >= 0.25) & (kt >= 0.5 * occ)
    s = grid_frac(src["p"][i] * src["known"][i], box) / np.maximum(kt, 1e-6)
    return s * ok, ok, occ


def change(old, new, known_t, box, ok, occ, order=False):
    # how much of each cell got coated between old and new
    # order=True: coated -> uncoated can't happen, so those pixels don't count
    known = known_t & old[1] & new[1]
    if order:
        known &= ~((old[0] > 0.5) & (new[0] < 0.5))
    kn = grid_frac(known, box)
    c = grid_frac(np.clip(new[0] - old[0], 0, 1) * known, box) / np.maximum(kn, 1e-6)
    v = ok & (kn >= 0.5 * occ)
    return c * v, v


def iso_up(y, w):
    # closest non-decreasing fit along axis 0, w = 0 where unknown (max-min formula, fine when short)
    T = len(y)
    cy = np.concatenate([np.zeros_like(y[:1]), np.cumsum(y * w, 0)])
    cw = np.concatenate([np.zeros_like(w[:1]), np.cumsum(w, 0)])
    out = np.zeros_like(y)
    for t in range(T):
        best = np.full(y.shape[1:], -np.inf)
        for a in range(t + 1):
            lo = np.full(y.shape[1:], np.inf)
            for b in range(t, T):
                sw = cw[b + 1] - cw[a]
                lo = np.where(sw > 0, np.minimum(lo, (cy[b + 1] - cy[a]) / np.maximum(sw, 1e-9)), lo)
            best = np.where(np.isfinite(lo), np.maximum(best, lo), best)
        out[t] = np.where(np.isfinite(best), best, 0)
    return out


def mono_states(src, frames, pts, box, ok, occ):
    # spoc's ordering rule for soft scores: coating only goes up, so each cell's coated share over
    # these frames gets swapped for the closest non-decreasing curve
    S, W = [], []
    for j, p in zip(frames, pts):
        pp, kk = pull(src, j, p)
        kn = grid_frac(kk, box)
        S.append(grid_frac(pp * kk, box) / np.maximum(kn, 1e-6))
        W.append(ok & (kn >= 0.5 * occ))
    W = np.stack(W)
    return iso_up(np.stack(S).astype(np.float32), W.astype(np.float32)), W


def tool_frac(tools, j, p, box):
    # share of each cell covered by tool / hand in frame j, seen from the anchor frame
    t = tools[j].astype(np.uint8)
    if p is not None:
        t = cv2.remap(t, p[..., 0], p[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return grid_frac(t > 0, box)


def anchor_maps(src_in, src_tgt, fwd, bwd, i, tools=None, mono=False, mono_tgt=False):
    # inputs from src_in, answers from src_tgt, both on src_in's box. tools: per-frame tool / hand
    # masks, tl = where the tool was lately, ta = where it goes next (action extension only)
    # mono: inputs from the ordered shares (past only), mono_tgt: answers too (future too, offline)
    if src_in["obj"][i].sum() < 200 or src_tgt["obj"][i].sum() < 200:
        return None
    shape = src_in["obj"][i].shape
    box = square_box(src_in["obj"][i])
    s, sv, occ = state(src_in, i, box)
    _, yok, yocc = state(src_tgt, i, box)

    y = np.zeros((K, G, G), np.float32)
    yv = np.zeros((K, G, G), bool)
    ta = np.zeros((K, G, G), np.float32)
    sweep = np.zeros((G, G), np.float32)
    pk = []
    for k in range(1, K + 1):
        if i + k >= len(src_tgt["p"]):
            break
        p = chain(fwd, bwd, i, k, shape)
        if p is None:
            break
        pk.append(p)
        y[k - 1], yv[k - 1] = change(pull(src_tgt, i, None), pull(src_tgt, i + k, p), src_tgt["known"][i], box,
                                     yok, yocc, src_tgt.get("order", False))
        if tools is not None:
            sweep = np.maximum(sweep, tool_frac(tools, i + k, p, box))
            ta[k - 1] = sweep

    # history: m[j] = what got coated between i-j-1 and i-j, seen in frame i
    m = np.zeros((L_HIST, G, G), np.float32)
    mv = np.zeros((L_HIST, G, G), bool)
    back = [chain(fwd, bwd, i, -j, shape) if i - j >= 0 else None for j in range(L_HIST + 1)]
    tl = np.zeros((L_HIST, G, G), np.float32)
    for j in range(L_HIST):
        if back[j] is None:
            break
        if tools is not None:
            tl[j] = tool_frac(tools, i - j, back[j] if j else None, box)
        if back[j + 1] is None:
            break
        m[j], mv[j] = change(pull(src_in, i - j - 1, back[j + 1]), pull(src_in, i - j, back[j]),
                             src_in["known"][i], box, sv, occ, src_in.get("order", False))

    if mono:
        # frames we can line up with i, oldest first
        n = next((j for j in range(L_HIST + 1) if back[j] is None), L_HIST + 1)
        past = [i - j for j in range(n - 1, -1, -1)]
        bp = [back[j] if j else None for j in range(n - 1, -1, -1)]
        f, w = mono_states(src_in, past, bp, box, sv, occ)
        s = f[-1] * sv
        m[:], mv[:] = 0, False
        for j in range(n - 1):
            mv[j] = w[-1 - j] & w[-2 - j]
            m[j] = np.clip(f[-1 - j] - f[-2 - j], 0, 1) * mv[j]
        if mono_tgt and pk:
            f, w = mono_states(src_tgt, past + [i + k for k in range(1, len(pk) + 1)], bp + pk, box, yok, yocc)
            for k in range(1, len(pk) + 1):
                yv[k - 1] = w[n - 1 + k] & w[n - 1]
                y[k - 1] = np.clip(f[n - 1 + k] - f[n - 1], 0, 1) * yv[k - 1]

    return {"box": np.array(box), "s": s, "sv": sv, "y": y, "yv": yv, "m": m, "mv": mv, "tl": tl, "ta": ta}


def clip_maps(imgs, src_in, meta, src_tgt=None, tools=None, mono=False, mono_tgt=False):
    src_tgt = src_in if src_tgt is None else src_tgt
    fwd, bwd = clip_flows(imgs, src_in["obj"], meta)
    out = {}
    for i in range(len(imgs)):
        a = anchor_maps(src_in, src_tgt, fwd, bwd, i, tools, mono, mono_tgt)
        if a is not None and a["yv"].any():
            out[i] = a
    return out
