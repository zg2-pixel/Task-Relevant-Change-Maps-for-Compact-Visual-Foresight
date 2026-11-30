# metrics for sparse maps: average precision, f1 / iou at a threshold, coverage error
import numpy as np


def average_precision(score, label):
    # area under the precision-recall curve (same as sklearn's average_precision_score)
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    if label.sum() == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    s, l = score[order], label[order]
    tp = np.cumsum(l)
    fp = np.cumsum(~l)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # ties count as one threshold
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = np.r_[0, tp / label.sum()]
    return float(np.sum(np.diff(rec) * prec))


def f1_at(score, label, th):
    pred = np.asarray(score) >= th
    label = np.asarray(label, bool)
    tp = (pred & label).sum()
    fp = (pred & ~label).sum()
    fn = (~pred & label).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return float(f1), float(iou), float(fp / max((~label).sum(), 1))


def best_threshold(score, label):
    # threshold with the best f1 on this data (only use it on held-out data later)
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    order = np.argsort(-score, kind="mergesort")
    s, l = score[order], label[order]
    tp = np.cumsum(l)
    fp = np.cumsum(~l)
    f1 = 2 * tp / (tp + fp + label.sum())
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    j = last[np.argmax(f1[last])]
    return float(s[j])


def lovo(score, label, video):
    # each video gets the best-f1 threshold of the other videos, then add up tp / fp / fn
    tp = fp = fn = 0
    th = {}
    for v in np.unique(video):
        rest = video != v
        if label[rest].sum() == 0:
            continue
        th[v] = best_threshold(score[rest], label[rest])
        pred, lab = score[~rest] >= th[v], label[~rest]
        tp += (pred & lab).sum()
        fp += (pred & ~lab).sum()
        fn += (~pred & lab).sum()
    return {"f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "iou": float(tp / max(tp + fp + fn, 1))}, th


def per_video_ap(score, label, video):
    out = {}
    for v in np.unique(video):
        k = video == v
        if label[k].any():
            out[v] = average_precision(score[k], label[k])
    return out


def boot_ap_diff(sa, sb, label, video, n=10000, seed=0):
    # paired bootstrap over videos: 95% interval of pooled ap(a) - ap(b)
    vids = np.unique(video)
    idx = {v: np.nonzero(video == v)[0] for v in vids}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        sel = np.concatenate([idx[v] for v in rng.choice(vids, len(vids))])
        if label[sel].any():
            d.append(average_precision(sa[sel], label[sel]) - average_precision(sb[sel], label[sel]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def sign_flip(d):
    # exact two-sided sign-flip test on per-video differences
    d = np.asarray(d, np.float64)
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    stats = np.abs((signs * d).mean(1))
    return float((stats >= abs(d.mean()) - 1e-12).mean())


def coverage_mae(pred, y, valid):
    # per sample: |predicted share of valid cells that change - true share|, then mean
    out = []
    for p, t, v in zip(pred, y, valid):
        if v.sum():
            out.append(abs(p[v].mean() - t[v].mean()))
    return float(np.mean(out)) if out else None
