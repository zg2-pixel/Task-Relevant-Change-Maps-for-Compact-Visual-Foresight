# pick teacher settings on htc eval (not wtc): "done" frames should look more coated than "start" frames
# run: python scripts/check_teacher_val.py --files states.npz
import argparse
import csv
import json
import os

import numpy as np

from common import DATA, FRAMES, RES, ROOT
from metrics import average_precision

MARGIN = 0.731  # p for a cos margin of 0.01 (spoc's delta): sigmoid(100 * 0.01)


def segs(row, key):
    return json.loads(row[key]) if row.get(key) else []


def auroc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def kendall(x, y):
    # plain kendall tau, fine for a few dozen points
    x, y = np.asarray(x), np.asarray(y)
    s, n = 0.0, 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            a, b = np.sign(x[j] - x[i]), np.sign(y[j] - y[i])
            if a != 0:
                s += a * b
                n += 1
    return s / n if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="states.npz")
    args = ap.parse_args()

    rows = {r["video_name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "lists", "htc_coating_eval.csv")))}
    res = {}
    for f in args.files.split(","):
        scores, labels, per_clip, per_clip_soft, taus = [], [], [], [], []
        for clip, r in rows.items():
            d = os.path.join(DATA, "teacher", "htc", clip)
            if not os.path.exists(os.path.join(d, f)):
                continue
            meta = json.load(open(os.path.join(FRAMES, "htc", clip, "meta.json")))
            if meta["in_wtc"]:
                continue
            masks = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
            p = np.load(os.path.join(d, f))["p"].astype(np.float32) / 255
            cs, cl, soft = [], [], []
            # spoc-style progress check: while coating is going on, the coated share should go up
            tt, lv = [], []
            for i, t in enumerate(meta["times"]):
                if any(a <= t <= b for a, b in segs(r, "transitioning_state")) and masks[i].sum() >= 200:
                    tt.append(t)
                    lv.append(float(p[i][masks[i]].mean()))
            if len(tt) >= 4:
                tau = kendall(tt, lv)
                if tau is not None:
                    taus.append(tau)
            for i, t in enumerate(meta["times"]):
                lab = None
                if any(a <= t <= b for a, b in segs(r, "initial_state")):
                    lab = False
                if any(a <= t <= b for a, b in segs(r, "end_state")):
                    lab = True
                if lab is None or masks[i].sum() < 200:
                    continue
                q = p[i][masks[i]]
                sure = (q >= MARGIN) | (q <= 1 - MARGIN)
                # share of the confident object pixels that look coated
                cs.append(float((q[sure] >= MARGIN).mean()) if sure.any() else 0.5)
                soft.append(float(q.mean()))
                cl.append(lab)
            scores += cs
            labels += cl
            a = auroc(np.array(cs), np.array(cl, bool))
            if a is not None:
                per_clip.append(a)
                per_clip_soft.append(auroc(np.array(soft), np.array(cl, bool)))
        s, l = np.array(scores), np.array(labels, bool)
        res[f] = {"frames": int(len(s)), "end_rate": round(float(l.mean()), 3),
                  "ap_end": round(average_precision(s, l), 3), "auroc_pooled": round(auroc(s, l), 3),
                  "auroc_per_clip_mean": round(float(np.mean(per_clip)), 3),
                  "auroc_per_clip_mean_soft": round(float(np.mean(per_clip_soft)), 3), "clips_with_both": len(per_clip),
                  "kendall_tau_transitioning_mean": round(float(np.mean(taus)), 3), "clips_with_transition": len(taus)}
        print(f, res[f])
    path = os.path.join(RES, "check_teacher_val.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
