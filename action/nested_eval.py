# nested pick: for held-out person p, choose the setting by mean per-person ap of the other 4
# (runs that never saw p), then score p. settings: rule only / bce + dice / plain bce / fitted rule
# run: python action/nested_eval.py <pkg> <runs dir> <out json>
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

pkg, runs, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, pkg)
import train_forecast as tf

SUBJ = ["S00", "S02", "S03", "S04", "S05"]
d, rows = tf.load_split(2, SUBJ)
names = [r["slice"] for r in rows]
idx = {n: i for i, n in enumerate(names)}
subj = np.array([r["subject"] for r in rows])
clips = np.array([r["clip"] for r in rows])
valid, y = d["valid"].numpy() > 0, d["y"].numpy() > 0
root = tf.DATA / "slices_2hz"
strict = []
for n in names:
    st = np.load(root / n / "seg.npz")["state"][tf.N_IN:]
    st = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_NEAREST) for x in st])
    strict.append(((st == 1) | (st == 2)).all(0))
strict = np.stack(strict)


def ap(pred, sel, k, strict_only=False):
    v = valid[:, k] & sel[:, None, None]
    if strict_only:
        v &= strict
    t = y[:, k][v]
    return float(tf.average_precision(pred[:, k][v], t)) if t.any() else None


def fill(files):
    # average the given prediction files into one array over all slices (missing slices stay nan)
    p = np.full((len(names), 3, 64, 64), np.nan, np.float32)
    acc = np.zeros((len(names), 3, 64, 64), np.float32)
    cnt = np.zeros(len(names))
    for f in files:
        z = np.load(f)
        for n, q in zip(z["slices"], z["pred"]):
            acc[idx[str(n)]] += q
            cnt[idx[str(n)]] += 1
    ok = cnt > 0
    p[ok] = acc[ok] / cnt[ok][:, None, None, None]
    return p


# where each setting's runs are: (inner name pattern, outer name pattern)
def settings(variant):
    base = "hist_act_res" if "act" in variant else "hist_res"
    return {"rule0": (f"nested/rule0/{variant}_rule0_2hz_test{{q}}_s0_without{{p}}_pred.npz", f"lopo/{base}_rule0_2hz_test{{p}}_s0_pred.npz"),
            "his": (f"nested/his/{variant}_neg_his_2hz_test{{q}}_s0_without{{p}}_pred.npz", f"lopo/{variant}_neg_2hz_test{{p}}_s*_pred.npz"),
            "bce": (f"nested/bce/{variant}_neg_bce_2hz_test{{q}}_s0_without{{p}}_pred.npz", f"lopo/{variant}_neg_bce_2hz_test{{p}}_s*_pred.npz"),
            "fit": (f"nested/fit/{variant}_neg_fit_2hz_test{{q}}_s0_without{{p}}_pred.npz", f"lopo/{variant}_neg_fit_2hz_test{{p}}_s*_pred.npz")}


def sign_flip(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    rng = np.random.default_rng(0)
    alls = np.abs((x * rng.choice([1, -1], (20000, len(x)))).mean(1))
    return float((alls >= obs - 1e-12).mean())


res = {}
hist = fill(sorted(runs.glob("lopo/hist_2hz_test*_s*_pred.npz")))   # teammate's model, 3 seeds avg
for variant in ["hist_act_res", "hist_res", "tok_act_res"]:
    S = settings(variant)
    chosen, inner = {}, {}
    final = np.full((len(names), 3, 64, 64), np.nan, np.float32)
    for p in SUBJ:
        scores = {}
        for c, (pin, _) in S.items():
            files = [runs / pin.format(p=p, q=q) for q in SUBJ if q != p]
            if not all(f.exists() for f in files):
                continue
            pr = fill(files)
            per = [np.mean([x for x in (ap(pr, subj == q, k) for k in range(3)) if x is not None]) for q in SUBJ if q != p]
            scores[c] = float(np.mean(per))
        if not scores:
            continue
        best = max(scores, key=scores.get)
        chosen[p], inner[p] = best, {c: round(v, 4) for c, v in scores.items()}
        outer = sorted(runs.glob(S[best][1].format(p=p)))
        if not outer:
            continue
        pr = fill(outer)
        final[subj == p] = pr[subj == p]
    if np.isnan(final).any():
        res[variant] = {"chosen": chosen, "inner_scores": inner, "note": "not all outer runs are there yet"}
        continue
    allsel = np.ones(len(names), bool)
    pp = {s: [ap(final, subj == s, k) for k in range(3)] for s in SUBJ}
    r = {"chosen": chosen, "inner_scores": inner,
         "ap_mean_over_persons": np.mean([pp[s] for s in SUBJ], 0).round(4).tolist(),
         "ap_strict_mean_over_persons": np.mean([[ap(final, subj == s, k, True) or 0 for k in range(3)] for s in SUBJ], 0).round(4).tolist(),
         "ap_pooled": [round(ap(final, allsel, k), 4) for k in range(3)],
         "ap_per_person": pp}
    for name, other in (("vs_his_model", hist),):
        t = []
        for k in range(3):
            diff = []
            for c in sorted(set(clips)):
                a, b = ap(final, clips == c, k), ap(other, clips == c, k)
                if a is not None and b is not None:
                    diff.append(a - b)
            t.append({"k": k + 1, "clips": len(diff), "better": int(sum(x > 0 for x in diff)),
                      "mean_diff": round(float(np.mean(diff)), 4), "sign_flip_p": round(sign_flip(diff), 4)})
        r[name] = t
    res[variant] = r
    np.savez_compressed(Path(out).with_name(f"nested_{variant}_pred.npz"), pred=final.astype(np.float16), slices=np.array(names))
for name, pat in (("his_model", "lopo/hist_2hz_test*_s*_pred.npz"), ("his_model_current_frame_only", "lopo/cur_2hz_test*_s*_pred.npz"),
                  ("rule_knife_plus_near", "lopo/hist_act_res_rule0_2hz_test*_s0_pred.npz")):
    pr = fill(sorted(runs.glob(pat)))
    res[name] = {"ap_mean_over_persons": np.mean([[ap(pr, subj == s, k) for k in range(3)] for s in SUBJ], 0).round(4).tolist(),
                 "ap_strict_mean_over_persons": np.mean([[ap(pr, subj == s, k, True) or 0 for k in range(3)] for s in SUBJ], 0).round(4).tolist(),
                 "ap_per_person": {s: [ap(pr, subj == s, k) for k in range(3)] for s in SUBJ}}
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    print(k, json.dumps(v)[:600])
