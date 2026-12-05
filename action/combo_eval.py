# rule + a trained model, mixed by a small logistic regression per horizon (inputs: the two logits).
# for held-out person p it's only fit on forecasts from runs that never saw p
# run: python action/combo_eval.py <pkg> <actions dir> <runs dir> <out json> [variant, default hist]
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

pkg, acts, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
MODEL = sys.argv[5] if len(sys.argv) > 5 else "hist"
sys.path.insert(0, pkg)
import train_forecast as tf

SUBJ = ["S00", "S02", "S03", "S04", "S05"]
d, rows = tf.load_split(2, SUBJ)
names = [r["slice"] for r in rows]
idx = {n: i for i, n in enumerate(names)}
subj = np.array([r["subject"] for r in rows])
clips = np.array([r["clip"] for r in rows])
valid, y = d["valid"].numpy() > 0, d["y"].numpy() > 0
bare, spread = d["bare"].numpy() > 0, d["spread"].numpy() > 0
A = np.stack([np.load(acts / "slices_2hz" / f"{n}.npz")["A"].astype(np.float32) for n in names])
sweep = np.maximum.accumulate(A[:, :3], 1)
near8 = np.stack([np.exp(-cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5) / 8.0) if s.any() else np.zeros((64, 64))
                  for s in spread]).astype(np.float32)
rule_logit = 4 * sweep + 3 * near8[:, None] - 4          # the starting point of the _res models
root = tf.DATA / "slices_2hz"
strict = []
for n in names:
    st = np.load(root / n / "seg.npz")["state"][tf.N_IN:]
    st = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_NEAREST) for x in st])
    strict.append(((st == 1) | (st == 2)).all(0))
strict = np.stack(strict)


def fill(files):
    acc = np.zeros((len(names), 3, 64, 64), np.float32)
    cnt = np.zeros(len(names))
    for f in files:
        z = np.load(f)
        for n, q in zip(z["slices"], z["pred"]):
            acc[idx[str(n)]] += q
            cnt[idx[str(n)]] += 1
    return acc / np.maximum(cnt, 1)[:, None, None, None], cnt


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(X, Y, l2=1e-3):
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def ap(pred, sel, k, strict_only=False):
    v = valid[:, k] & sel[:, None, None]
    if strict_only:
        v &= strict
    t = y[:, k][v]
    return float(tf.average_precision(pred[:, k][v], t)) if t.any() else None


def sign_flip(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    alls = np.abs((x * rng.choice([1, -1], (20000, len(x)))).mean(1))
    return float((alls >= abs(x.mean()) - 1e-12).mean())


final = np.zeros((len(names), 3, 64, 64), np.float32)
weights = {}
outer_his, _ = fill(sorted(runs.glob(f"lopo/{MODEL}_2hz_test*_s*_pred.npz")))
for p in SUBJ:
    inner, cnt = fill([runs / f"nested/{MODEL}/{MODEL}_2hz_test{q}_s0_without{p}_pred.npz" for q in SUBJ if q != p])
    trn, te = subj != p, subj == p
    assert (cnt[trn] > 0).all()
    for k in range(3):
        m = valid[:, k] & trn[:, None, None]
        # model logit + knife sweep so far (the "near" part is something the model already sees)
        X = np.stack([logit(inner[:, k])[m], sweep[:, k][m]], 1)
        w, b = fit(X, y[:, k][m].astype(np.float32))
        weights[f"{p}_k{k + 1}"] = [round(float(x), 3) for x in w] + [round(b, 3)]
        Xt = np.stack([logit(outer_his[te, k]), sweep[te, k]], -1)
        final[te, k] = 1 / (1 + np.exp(-(Xt @ w + b)))
final *= bare[:, None]
rule = (1 / (1 + np.exp(-rule_logit))) * bare[:, None]
allsel = np.ones(len(names), bool)
pp = lambda pr: {s: [ap(pr, subj == s, k) for k in range(3)] for s in SUBJ}
mean_pp = lambda pr, st=False: np.mean([[ap(pr, subj == s, k, st) or 0 for k in range(3)] for s in SUBJ], 0).round(4).tolist()
res = {"what": f"logistic combination of {MODEL}'s logit and the knife sweep, fit per held-out person on the others",
       "ap_mean_over_persons": mean_pp(final), "ap_strict_mean_over_persons": mean_pp(final, True),
       "model_ap_mean_over_persons": mean_pp(outer_his), "rule_ap_mean_over_persons": mean_pp(rule),
       "ap_per_person": pp(final), "model_ap_per_person": pp(outer_his),
       "ap": [round(ap(final, allsel, k), 4) for k in range(3)], "ap_strict": [round(ap(final, allsel, k, True), 4) for k in range(3)],
       "rule_ap": [round(ap(rule, allsel, k), 4) for k in range(3)], "rule_ap_strict": [round(ap(rule, allsel, k, True), 4) for k in range(3)],
       "his_ap": [round(ap(outer_his, allsel, k), 4) for k in range(3)], "his_ap_strict": [round(ap(outer_his, allsel, k, True), 4) for k in range(3)],
       "weights_model_sweep_bias": weights}
for name, other in (("vs_rule", rule), ("vs_his_model", outer_his)):
    t = []
    for k in range(3):
        diff = [ap(final, clips == c, k) - ap(other, clips == c, k) for c in sorted(set(clips))
                if ap(final, clips == c, k) is not None and ap(other, clips == c, k) is not None]
        t.append({"k": k + 1, "clips": len(diff), "better": int(sum(x > 0 for x in diff)), "mean_diff": round(float(np.mean(diff)), 4),
                  "sign_flip_p": round(sign_flip(diff), 4)})
    res[name] = t
json.dump(res, open(out, "w"), indent=1)
np.savez_compressed(Path(out).with_suffix(".npz"), pred=final.astype(np.float16), slices=np.array(names))
for k, v in res.items():
    if k != "weights_model_sweep_bias":
        print(k, v)
