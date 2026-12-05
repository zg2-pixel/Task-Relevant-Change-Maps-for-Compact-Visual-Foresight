# tiny learned rule: per-pixel logistic regression per horizon, fit on 4 persons, tested on the 5th.
# cues: knife sweep (this step / so far / all 1.5 s), closeness to the spread, bread middle, bread
# edge, knife seen, how much is spread. --model adds that model's held-out forecast (needs --nested)
# run: python action/stack.py <pkg> <actions dir> <lopo dir> <out json> [--model hist --nested <nested dir>]
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("acts")
ap.add_argument("lopo")
ap.add_argument("out")
ap.add_argument("--model", default="")
ap.add_argument("--nested", default="")
ap.add_argument("--no-action", action="store_true", help="drop the knife cues (history-only version)")
args = ap.parse_args()
sys.path.insert(0, args.pkg)
import train_forecast as tf

SUBJ = ["S00", "S02", "S03", "S04", "S05"]
d, rows = tf.load_split(2, SUBJ)
names = [r["slice"] for r in rows]
subj = np.array([r["subject"] for r in rows])
clips = np.array([r["clip"] for r in rows])
valid, y = d["valid"].numpy() > 0, d["y"].numpy() > 0
bare, spread = d["bare"].numpy() > 0, d["spread"].numpy() > 0
A = np.stack([np.load(Path(args.acts) / "slices_2hz" / f"{n}.npz")["A"].astype(np.float32) for n in names])
root = tf.DATA / "slices_2hz"
strict = []
for n in names:
    st = np.load(root / n / "seg.npz")["state"][tf.N_IN:]
    st = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_NEAREST) for x in st])
    strict.append(((st == 1) | (st == 2)).all(0))
strict = np.stack(strict)

# per-pixel cues that don't depend on the horizon
yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) + 0.5
base = []
for b, s in zip(bare, spread):
    bread = b | s
    ds = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5) if s.any() else np.full((64, 64), 99.0, np.float32)
    db = cv2.distanceTransform(bread.astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.argwhere(bread).mean(0) + 0.5 if bread.any() else (32.0, 32.0)
    dc = np.hypot(yy - cy, xx - cx)
    cover = s.sum() / max(bread.sum(), 1)
    base.append(np.stack([np.exp(-ds / 4), np.exp(-ds / 8), np.exp(-ds / 16), np.exp(-dc / 16), 1 - np.exp(-db / 4),
                          np.full((64, 64), cover)]))
base = np.stack(base).astype(np.float32)
flag = A[:, 5:6]
sw_cum = np.maximum.accumulate(A[:, :3], 1)
sw_all = A[:, :3].max(1, keepdims=True)


def model_feat(k):
    # held-out forecast of a trained model (logit), pooled from nested runs when given
    if not args.model:
        return None
    return MODEL_LOGIT[:, k:k + 1]


def feats(k):
    f = [base]
    if not args.no_action:
        f += [sw_cum[:, k:k + 1], A[:, k:k + 1], sw_all, flag, flag * (1 - sw_all)]
    m = model_feat(k)
    if m is not None:
        f.append(m)
    return np.concatenate(f, 1)   # n, c, 64, 64


def fit(X, Y, l2=1e-3):
    X, Y = torch.tensor(X), torch.tensor(Y, dtype=torch.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = ((X - mu) / sd) @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return lambda Z: torch.sigmoid(((torch.tensor(Z) - mu) / sd) @ w.detach() + b.detach()).numpy(), w.detach().numpy() / sd.numpy()


MODEL_LOGIT = None
if args.model:
    # out-of-fold: for test person p, training person q's cue comes from runs that saw neither
    MODEL_LOGIT = {}


def load_preds(folder, pattern):
    out = np.zeros((len(names), 3, 64, 64), np.float32)
    cnt = np.zeros(len(names))
    for f in sorted(Path(folder).glob(pattern)):
        z = np.load(f)
        for n, q in zip(z["slices"], z["pred"]):
            i = names.index(str(n))
            out[i] += q
            cnt[i] += 1
    return out / np.maximum(cnt, 1)[:, None, None, None], cnt


pred = np.zeros((len(names), 3, 64, 64), np.float32)
weights = {}
for p in SUBJ:
    te = subj == p
    trn = ~te
    if args.model:
        # cue for the training persons from nested runs (trained without p and without that person)
        lg = np.zeros((len(names), 3, 64, 64), np.float32)
        for q in SUBJ:
            if q == p:
                continue
            pr, cnt = load_preds(args.nested, f"{args.model}_2hz_test{q}_s*_without{p}_pred.npz")
            sel = subj == q
            assert (cnt[sel] > 0).all(), (p, q)
            lg[sel] = pr[sel]
        pr, cnt = load_preds(args.lopo, f"{args.model}_2hz_test{p}_s*_pred.npz")
        lg[te] = pr[te]
        globals()["MODEL_LOGIT"] = np.log(np.clip(lg, 1e-4, 1 - 1e-4) / (1 - np.clip(lg, 1e-4, 1 - 1e-4)))
    for k in range(3):
        F = feats(k)
        m = valid[:, k] & trn[:, None, None]
        X = F.transpose(0, 2, 3, 1)[m]
        predict, w = fit(X, y[:, k][m].astype(np.float32))
        Xt = F.transpose(0, 2, 3, 1)[te]
        pred[te, k] = predict(Xt.reshape(-1, F.shape[1])).reshape(te.sum(), 64, 64)
        weights[f"{p}_k{k + 1}"] = np.round(w, 3).tolist()
pred *= bare[:, None]


def ap_(pr, sel=None, k=0, strict_only=False):
    v = valid[:, k].copy()
    if strict_only:
        v &= strict
    if sel is not None:
        v &= sel[:, None, None]
    t = y[:, k][v]
    return float(tf.average_precision(pr[:, k][v], t)) if t.any() else None


def per_clip(pr):
    return {c: [ap_(pr, clips == c, k) for k in range(3)] for c in sorted(set(clips))}


def sign_flip(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    rng = np.random.default_rng(0)
    alls = np.abs((x * rng.choice([1, -1], (20000, len(x)))).mean(1))
    return float((alls >= obs - 1e-12).mean())


hist, _ = load_preds(args.lopo, "hist_2hz_test*_s*_pred.npz")   # teammate's model, 3 seeds avg
# same rule as lopo_summary.py: knife sweep first, closeness to what's spread breaks the ties
near = np.stack([-cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5) if s.any() else np.full((64, 64), -128.0, np.float32)
                 for s in spread])[:, None].repeat(3, 1)
rule = sw_cum * bare[:, None] + 0.01 * (1 + near / 64)
res = {"cues": (["near4", "near8", "near16", "center", "edge", "cover"]
                + ([] if args.no_action else ["sweep_so_far", "sweep_this_step", "sweep_all", "knife_seen", "seen_not_swept"])
                + ([args.model] if args.model else [])),
       "ap": [round(ap_(pred, k=k), 4) for k in range(3)], "ap_strict": [round(ap_(pred, k=k, strict_only=True), 4) for k in range(3)],
       "his_model_ensemble_ap": [round(ap_(hist, k=k), 4) for k in range(3)],
       "rule_sweep_then_near_ap": [round(ap_(rule, k=k), 4) for k in range(3)],
       "ap_per_person": {s: [ap_(pred, subj == s, k) for k in range(3)] for s in SUBJ},
       "his_ap_per_person": {s: [ap_(hist, subj == s, k) for k in range(3)] for s in SUBJ},
       "weights": weights}
pc, hc, rc = per_clip(pred), per_clip(hist), per_clip(rule)
for name, other in (("vs_his_model", hc), ("vs_rule", rc)):
    t = []
    for k in range(3):
        diff = [pc[c][k] - other[c][k] for c in pc if pc[c][k] is not None and other[c][k] is not None]
        t.append({"k": k + 1, "clips": len(diff), "better": int(sum(x > 0 for x in diff)), "mean_diff": round(float(np.mean(diff)), 4),
                  "sign_flip_p": round(sign_flip(diff), 4)})
    res[name] = t
res["per_clip"] = pc
json.dump(res, open(args.out, "w"), indent=1)
np.savez_compressed(Path(args.out).with_suffix(".npz"), pred=pred.astype(np.float16), slices=np.array(names))
print("stack ap", res["ap"], "strict", res["ap_strict"])
print("his model (3 seeds avg) ap", res["his_model_ensemble_ap"], " rule sweep-then-near", res["rule_sweep_then_near_ap"])
print("per person", {s: [round(x, 3) if x is not None else None for x in v] for s, v in res["ap_per_person"].items()})
print("vs his model", [(x["better"], x["clips"], x["mean_diff"], x["sign_flip_p"]) for x in res["vs_his_model"]])
print("vs rule", [(x["better"], x["clips"], x["mean_diff"], x["sign_flip_p"]) for x in res["vs_rule"]])
