# leave-one-person-out summary: ap inside each held-out person then averaged, also pooled like
# train_forecast.py and on strict pixels, plus ap per clip and sign-flip tests over clips
# run: python action/lopo_summary.py <spread_pipeline dir> <actions dir> <runs dir> <out json> [--hz 2]
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("acts")
ap.add_argument("runs")
ap.add_argument("out")
ap.add_argument("--hz", type=int, default=2)
ap.add_argument("--data", default="as", choices=["as", "tomato"])
ap.add_argument("--tomato", default=str(Path(__file__).resolve().parents[2] / "extra_data" / "robotool_tomato"))
args = ap.parse_args()
sys.path.insert(0, args.pkg)
import train_forecast as tf

SUBJ = ["S00", "S02", "S03", "S04", "S05"]
PRE = ""
if args.data == "tomato":
    # the tomato clips: two persons (green knife / orange knife), every episode is a clip
    tf.DATA = Path(args.tomato)
    SUBJ = ["T_green", "T_orange"]
    PRE = "tom_"
runs = Path(args.runs)
d, rows = tf.load_split(args.hz, SUBJ)
names = [r["slice"] for r in rows]
clips = np.array([r["clip"] for r in rows])
subj = np.array([r["subject"] for r in rows])
valid = d["valid"].numpy() > 0
y = d["y"].numpy() > 0
bare, spread = d["bare"].numpy(), d["spread"].numpy()
root = tf.DATA / f"slices_{args.hz}hz"
strict = []
for n in names:
    st = np.load(root / n / "seg.npz")["state"][tf.N_IN:]
    st = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_NEAREST) for x in st])
    strict.append(((st == 1) | (st == 2)).all(0))
strict = np.stack(strict)


def ap(pred, sel=None, k=0, strict_only=False):
    # take the selected slices first, the full arrays are big for the 4800 tomato slices
    i = np.arange(len(valid)) if sel is None else np.nonzero(sel)[0]
    v = valid[i, k]
    if strict_only:
        v = v & strict[i]
    yy = y[i, k][v]
    return float(tf.average_precision(pred[i, k][v], yy)) if yy.any() else None


def score(pred):
    r = {"ap": [round(ap(pred, k=k), 4) for k in range(3)],
         "ap_strict": [round(ap(pred, k=k, strict_only=True), 4) for k in range(3)],
         "ap_per_person": {s: [ap(pred, subj == s, k) for k in range(3)] for s in SUBJ},
         "ap_per_clip": {c: [ap(pred, clips == c, k) for k in range(3)] for c in sorted(set(clips))},
         "ap_per_clip_strict": {c: [ap(pred, clips == c, k, True) for k in range(3)] for c in sorted(set(clips))}}
    return r


def sign_flip(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    if len(x) > 16:   # random signs once there are too many clips to list every pattern
        rng = np.random.default_rng(0)
        alls = np.abs((x * rng.choice([1, -1], (20000, len(x)))).mean(1))
        return float((alls >= obs - 1e-12).mean())
    alls = [abs((x * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=len(x))]
    return float(np.mean([a >= obs - 1e-12 for a in alls]))


# rules on the same pixels
yy_, xx_ = np.mgrid[0:64, 0:64].astype(np.float32) + 0.5
rules = {"grow_r2": tf.baselines(d)["grow_r2"]}
near, cen = [], []
for b, s in zip(bare, spread):
    bread = (b + s) > 0
    # no spread yet -> farthest
    near.append(-cv2.distanceTransform((s == 0).astype(np.uint8), cv2.DIST_L2, 5) if s.any() else np.full((64, 64), -128.0, np.float32))
    cy, cx = np.argwhere(bread).mean(0) + 0.5 if bread.any() else (32.0, 32.0)
    cen.append(-np.hypot(yy_ - cy, xx_ - cx))
rules["near_spread"] = np.repeat(np.stack(near)[:, None], 3, 1)
rules["bread_center"] = np.repeat(np.stack(cen)[:, None], 3, 1)
# E3 from the teammate's plan: the knife's swept area so far, on what's still bare
A = np.stack([np.load(Path(args.acts) / f"slices_{args.hz}hz" / f"{n}.npz")["A"].astype(np.float32) for n in names])
sweep = np.maximum.accumulate(A[:, :3], axis=1)
rules["knife_sweep_E3"] = sweep * bare[:, None]
# sweep first, then nearness to the spread to break the ties
rules["knife_sweep_then_near"] = sweep * bare[:, None] + 0.01 * (1 + np.stack(near)[:, None] / 64)

res = {"hz": args.hz, "slices": len(names), "clips": len(set(clips)),
       "note": "ap pools all held-out persons; ap_mean_over_persons scores each person on its own and averages (fair to trained models)",
       "prevalence": [round(float(y[:, k][valid[:, k]].mean()), 4) for k in range(3)],
       "strict_prevalence": [round(float(y[:, k][valid[:, k] & strict].mean()), 4) for k in range(3)],
       "knife_seen_share": round(float((A[:, 5, 0, 0] > 0).mean()), 3),
       "rules": {k: score(v) for k, v in rules.items()}, "models": {}}

# models: <variant>_<hz>hz_test<S>_s<seed>_pred.npz
groups = defaultdict(dict)
for f in sorted(runs.glob(f"{PRE}*_{args.hz}hz_test*_s*_pred.npz")):
    tag = f.name[:-len("_pred.npz")]
    if "_without" in tag:
        continue
    var, rest = tag.split(f"_{args.hz}hz_test")
    test, seed = rest.split("_s")
    groups[var].setdefault(int(seed), {})[test] = f
idx = {n: i for i, n in enumerate(names)}
for var, seeds in sorted(groups.items()):
    full = {s: t for s, t in seeds.items() if len(t) == len(SUBJ)}
    if not full:
        continue
    preds, blanks = [], []
    for s, tests in sorted(full.items()):
        p = np.zeros((len(names), 3, 64, 64), np.float32)
        pb = np.zeros_like(p)
        has_blank = True
        for t, f in tests.items():
            z = np.load(f)
            # read each array once (indexing the npz inside the loop unpacks it every time)
            zs, zp = z["slices"], z["pred"]
            zb = z["pred_blank"] if "pred_blank" in z.files else None
            has_blank &= zb is not None
            for j, n in enumerate(zs):
                p[idx[str(n)]] = zp[j]
                if zb is not None:
                    pb[idx[str(n)]] = zb[j]
        preds.append(p)
        if has_blank:
            blanks.append(pb)
    per_seed = [score(p) for p in preds]
    m = {"seeds": len(preds),
         "ap_mean": np.mean([r["ap"] for r in per_seed], 0).round(4).tolist(),
         "ap_min": np.min([r["ap"] for r in per_seed], 0).round(4).tolist(),
         "ap_max": np.max([r["ap"] for r in per_seed], 0).round(4).tolist(),
         "ap_strict_mean": np.mean([r["ap_strict"] for r in per_seed], 0).round(4).tolist()}
    ens = score(np.mean(preds, 0))
    m["ensemble"] = ens
    # each fold's model has its own score level, so pooling persons is unfair to trained models,
    # ap inside each person then averaged doesn't mix those levels
    pp = {s_: np.mean([[r["ap_per_person"][s_][k] for k in range(3)] for r in per_seed], 0).round(4).tolist() for s_ in SUBJ}
    m["ap_per_person_mean_over_seeds"] = pp
    m["ap_mean_over_persons"] = np.mean([pp[s_] for s_ in SUBJ], 0).round(4).tolist()
    # the same models with the action blanked at test time: does the model use it?
    if blanks:
        m["action_blanked_ap_mean"] = np.mean([score(pb)["ap"] for pb in blanks], 0).round(4).tolist()
    for key, src in (("per_clip_mean_over_seeds", "ap_per_clip"), ("per_clip_strict_mean_over_seeds", "ap_per_clip_strict")):
        m[key] = {c: [float(np.mean([r[src][c][k] for r in per_seed])) if per_seed[0][src][c][k] is not None else None
                      for k in range(3)] for c in per_seed[0][src]}
    res["models"][var] = m

# paired by clip (seed-averaged ap per clip)
def clip_ap(name, strict_only=False):
    if name in res["models"]:
        return res["models"][name]["per_clip_strict_mean_over_seeds" if strict_only else "per_clip_mean_over_seeds"]
    return res["rules"][name]["ap_per_clip_strict" if strict_only else "ap_per_clip"]


pairs = [("hist_act", "hist"), ("hist_act", "near_spread"), ("hist", "near_spread"), ("act", "knife_sweep_E3"),
         ("hist_act", "knife_sweep_E3"), ("hist_rule", "hist"), ("hist_act_rule", "hist_act"), ("hist_act_rule", "hist"),
         ("hist_act_rule", "near_spread"), ("tok_act", "tok"), ("tok", "hist"), ("tok_act", "hist_act"),
         ("hist_act_neg", "hist_act"), ("hist_act_rule_neg", "hist_act_rule"),
         ("cur", "hist"), ("cur_act", "hist_act"),
         ("hist_act_res_rule0", "knife_sweep_then_near"), ("hist_act_res_rule0", "hist"),
         ("hist_act_res", "hist"), ("hist_act_res", "hist_act_res_rule0"), ("hist_act_res", "hist_res"),
         ("hist_res", "hist"), ("hist_res", "hist_res_rule0"), ("cur_act_res", "hist_act_res"),
         ("tok_act_res", "hist_act_res"), ("tok_act_res", "tok_res"), ("tok_res", "tok"), ("tok_act_res", "hist")]
pairs += [("cur_act", "cur"), ("cur_act", "hist"), ("hist_act_res_rule0", "cur"),
          ("cur_plustom", "cur"), ("hist_plustom", "hist"), ("cur_act_plustom", "cur_act"), ("hist_act_plustom", "hist_act"),
          ("cur_act_plustom", "cur"), ("cur_act_plustom", "hist"), ("hist_act_plustom", "hist"), ("hist_act_res_plustom", "hist_act_res"),
          ("cur_act_plustom_long", "cur_act_plustom"), ("hist_act_plustom_long", "hist_act_plustom"), ("cur_act_plustom_long", "cur")]
# tomato runs carry a "tom_" prefix, the rules don't
pairs = [(PRE + a if PRE + a in res["models"] else a, PRE + b if PRE + b in res["models"] else b) for a, b in pairs]
tests, tests_strict = {}, {}
for a, b in pairs:
    if (a not in res["models"] and a not in res["rules"]) or (b not in res["models"] and b not in res["rules"]):
        continue
    for strict_only, store in ((False, tests), (True, tests_strict)):
        A_, B_ = clip_ap(a, strict_only), clip_ap(b, strict_only)
        t = []
        for k in range(3):
            diff = [A_[c][k] - B_[c][k] for c in A_ if A_[c][k] is not None and B_[c][k] is not None]
            t.append({"k": k + 1, "clips": len(diff), "a_better": int(sum(x > 0 for x in diff)),
                      "mean_diff": round(float(np.mean(diff)), 4), "sign_flip_p": round(sign_flip(diff), 4)})
        store[f"{a}_vs_{b}"] = t
res["paired_by_clip"] = tests
res["paired_by_clip_strict"] = tests_strict
for v in res["rules"].values():
    v["ap_mean_over_persons"] = np.mean([[v["ap_per_person"][s_][j] for j in range(3)] for s_ in SUBJ], 0).round(4).tolist()
json.dump(res, open(args.out, "w"), indent=1)
print("prevalence", res["prevalence"], "strict", res["strict_prevalence"], "knife seen", res["knife_seen_share"])
for k, v in res["rules"].items():
    v["ap_mean_over_persons"] = np.mean([[v["ap_per_person"][s_][j] for j in range(3)] for s_ in SUBJ], 0).round(4).tolist()
    print(f"rule {k:22s} ap {v['ap']}  strict {v['ap_strict']}  per-person mean {v['ap_mean_over_persons']}")
for k, v in res["models"].items():
    print(f"model {k:20s} ap {v['ap_mean']} per-person mean {v['ap_mean_over_persons']}  strict {v['ap_strict_mean']}  ens {v['ensemble']['ap']}"
          + (f"  blanked {v['action_blanked_ap_mean']}" if "action_blanked_ap_mean" in v else ""))
for k, v in tests.items():
    print(f"{k:36s}", [(x["a_better"], x["clips"], x["mean_diff"], x["sign_flip_p"]) for x in v])
