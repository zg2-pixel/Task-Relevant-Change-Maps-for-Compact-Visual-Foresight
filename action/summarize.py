# collect the teammate's runs and ours on the actionsense slices: mean / range over seeds, plus ap
# per clip (reloads the weights) to count clips where a model beats the grow rule
# run: python action/summarize.py <project dir> <out json>
import itertools
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

proj, out_json = Path(sys.argv[1]), sys.argv[2]
pkg = proj / "teammate_SHURE_1130/SHURE_spread_data_2026-11-30"
runs = proj / "teammate_SHURE_1130/runs"
ours_dir = proj / "code/scripts"
# load our helpers the same way the training run did (it parses argv at import)
sys.argv = ["x", str(pkg / "spread_pipeline"), str(ours_dir), "/tmp/unused"]
g = runpy.run_path(str(runs / "ours_on_spread.py"), run_name="not_main")
rr = runpy.run_path(str(runs / "rules.py"), run_name="not_main")
tf, Net = g["tf"], g["Net"]
HIS_SPLIT = dict(tf.SPLIT)
S04 = {"train": ["S02", "S03", "S05"], "val": ["S00"], "test": ["S04"]}
SETTINGS = [("main_2hz", 2, HIS_SPLIT, pkg / "data/ActionSense/spread_all/results", runs / "main_split/results"),
            ("main_1hz", 1, HIS_SPLIT, pkg / "data/ActionSense/spread_all/results", runs / "main_split/results"),
            ("testS04_2hz", 2, S04, runs / "test_S04/results", runs / "test_S04/results")]


def sign_flip(d):
    # exact two-sided test over clips: mean difference vs every way of flipping the signs
    d = np.asarray(d, float)
    obs = abs(d.mean())
    alls = [abs((d * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=len(d))]
    return float(np.mean([a >= obs - 1e-12 for a in alls]))


def per_clip(pred, d, clips):
    out = {}
    for c in sorted(set(clips)):
        sel = np.array([x == c for x in clips])
        aps = []
        for k in range(3):
            v = d["valid"][sel, k].numpy() > 0
            y = d["y"][sel, k].numpy()[v] > 0
            aps.append(tf.average_precision(pred[sel, k][v], y) if y.any() else None)
        out[c] = aps
    return out


def his_pred(path, d, action):
    m = tf.Forecaster(action=action)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return tf.predict(m, d, action)


def our_pred(path, d, action):
    net = Net(tokens=4, dim=64, tool=True, norm=True, ln=True, action=action)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return g["predict"](net, d, "cpu")


def ap3(pred, d):
    out = []
    for k in range(3):
        v = d["valid"][:, k].numpy() > 0
        out.append(round(tf.average_precision(pred[:, k][v], d["y"][:, k].numpy()[v] > 0), 4))
    return out


def diag(model, files, d):
    # does the model use the past? keep only the current frame / take the input from another slice
    perm = np.random.RandomState(0).permutation(len(d["bare"]))
    out = {"full": [], "no_history": [], "inputs_from_other_slice": []}
    for f in files:
        pt = str(f)[:-5] + ".pt"
        nh, sw = dict(d), dict(d)
        if model == "his":
            fn = lambda dd: his_pred(pt, dd, False)
            x = d["x"].clone()
            x[:, :tf.N_IN - 1] = x[:, tf.N_IN - 1:tf.N_IN]
            nh["x"], sw["x"] = x, d["x"][perm]
        else:
            fn = lambda dd: our_pred(pt, dd, False)
            for k in ("m", "mv", "tl"):
                nh[k] = torch.zeros_like(d[k])
            for k in ("m", "mv", "s", "sv", "tl", "ta"):
                sw[k] = d[k][perm]
        for key, dd in (("full", d), ("no_history", nh), ("inputs_from_other_slice", sw)):
            out[key].append(ap3(fn(dd), d))
    return {k: np.mean(v, 0).round(4).tolist() for k, v in out.items()}


res = {"note": "teammate's train_forecast.py (his model) and our stage 2 model (m_ls4 setup) on his actionsense slices; "
               "same split, targets, loss, 600 steps x 16, threshold from val, scored on his 64x64 pixels",
       "settings": {}}
for name, hz, split, his_dir, our_dir in SETTINGS:
    tf.SPLIT = split
    test, rows = g["load"](hz, split["test"])
    clips = [r["clip"] for r in rows]
    s = {"hz": hz, "split": split, "test_slices": len(rows), "test_clips": len(set(clips)), "models": {}}
    base = None
    for model, folder, prefix, pred_fn in (("his", his_dir, "forecast", his_pred), ("ours", our_dir, "ours", our_pred)):
        for act in ("history", "action"):
            files = [folder / f"{prefix}_{hz}hz_{act}_s{sd}.json" for sd in range(3)]
            if not all(f.exists() for f in files):
                continue
            js = [json.load(open(f)) for f in files]
            ap = np.array([[x["ap"] for x in j["test"]["model"]] for j in js])
            iou = np.array([[x["iou"] for x in j["test"]["model"]] for j in js])
            pcs = [per_clip(pred_fn(str(f)[:-5] + ".pt", test, act == "action"), test, clips) for f in files]
            clip_ap = {c: [float(np.mean([p[c][k] for p in pcs])) if pcs[0][c][k] is not None else None for k in range(3)]
                       for c in pcs[0]}
            s["models"][f"{model}_{act}"] = {"params": js[0]["params"], "ap_mean": ap.mean(0).round(4).tolist(),
                                             "ap_min": ap.min(0).tolist(), "ap_max": ap.max(0).tolist(),
                                             "iou_mean": iou.mean(0).round(4).tolist(), "per_seed_ap": ap.tolist(),
                                             "per_clip_ap": clip_ap}
            if act == "history":
                s["models"][f"{model}_{act}"]["history_check"] = diag(model, files, test)
            if base is None and model == "his":
                base = js[0]["test"]
    if base is None:
        print(name, "skipped, his runs aren't all there yet", flush=True)
        continue
    # rules don't depend on the seed
    s["prevalence"] = [x["prevalence"] for x in base["model"]]
    s["positives"] = [x["positives"] for x in base["model"]]
    s["rules"] = {r: {"ap": [x["ap"] for x in base[r]], "iou": [x["iou"] for x in base[r]]}
                  for r in ("grow_r2", "grow_r4", "grow_r8", "knife_sweep")}
    # rules that rank every pixel (rules.py): slice middle, bread middle, distance to the spread
    s["rules"].update({k: {"ap": v} for k, v in json.load(open(runs / "rules.json"))[name].items() if k not in ("grow_r2", "prevalence")})
    s["rules"]["grow_r2"]["per_clip_ap"] = per_clip(tf.baselines(test)["grow_r2"], test, clips)
    for rname, p in rr["rules"](test).items():
        s["rules"][rname]["per_clip_ap"] = per_clip(p, test, clips)
    prev = {}
    for c in sorted(set(clips)):
        sel = np.array([x == c for x in clips])
        # None when the clip has no scored pixels at that horizon
        prev[c] = [float((test["y"][sel, k].numpy()[test["valid"][sel, k].numpy() > 0] > 0).mean())
                   if (test["valid"][sel, k].numpy() > 0).any() else None for k in range(3)]
    s["per_clip_prevalence"] = prev
    # paired by clip: each model vs the rules, the teammate's vs ours, action vs history
    tests = {}
    pairs = [(m, r) for m in s["models"] for r in ("grow_r2", "near_spread", "bread_center")]
    pairs += [("his_history", "ours_history"), ("his_action", "his_history"), ("ours_action", "ours_history")]
    for a, b in pairs:
        if a not in s["models"] or (b not in s["rules"] and b not in s["models"]):
            continue
        A = s["models"][a]["per_clip_ap"]
        B = s["rules"][b]["per_clip_ap"] if b in s["rules"] else s["models"][b]["per_clip_ap"]
        t = []
        for k in range(3):
            d = [A[c][k] - B[c][k] for c in A if A[c][k] is not None and B[c][k] is not None]
            t.append({"k": k + 1, "clips": len(d), "a_better": int(sum(x > 0 for x in d)),
                      "mean_diff": round(float(np.mean(d)), 4), "sign_flip_p": round(sign_flip(d), 4)})
        tests[f"{a}_vs_{b}"] = t
    s["paired_by_clip"] = tests
    res["settings"][name] = s
    print(name, "done", flush=True)

# our m_ls4 on wtc for reference (h2_ln.json, +1/+2/+3 s, 32x32 cells, 12 videos)
h2 = json.load(open(proj / "task-change-maps/results/h2_ln.json"))
res["ours_on_wtc_m_ls4"] = {inp: {"prevalence": [x["prevalence"] for x in h2[inp]["methods"]["model"]],
                                  "model_ap": [x["ap"] for x in h2[inp]["methods"]["model"]],
                                  "front_rule_ap": [x["ap"] for x in h2[inp]["methods"]["front"]],
                                  "model_vs_front_sign_flip_p": [x["sign_flip_p"] for x in h2[inp]["stats"]["model_vs_best_simple"]]}
                            for inp in ("inputs_human", "inputs_ours")}
json.dump(res, open(out_json, "w"), indent=1)
print("wrote", out_json)
