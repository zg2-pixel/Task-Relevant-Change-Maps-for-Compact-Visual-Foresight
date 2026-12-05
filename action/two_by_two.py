# knife x tomato 2x2 on actionsense, read from the two lopo summaries (no training)
# cur, cur_plustom from the first summary, cur_act, cur_act_plustom from the second
# (--knife-in runs: all four are in one summary, just pass it twice)
# paired test: seed-averaged ap per clip, sign flip like lopo_summary.py
# run: python action/two_by_two.py <summary json> <summary json> <out json>
import itertools
import json
import sys

import numpy as np

lopo, dense = (json.load(open(f)) for f in sys.argv[1:3])
models = {"cur": lopo["models"]["cur"], "cur_plustom": lopo["models"]["cur_plustom"],
          "cur_act": dense["models"]["cur_act"], "cur_act_plustom": dense["models"]["cur_act_plustom"]}


def sign_flip(x):
    x = np.asarray(x, float)
    obs = abs(x.mean())
    if len(x) > 16:
        rng = np.random.default_rng(0)
        alls = np.abs((x * rng.choice([1, -1], (20000, len(x)))).mean(1))
        return float((alls >= obs - 1e-12).mean())
    alls = [abs((x * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=len(x))]
    return float(np.mean([a >= obs - 1e-12 for a in alls]))


res = {"ap_mean_over_persons": {k: m["ap_mean_over_persons"] for k, m in models.items()},
       "paired_by_clip": {}, "paired_by_clip_strict": {}}
pairs = [("cur_act", "cur", "knife, no tomato"), ("cur_act_plustom", "cur_plustom", "knife, with tomato"),
         ("cur_plustom", "cur", "tomato, no knife"), ("cur_act_plustom", "cur_act", "tomato, with knife"),
         ("cur_act_plustom", "cur", "both")]
for key, store in (("per_clip_mean_over_seeds", "paired_by_clip"), ("per_clip_strict_mean_over_seeds", "paired_by_clip_strict")):
    for a, b, what in pairs:
        A, B = models[a][key], models[b][key]
        assert set(A) == set(B)
        t = []
        for k in range(3):
            diff = [A[c][k] - B[c][k] for c in A if A[c][k] is not None and B[c][k] is not None]
            t.append({"k": k + 1, "clips": len(diff), "a_better": int(sum(x > 0 for x in diff)),
                      "mean_diff": round(float(np.mean(diff)), 4), "sign_flip_p": round(sign_flip(diff), 4)})
        res[store][f"{a}_vs_{b}"] = {"adds": what, "tests": t}
json.dump(res, open(sys.argv[3], "w"), indent=1)
for k, v in res["ap_mean_over_persons"].items():
    print(f"{k:16s} {v}")
for k, v in res["paired_by_clip"].items():
    print(f"{k:32s} {v['adds']:20s}", [(x["a_better"], x["clips"], x["sign_flip_p"]) for x in v["tests"]])
