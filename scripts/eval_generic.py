# h2 ablation: our task change maps vs plain frame differences as the history.
# same windows, state maps and answers, only m differs (see make_generic.py)
# run: python scripts/eval_generic.py --task mixmain_s0+mixmain_s1+mixmain_s2 --plain m_fd_s0+m_fd_s1+m_fd_s2
import argparse
import json
import os

import numpy as np

from common import RES
from eval_h2 import compare, score
from stage2 import list_clips, load_model, load_split
from teacher_masks import pick_device
from train_stage2 import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mixmain_s0+mixmain_s1+mixmain_s2")
    ap.add_argument("--plain", default="m_fd_s0+m_fd_s1+m_fd_s2")
    ap.add_argument("--out", default="h2_generic.json")
    args = ap.parse_args()

    dev = pick_device()
    clips = list_clips("human", "wtc", drop_wtc=False)
    task, plain = args.task.split("+"), args.plain.split("+")
    res = {}
    # history from our teacher vs the same windows with frame diff, then the same with human state maps
    for tag, a, b in [("ours", "teacher_mix", "framediff"), ("human", "human", "framediff_human")]:
        da, db = load_split(a, "wtc", clips), load_split(b, "wtc", clips)
        for k in ["s", "sv", "y", "yv", "mv", "tl"]:
            assert np.array_equal(da[k], db[k]), k
        assert da["clip"] == db["clip"] and da["idx"] == db["idx"]
        vid = np.array(da["clip"])
        pa = [predict(load_model(n, dev)[0], da, dev) for n in task]
        pb = [predict(load_model(n, dev)[0], db, dev) for n in plain]
        res["inputs_" + tag] = {"labels": [a, b], "windows": int(len(vid)),
                                "task_history": score(np.mean(pa, 0), da, vid),
                                "plain_history": score(np.mean(pb, 0), db, vid),
                                "task_per_seed": {n: score(p, da, vid) for n, p in zip(task, pa)},
                                "plain_per_seed": {n: score(p, db, vid) for n, p in zip(plain, pb)},
                                "task_vs_plain": compare(np.mean(pa, 0), np.mean(pb, 0), da, vid)}
        r = res["inputs_" + tag]
        print(tag, "task", [x["ap"] for x in r["task_history"]], "plain", [x["ap"] for x in r["plain_history"]], flush=True)
        print(tag, r["task_vs_plain"], flush=True)
    json.dump(res, open(os.path.join(RES, args.out), "w"), indent=1)


if __name__ == "__main__":
    main()
