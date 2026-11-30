# is a forecast above chance in a way that holds per video? per-video ap minus that video's share of
# positive cells (the ap of a coin flip), exact sign-flip test over the 12 videos
# run: python scripts/vs_chance.py
import json
import os

import numpy as np

from common import RES
from metrics import per_video_ap, sign_flip
from stage2 import K, list_clips, load_model, load_split
from teacher_masks import pick_device
from train_stage2 import predict

RUNS = [("norm", "teacher_mix", "m_norm"), ("norm", "student_dino", "m_norm"), ("norm", "human", "m_norm"),
        ("main", "teacher_mix", "mixmain"), ("main", "student_dino", "mixmain"), ("main", "human", "mixmain"),
        ("direct", "teacher_mix", "m_direct"), ("direct", "human", "m_direct"),
        ("ln", "teacher_mix", "m_ls4"), ("ln", "student_dino", "m_ls4"), ("ln", "human", "m_ls4"),
        ("ln_qpos", "teacher_mix", "m_lq4"), ("ln_qpos", "student_dino", "m_lq4"), ("ln_qpos", "human", "m_lq4"),
        ("ln_direct", "teacher_mix", "m_ld"), ("ln_direct", "student_dino", "m_ld"), ("ln_direct", "human", "m_ld"),
        ("lnraw", "teacher_mix", "m_rs4"), ("lnraw", "student_dino", "m_rs4"), ("lnraw", "human", "m_rs4"),
        ("lnraw_qpos", "teacher_mix", "m_rq4"), ("lnraw_qpos", "student_dino", "m_rq4"), ("lnraw_qpos", "human", "m_rq4"),
        ("lnraw_direct", "teacher_mix", "m_rd"), ("lnraw_direct", "student_dino", "m_rd"), ("lnraw_direct", "human", "m_rd")]


def main():
    dev = pick_device()
    clips = list_clips("human", "wtc", drop_wtc=False)
    res = {}
    for name, inp, prefix in RUNS:
        d = load_split(inp, "wtc", clips)
        vid = np.array(d["clip"])
        pred = np.mean([predict(load_model("%s_s%d" % (prefix, s), dev)[0], d, dev) for s in range(3)], 0)
        out = []
        for k in range(K):
            v = d["yv"][:, k] > 0
            y = d["y"][:, k][v] >= 0.5
            vv = np.broadcast_to(vid[:, None, None], v.shape)[v]
            pv = per_video_ap(pred[:, k][v], y, vv)
            diff = [pv[x] - y[vv == x].mean() for x in sorted(pv)]
            out.append({"k": k + 1, "videos": len(diff), "videos_above": int(sum(x > 0 for x in diff)),
                        "mean_diff": round(float(np.mean(diff)), 4), "sign_flip_p": round(sign_flip(diff), 4)})
        res["%s_on_%s" % (name, inp)] = out
        print(name, inp, [(o["videos_above"], o["videos"], o["sign_flip_p"]) for o in out], flush=True)
    json.dump(res, open(os.path.join(RES, "h2_vs_chance.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
