# build the 32x32 maps for every frame of every clip, from human masks or the teacher
# run: python scripts/make_labels.py --src human
import argparse
import glob
import json
import os

import numpy as np

from common import DATA, FRAMES, RES, load_clip
from maps import clip_maps, human_source

KEYS = ["box", "s", "sv", "y", "yv", "m", "mv", "tl", "ta"]


MARGIN = 0.731  # sigmoid(100 * 0.01): spoc's state margin of 0.01 on clip cosine scores


def teacher_source(dset, clip, states="states.npz", hard=False):
    # soft: change = how much clip's coated prob went up at the same spot
    # hard: spoc's margin labels (way too biased on wtc, kept to compare)
    d = os.path.join(DATA, "teacher", dset, clip)
    if not os.path.exists(os.path.join(d, states)):
        return None
    obj = np.load(os.path.join(d, "masks.npz"), allow_pickle=True)["masks"]
    p = np.load(os.path.join(d, states))["p"].astype(np.float32) / 255
    if not hard:
        return {"p": list(p), "obj": list(obj), "known": list(obj)}
    coated = [(q >= MARGIN) & o for q, o in zip(p, obj)]
    sure = [((q >= MARGIN) | (q <= 1 - MARGIN)) & o for q, o in zip(p, obj)]
    return {"p": [c.astype(np.float32) for c in coated], "obj": list(obj), "known": sure, "order": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["human", "teacher"], default="human")
    ap.add_argument("--dset", default=None, help="default: wtc for human, htc for teacher")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--self", action="store_true", help="teacher on wtc: answers from the teacher too")
    ap.add_argument("--hard", action="store_true", help="teacher: margin labels instead of soft probs")
    ap.add_argument("--states", default="states.npz", help="teacher: which saved state maps to use")
    ap.add_argument("--tgt-states", default="", help="htc: take the answers from these state maps instead (e.g. student inputs, teacher answers)")
    ap.add_argument("--name", default="", help="name of the label set (default made from the options)")
    ap.add_argument("--mono", action="store_true", help="teacher: coating only goes up, fit each cell over time (spoc's causal ordering)")
    args = ap.parse_args()
    dset = args.dset or ("wtc" if args.src == "human" else "htc")

    name = args.src + ("_self" if args.self else "") + ("_hard" if args.hard else "")
    if args.states != "states.npz":
        name += "_" + args.states[len("states_"):-len(".npz")]
    name = args.name or name
    out_dir = os.path.join(DATA, "labels", name, dset)
    os.makedirs(out_dir, exist_ok=True)
    clips = sorted(os.path.basename(d) for d in glob.glob(os.path.join(FRAMES, dset, "*")))
    if args.limit:
        clips = clips[:args.limit]

    summary = {}
    for clip in clips:
        meta, imgs, masks = load_clip(dset, clip)
        if args.src == "human":
            src, tgt = human_source(masks), None
        else:
            src = teacher_source(dset, clip, args.states, hard=args.hard)
            if src is None:
                continue
            # on wtc the answers still come from the human masks
            tgt = human_source(masks) if masks is not None and not args.self else None
            if tgt is None and args.tgt_states:
                tgt = teacher_source(dset, clip, args.tgt_states, hard=args.hard)
        # tool / hand masks from teacher_tools.py (inputs only, never answers)
        tp = os.path.join(DATA, "teacher", dset, clip, "tools.npz")
        tools = None
        if os.path.exists(tp):
            t = np.load(tp)
            tools = list(t["tool"] | t["hand"])
        # human answers on wtc stay as they are, only the teacher's own maps get ordered
        mono = args.mono and args.src == "teacher"
        maps = clip_maps(imgs, src, meta, tgt, tools, mono=mono, mono_tgt=mono and tgt is None)
        if not maps:
            continue
        idx = sorted(maps)
        np.savez_compressed(os.path.join(out_dir, clip + ".npz"), idx=np.array(idx),
                            **{k: np.stack([maps[i][k] for i in idx]) for k in KEYS})
        y, yv = np.stack([maps[i]["y"] for i in idx]), np.stack([maps[i]["yv"] for i in idx])
        summary[clip] = {"osc": meta["osc"], "anchors": len(idx),
                         "valid_cells_k1": int(yv[:, 0].sum()), "pos_cells_k1": int(((y[:, 0] >= 0.5) & yv[:, 0]).sum()),
                         "valid_cells_k3": int(yv[:, 2].sum()), "pos_cells_k3": int(((y[:, 2] >= 0.5) & yv[:, 2]).sum())}
        print(clip, summary[clip], flush=True)

    tot = {k: sum(v[k] for v in summary.values()) for k in ["anchors", "valid_cells_k1", "pos_cells_k1", "valid_cells_k3", "pos_cells_k3"]}
    tot["clips"] = len(summary)
    print(tot)
    json.dump({"total": tot, "clips": summary}, open(os.path.join(RES, "labels_%s_%s.json" % (name, dset)), "w"), indent=1)


if __name__ == "__main__":
    main()
