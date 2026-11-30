# h1: do the change maps light up where coating was really added in the last second?
# run: python scripts/eval_h1.py
import json
import os

import cv2
import numpy as np
import torch

from clip_states import ClipStates
from common import DATA, RES, crop_box, dis_flow, gray, grid_frac, load_clip, wtc_clips
from maps import chain, clip_flows
from metrics import average_precision, boot_ap_diff, lovo, per_video_ap, sign_flip
from teacher_masks import pick_device
from teacher_states import SegStates, seg_texts

OURS, BASE = "mix_state_diff", "frame_diff"
MOVE = 2.0  # px at 480 wide, same "it moved" line we used for the no-coating pairs before
# imagenet-c severities 1 / 3 / 5
PERTURB = {"bright1": ("b", 0.1), "bright3": ("b", 0.3), "bright5": ("b", 0.5),
           "contrast1": ("c", 0.4), "contrast3": ("c", 0.2), "contrast5": ("c", 0.05)}


def perturb(img, kind, c):
    if kind == "b":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] + 255 * c, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    x = img.astype(np.float32)
    m = x.mean((0, 1), keepdims=True)
    return np.clip((x - m) * c + m, 0, 255).astype(np.uint8)


def cell_mean(x, obj, box):
    # average of x over the object pixels in each cell
    return grid_frac(x * obj, box) / np.maximum(grid_frac(obj, box), 1e-6)


def to_frame(m, box, shape):
    # a map that lives on the square box -> full frame
    big = cv2.resize(m, (box[2] - box[0], box[3] - box[1]), interpolation=cv2.INTER_LINEAR)
    full = np.zeros(shape, np.float32)
    x0, y0, x1, y1 = box
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0])
    full[ya:yb, xa:xb] = big[ya - y0:yb - y0, xa - x0:xb - x0]
    return full


def scores(cs, seg, texts, name, img0, img1, p, obj, box):
    # one number per cell for every method, frame t -> t+1
    out = {}
    moved = cv2.remap(img1, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out["frame_diff"] = cell_mean(np.abs(moved.astype(np.float32) - img0).max(-1) / 255, obj, box)
    out["frame_diff_raw"] = cell_mean(np.abs(img1.astype(np.float32) - img0).max(-1) / 255, obj, box)
    g0, g1 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None)
    out["flow_mag"] = cell_mean(np.hypot(fl[..., 0], fl[..., 1]), obj, box)
    # same clip features as the teacher (clearclip, sliding windows)
    c0 = crop_box(img0[..., ::-1].copy(), box, 448, cv2.INTER_AREA)
    c1 = crop_box(moved[..., ::-1].copy(), box, 448, cv2.INTER_AREA)
    f0, f1 = cs.dense_feats_sw(c0), cs.dense_feats_sw(c1)
    maps = {"feat_diff": 1 - (f0 * f1).sum(-1),
            "clip_task_dir": ((f1 - f0) @ cs.direction(name)).clamp(min=0),
            "clip_state_diff": (cs.probs(f1, name) - cs.probs(f0, name)).clamp(min=0)}
    for k, m in maps.items():
        out[k] = cell_mean(to_frame(m.cpu().numpy(), box, obj.shape), obj, box)
    # the teacher we picked: clearclip prob and named clipseg prob averaged, then how much it went up
    pc0, pc1 = [to_frame(cs.probs(f, name).cpu().numpy(), box, obj.shape) for f in (f0, f1)]
    ps0, ps1 = [to_frame(seg.probs(c, texts), box, obj.shape) for c in (c0, c1)]
    out["mix_state_diff"] = cell_mean(np.clip((pc1 + ps1) / 2 - (pc0 + ps0) / 2, 0, 1), obj, box)
    return out


def motion_tags(img0, img1, m0, m1, tools, i, box):
    # is the camera moving (background flow) and is a tool / hand moving over the object?
    t0 = tools["tool"][i] | tools["hand"][i]
    t1 = tools["tool"][i + 1] | tools["hand"][i + 1]
    fl = dis_flow(gray(img0), gray(img1))
    mag = np.hypot(fl[..., 0], fl[..., 1])
    bg = ~((m0 > 0) | (m1 > 0) | t0 | t1)
    cam = float(np.median(mag[bg])) if bg.sum() > 1000 else float("nan")
    inbox = np.zeros(m0.shape, bool)
    x0, y0, x1, y1 = box
    inbox[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    over = ((t0 | t1) & inbox).sum() / max(inbox.sum(), 1)
    moving = bool((t0 & inbox).any() and np.median(mag[t0 & inbox]) > MOVE)
    # a tool that shows up or leaves inside the box also counts as moving
    moving |= bool((t0 & inbox).sum() * 2 < (t1 & inbox).sum() or (t1 & inbox).sum() * 2 < (t0 & inbox).sum())
    return cam, bool(over >= 0.01 and moving)


def main():
    torch.set_grad_enabled(False)
    dev = pick_device()
    cs = ClipStates(dev, "desc")
    seg = SegStates(dev)
    names = json.load(open(os.path.join(RES, "materials_wtc.json")))
    rows, light = [], {k: [] for k in PERTURB}
    for osc, clip in wtc_clips():
        name = osc.split("_")[1]
        texts = seg_texts((names.get(clip) or {}).get("roles"), name)
        tools = np.load(os.path.join(DATA, "teacher", "wtc", clip, "tools.npz"))
        meta, imgs, masks = load_clip("wtc", clip)
        lab = np.load(os.path.join(DATA, "labels", "human", "wtc", clip + ".npz"))
        fwd, bwd = clip_flows(imgs, [m > 0 for m in masks], meta)
        for a, i in enumerate(lab["idx"]):
            if not lab["yv"][a, 0].any():
                continue
            box = tuple(int(v) for v in lab["box"][a])
            p = chain(fwd, bwd, i, 1, masks[i].shape)
            obj = (masks[i] > 0).astype(np.float32)
            y, v = lab["y"][a, 0], lab["yv"][a, 0]
            # nothing new got coated here, so use it to count false alarms
            cf = lambda m: (m == 2).sum() / max((m > 0).sum(), 1)
            neg = bool((y[v] < 0.5).all() and cf(masks[i + 1]) - cf(masks[i]) <= 0.02)
            sc = scores(cs, seg, texts, name, imgs[i], imgs[i + 1], p, obj, box)
            cam, tool = motion_tags(imgs[i], imgs[i + 1], masks[i], masks[i + 1], tools, i, box)
            rows.append({"clip": clip, "i": int(i), "pos": y[v] >= 0.5, "neg": neg, "cam": cam, "tool": tool,
                         **{k: s[v] for k, s in sc.items()}})
            if neg:
                for pk, (kind, c) in PERTURB.items():
                    sp = scores(cs, seg, texts, name, imgs[i], perturb(imgs[i + 1], kind, c), p, obj, box)
                    light[pk].append({"clip": clip, **{k: s[v] for k, s in sp.items()}})
        print(clip, len(rows), flush=True)

    methods = [k for k in rows[0] if k not in ("clip", "i", "pos", "neg", "cam", "tool")]
    vid = np.concatenate([[r["clip"]] * len(r["pos"]) for r in rows])
    lab = np.concatenate([r["pos"] for r in rows])
    neg = np.concatenate([[r["neg"]] * len(r["pos"]) for r in rows])
    res = {"cells": int(len(lab)), "pos": int(lab.sum()), "prevalence": round(float(lab.mean()), 4),
           "neg_pairs": int(sum(r["neg"] for r in rows)), "neg_cells": int(neg.sum()), "methods": {}}
    # the no-coating pairs, split by what is moving (camera: background flow > 2 px)
    camm = np.concatenate([[r["cam"] > MOVE] * len(r["pos"]) for r in rows])
    toolm = np.concatenate([[r["tool"]] * len(r["pos"]) for r in rows])
    subsets = {"still": neg & ~camm & ~toolm, "camera_moving": neg & camm, "tool_moving": neg & ~camm & toolm}
    res["neg_subsets"] = {k: {"pairs": int(sum(r["neg"] and ((r["cam"] > MOVE) if k == "camera_moving" else
                                                         (r["cam"] <= MOVE and r["tool"] == (k == "tool_moving")))
                                               for r in rows)), "cells": int(m.sum())} for k, m in subsets.items()}
    per_vid = {}
    for m in methods:
        s = np.concatenate([r[m] for r in rows])
        pv = per_video_ap(s, lab, vid)
        per_vid[m] = pv
        f, th = lovo(s, lab, vid)
        out = {"ap": round(average_precision(s, lab), 4), "ap_per_video_mean": round(float(np.mean(list(pv.values()))), 4),
               "videos_with_pos": len(pv), "f1_lovo": round(f["f1"], 4), "iou_lovo": round(f["iou"], 4)}
        # false alarms = cells above the threshold in the no-change pairs
        thr = np.array([th.get(v, np.inf) for v in vid])
        out["fpr_no_change"] = round(float((s[neg] >= thr[neg]).mean()), 4)
        for k, msk in subsets.items():
            out["fpr_" + k] = round(float((s[msk] >= thr[msk]).mean()), 4) if msk.any() else None
        for pk, lst in light.items():
            sl = np.concatenate([r[m] for r in lst])
            tl = np.concatenate([[th.get(r["clip"], np.inf)] * len(r[m]) for r in lst])
            out["fpr_" + pk] = round(float((sl >= tl).mean()), 4)
        res["methods"][m] = out
        print(m, out, flush=True)

    # is ours really better than the best simple baseline? paired over videos
    s_o = np.concatenate([r[OURS] for r in rows])
    s_b = np.concatenate([r[BASE] for r in rows])
    common_v = sorted(set(per_vid[OURS]) & set(per_vid[BASE]))
    d = [per_vid[OURS][v] - per_vid[BASE][v] for v in common_v]
    res["ours_vs_base"] = {"ours": OURS, "base": BASE, "ap_diff": round(average_precision(s_o, lab) - average_precision(s_b, lab), 4),
                           "ap_diff_95ci_video_bootstrap": [round(x, 4) for x in boot_ap_diff(s_o, s_b, lab, vid, n=2000)],
                           "per_video_ap_diff_mean": round(float(np.mean(d)), 4), "sign_flip_p": round(sign_flip(d), 4),
                           "videos": len(d)}
    res["per_video_ap"] = {m: {v: round(a, 4) for v, a in pv.items()} for m, pv in per_vid.items()}
    print(res["ours_vs_base"])
    json.dump(res, open(os.path.join(RES, "h1.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
