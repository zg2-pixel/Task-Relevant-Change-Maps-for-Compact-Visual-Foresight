# time every piece of the online pipeline for one new frame (batch 1, warm up first, median and p90).
# online = object box (grounding dino + sam 2) + student + line up with the last frame + maps + stage 2.
# the teacher parts (clearclip, clipseg) are offline but timed too so we can say what the student saves
# run: python scripts/latency_full.py --model main_s0
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from clip_states import ClipStates
from common import RES, crop_box, dis_flow, fit_motion, gray, hybrid_flow, load_clip, square_box
from maps import anchor_maps, clip_flows, human_source
from stage2 import load_model
from student_feats import S, Backbone
from teacher_masks import DINO, SAM, find_object, pick_device
from teacher_states import SegStates, seg_texts
from train_student import Head


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def bench(fn, dev, warm=5, runs=30):
    for _ in range(warm):
        fn()
    sync(dev)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="main_s0")
    ap.add_argument("--clip", default="7JGtGuFq_Io_st315.0_dur40.0")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = pick_device()
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
    models = (AutoProcessor.from_pretrained(DINO), AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(dev).eval(),
              Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM).to(dev).eval())
    meta, imgs, masks = load_clip("wtc", args.clip)
    img, img0 = imgs[4], imgs[3]
    obj = masks[4] > 0
    box = square_box(obj)
    crop = crop_box(img[..., ::-1].copy(), box, S, cv2.INTER_AREA)
    out = {}
    out["object_box_gdino_sam2"] = bench(lambda: find_object(img, "cake", models, dev, 0.35, 0.25), dev, 3, 15)
    bb = Backbone("dino", dev)
    head = Head().to(dev).eval()
    out["student_dinov2_plus_head"] = bench(lambda: head(bb([crop]).float()), dev)
    out["student_head_only"] = bench(lambda: head(torch.zeros(1, 32, 32, 768, device=dev)), dev)

    def align():
        f = dis_flow(gray(img), gray(img0))
        return hybrid_flow(f, fit_motion(f, obj), 6.0)
    out["line_up_frames_cpu"] = bench(align, "cpu", 2, 15)
    src = human_source(masks)
    fwd, bwd = clip_flows(imgs[:8], src["obj"][:8], meta)
    out["build_maps_cpu"] = bench(lambda: anchor_maps(src, src, fwd, bwd, 4), "cpu", 2, 15)
    net, cfg = load_model(args.model, dev)
    z = lambda *s: torch.zeros(*s, device=dev)
    out["stage2"] = bench(lambda: net(z(1, 4, 32, 32), z(1, 4, 32, 32), z(1, 32, 32), z(1, 32, 32),
                                      torch.zeros(1, dtype=torch.long, device=dev), z(1, 4, 32, 32), z(1, 3, 32, 32)), dev)
    # offline teacher parts
    cs = ClipStates(dev, "desc")
    out["teacher_clearclip_9_windows"] = bench(lambda: cs.dense_feats_sw(crop), dev, 2, 10)
    seg = SegStates(dev)
    texts = seg_texts({"material": "cream", "appearance": "white"}, "cake")
    out["teacher_clipseg_4_prompts"] = bench(lambda: seg.probs(crop, texts), dev, 2, 10)
    online = ["object_box_gdino_sam2", "student_dinov2_plus_head", "line_up_frames_cpu", "build_maps_cpu", "stage2"]
    out["online_total_median_ms"] = round(sum(out[k]["median_ms"] for k in online), 1)
    out["incremental_median_ms"] = round(out["student_head_only"]["median_ms"] + out["stage2"]["median_ms"], 2)
    out["note"] = "apple m4 max, mps, batch 1; qwen3-vl names the material once per clip (~1 s, offline)"
    out["stage2_params"] = int(sum(p.numel() for p in net.parameters()))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(RES, "latency_full.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
