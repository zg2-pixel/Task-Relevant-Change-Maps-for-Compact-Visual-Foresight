# features for the student (frozen backbone + linear head): patch tokens on the object's square crop,
# plus what the teacher says for each patch. clip vit-b/16 or dinov2 vit-b/14, both at 448
# run: python scripts/student_feats.py --backbone dino --per-clip 12
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, FRAMES, crop_box, load_clip, square_box
from teacher_masks import pick_device

S = 448
MODELS = {"clip": "openai/clip-vit-base-patch16", "dino": "facebook/dinov2-base"}
MEAN = {"clip": [0.48145466, 0.4578275, 0.40821073], "dino": [0.485, 0.456, 0.406]}
STD = {"clip": [0.26862954, 0.26130258, 0.27577711], "dino": [0.229, 0.224, 0.225]}


class Backbone:
    def __init__(self, name, dev):
        self.name, self.dev = name, dev
        if name == "clip":
            from transformers import CLIPVisionModel
            self.m = CLIPVisionModel.from_pretrained(MODELS[name]).to(dev).eval()
        else:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(MODELS[name]).to(dev).eval()
        self.mean = torch.tensor(MEAN[name], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD[name], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops_rgb):
        # list of 448x448 rgb crops -> b, g, g, 768 patch tokens (layer-normed last layer)
        x = torch.from_numpy(np.stack(crops_rgb)).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        if self.name == "clip":
            h = self.m(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
            h = self.m.post_layernorm(h)
        else:
            h = self.m(pixel_values=x).last_hidden_state
        h = h[:, 1:]
        g = int(round(h.shape[1] ** 0.5))
        return h.reshape(len(crops_rgb), g, g, -1)


def patch_targets(p, obj, box, g):
    # teacher's coated prob and object share per patch, on the same square crop
    o = crop_box(obj.astype(np.float32), box, S, cv2.INTER_AREA)
    q = crop_box(p.astype(np.float32) * obj, box, S, cv2.INTER_AREA)
    of = cv2.resize(o, (g, g), interpolation=cv2.INTER_AREA)
    qf = cv2.resize(q, (g, g), interpolation=cv2.INTER_AREA)
    return qf / np.maximum(of, 1e-6), of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dino")
    ap.add_argument("--per-clip", type=int, default=12)
    ap.add_argument("--states", default="states_mix.npz")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    bb = Backbone(args.backbone, pick_device())
    out_dir = os.path.join(DATA, "student", args.backbone)
    os.makedirs(out_dir, exist_ok=True)
    for split in ["train", "eval"]:
        feats, tq, to, names = [], [], [], []
        for d in sorted(glob.glob(os.path.join(FRAMES, "htc", "*"))):
            clip = os.path.basename(d)
            meta = json.load(open(os.path.join(d, "meta.json")))
            if meta["split"] != split or meta["in_wtc"]:
                continue
            t = os.path.join(DATA, "teacher", "htc", clip)
            if not os.path.exists(os.path.join(t, args.states)):
                continue
            obj = np.load(os.path.join(t, "masks.npz"), allow_pickle=True)["masks"]
            p = np.load(os.path.join(t, args.states))["p"].astype(np.float32) / 255
            have = [i for i in range(len(obj)) if obj[i].sum() >= 200]
            if not have:
                continue
            pick = sorted(set(have[int(round(q * (len(have) - 1)))] for q in np.linspace(0, 1, args.per_clip)))
            _, imgs, _ = load_clip("htc", clip)
            crops, boxes = [], []
            for i in pick:
                box = square_box(obj[i])
                crops.append(crop_box(imgs[i][..., ::-1].copy(), box, S, cv2.INTER_AREA))
                boxes.append(box)
            f = bb(crops).cpu().half().numpy()
            for j, i in enumerate(pick):
                q, o = patch_targets(p[i], obj[i], boxes[j], f.shape[1])
                feats.append(f[j])
                tq.append(q)
                to.append(o)
                names.append("%s/%d" % (clip, i))
        np.savez(os.path.join(out_dir, split + ".npz"), feats=np.stack(feats), coated=np.stack(tq).astype(np.float32),
                 objfrac=np.stack(to).astype(np.float32), names=np.array(names))
        print(args.backbone, split, len(feats), "frames", np.stack(feats).shape, flush=True)


if __name__ == "__main__":
    main()
