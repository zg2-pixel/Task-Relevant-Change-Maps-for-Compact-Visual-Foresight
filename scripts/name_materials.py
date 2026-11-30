# ask qwen3-vl what is being put on the object in each clip (frosting? caramel? egg?)
# same two-picture question as our teammate's shure code: whole view + 4 close-ups.
# needs the mlx env (tcm-mlx). run: python scripts/name_materials.py --dset htc --split eval
import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODEL = "mlx-community/Qwen3-VL-8B-Instruct-4bit"

PROMPT = """Identify the visible task from these pictures. The first is the whole work area. The other image shows magnified views of the {obj} being worked on at four times, oldest first. Give your best visually supported everyday NAME for the fresh material being put on the {obj} (distinct from an earlier coating). Provide one alternate hypothesis and confidence high, medium or low. Use unknown if there is no visual basis. Also name the tool. Return only JSON with keys material, alternative, confidence, appearance, tool. appearance is a few words on the material's color and texture."""


def square(mask, factor=1.38):
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    s = max(x1 - x0, y1 - y0) * factor
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2)


def pictures(dset, clip):
    d = os.path.join(DATA, "frames", dset, clip)
    masks = np.load(os.path.join(DATA, "teacher", dset, clip, "masks.npz"), allow_pickle=True)["masks"]
    have = [i for i in range(len(masks)) if masks[i].sum() >= 200]
    if len(have) < 2:
        return None
    # 4 frames spread over the clip where the object was found (offline teacher, so the
    # whole clip is fair game)
    pick = [have[int(round(q * (len(have) - 1)))] for q in (0.0, 0.33, 0.66, 1.0)]
    montage = Image.new("RGB", (800, 600))
    for j, i in enumerate(pick):
        im = Image.open(os.path.join(d, "%03d.jpg" % i)).convert("RGB")
        montage.paste(im.crop(square(masks[i])).resize((400, 300)), ((j % 2) * 400, (j // 2) * 300))
    full = Image.open(os.path.join(d, "%03d.jpg" % pick[-1])).convert("RGB")
    return [full, montage], pick


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group()) if m else {}
    except ValueError:
        return None
    if not isinstance(d.get("material"), str) or not d["material"].strip():
        return None
    return {k: d[k] for k in ("material", "appearance", "alternative", "confidence", "tool") if k in d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dset", default="htc")
    ap.add_argument("--split", default="")
    args = ap.parse_args()

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, proc = load(MODEL)
    proc.image_processor.min_pixels = 256 * 256
    proc.image_processor.max_pixels = 960 * 720

    path = os.path.join(ROOT, "results", "materials_%s.json" % args.dset)
    out = json.load(open(path)) if os.path.exists(path) else {}
    for d in sorted(glob.glob(os.path.join(DATA, "teacher", args.dset, "*"))):
        clip = os.path.basename(d)
        meta = json.load(open(os.path.join(DATA, "frames", args.dset, clip, "meta.json")))
        if clip in out or (args.split and meta.get("split") != args.split):
            continue
        obj = meta["osc"].split("_")[1]
        pics = pictures(args.dset, clip)
        if pics is None:
            out[clip] = {"object": obj, "roles": None, "answer": "object not found"}
            continue
        prompt = apply_chat_template(proc, model.config, PROMPT.format(obj=obj), num_images=2)
        r = generate(model, proc, prompt, image=pics[0], max_tokens=175, temperature=0.0, verbose=False)
        text = r.text if hasattr(r, "text") else str(r)
        out[clip] = {"object": obj, "roles": parse(text), "answer": text, "frames": pics[1]}
        print(clip, out[clip]["roles"], flush=True)
        json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
