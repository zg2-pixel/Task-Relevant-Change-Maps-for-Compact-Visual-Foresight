# how fast does the conv gru state get stuck at +-1? train the proposal model for a few hundred steps,
# with and without layer norm in the gru, and every 25 steps look at its last state on the htc eval windows
# run: python scripts/check_saturation.py
import json
import os

import numpy as np
import torch

from common import RES
from stage2 import augment, build, list_clips, load_split, loss_fn, norm_state
from teacher_masks import pick_device
from train_stage2 import run, to_dev

STEPS = 600


def stats(net, va, dev):
    grab = {}
    hook = net.grus[-1].register_forward_hook(lambda m, i, o: grab.__setitem__("h", o))
    net.eval()
    with torch.no_grad():
        b = to_dev(va, np.arange(min(256, len(va["s"]))), dev)
        s = norm_state(b["s"], b["sv"]) if net.norm else b["s"]
        net.encode(b["m"], b["mv"], s, b["sv"], b["obj"], b["tl"])
    hook.remove()
    net.train()
    h = grab["h"]
    return round((h.abs() > 0.99).float().mean().item(), 4), round(h.std(0).mean().item(), 4)


def main():
    dev = pick_device()
    tr = load_split("teacher_mix", "htc", list_clips("teacher_mix", "htc", "train"))
    va = load_split("teacher_mix", "htc", list_clips("teacher_mix", "htc", "eval"))
    pos = ((tr["y"] >= 0.5) & (tr["yv"] > 0)).any((1, 2, 3))
    prior = float(((tr["y"] >= 0.5) & (tr["yv"] > 0)).sum() / (tr["yv"] > 0).sum())
    pi, ni = np.nonzero(pos)[0], np.nonzero(~pos)[0]
    res = {"steps": STEPS, "what": "[step, share of last gru state at +-1, its spread over windows]"}
    for ln in [False, True]:
        for seed in [0, 1]:
            # same setup as train_stage2.py (bias at the base rate, 1/3 of each batch with change, clipping)
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = build({"tokens": 4, "dim": 64, "tool": True, "norm": True, "ln": ln})
            torch.nn.init.constant_(net.out[-1].bias, float(np.log(prior / (1 - prior))))
            net = net.to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=4e-4)
            curve = []
            for it in range(STEPS + 1):
                if it % 25 == 0:
                    curve.append([it, *stats(net, va, dev)])
                idx = np.r_[np.random.choice(pi, 21), np.random.choice(ni, 43)]
                b = augment(to_dev(tr, idx, dev))
                loss = loss_fn(run(net, b), b["y"], b["yv"])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            key = "%s_s%d" % ("ln" if ln else "plain", seed)
            res[key] = curve
            print(key, curve[::4], flush=True)
    json.dump(res, open(os.path.join(RES, "gru_saturation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
