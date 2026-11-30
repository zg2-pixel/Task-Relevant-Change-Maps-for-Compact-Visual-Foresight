# does the forecaster really read its history? ap on wtc (human inputs) with the real inputs,
# with the history wiped, and with the tokens / gru state taken from another window
# run: python scripts/check_history_use.py   (--inputs teacher_mix: same thing on our own maps)
import argparse
import json
import os

import numpy as np
import torch

from common import DATA, RES
from metrics import average_precision
from stage2 import list_clips, load_model, load_split, norm_state
from teacher_masks import pick_device
from train_stage2 import KEYS, predict

GROUPS = {"main": "mixmain", "tok1": "m_t1", "tok16": "m_t16", "direct": "m_direct", "recon": "m_recon",
          "notool": "m_notool", "norm": "m_norm", "framediff": "m_fd", "direct_framediff": "m_dfd",
          "qpos": "m_q4", "ln": "m_ls4", "ln_qpos": "m_lq4", "ln_qpos_tok1": "m_lq1", "ln_qpos_tok16": "m_lq16",
          "ln_direct": "m_ld",
          "lnraw": "m_rs4", "lnraw_qpos": "m_rq4", "lnraw_direct": "m_rd"}


def ap3(pred, d):
    out = []
    for k in range(pred.shape[1]):
        v = d["yv"][:, k] > 0
        out.append(round(average_precision(pred[:, k][v], d["y"][:, k][v] >= 0.5), 4))
    return out


def gru_stats(net, d, dev, n=256):
    # how much of the last gru state sits at +-1, and how much it changes from window to window
    idx = np.random.default_rng(0).choice(len(d["s"]), min(n, len(d["s"])), replace=False)
    grab = {}
    hook = net.grus[-1].register_forward_hook(lambda m, i, o: grab.__setitem__("h", o))
    with torch.no_grad():
        b = {k: torch.as_tensor(d[k][idx]).to(dev) for k in KEYS}
        s = norm_state(b["s"], b["sv"]) if net.norm else b["s"]
        net.encode(b["m"], b["mv"], s, b["sv"], b["obj"], b["tl"])
    hook.remove()
    h = grab["h"]
    return {"share_at_pm1": round((h.abs() > 0.99).float().mean().item(), 4), "spread_over_windows": round(h.std(0).mean().item(), 4)}


def predict_swap(net, d, dev, bs=256):
    # every window decodes from its own state map, but with the tokens (or gru state) of another window
    perm = np.random.default_rng(0).permutation(len(d["s"]))
    out = []
    with torch.no_grad():
        for i in range(0, len(d["s"]), bs):
            idx = np.arange(i, min(i + bs, len(d["s"])))
            b = {k: torch.as_tensor(d[k][idx]).to(dev) for k in KEYS}
            o = {k: torch.as_tensor(d[k][perm[idx]]).to(dev) for k in KEYS}
            s = norm_state(b["s"], b["sv"]) if net.norm else b["s"]
            so = norm_state(o["s"], o["sv"]) if net.norm else o["s"]
            z, _ = net.encode(o["m"], o["mv"], so, o["sv"], o["obj"], o["tl"])
            out.append(torch.sigmoid(net.decode(z, s, b["sv"], b["ta"])).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="human")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = pick_device()
    clips = list_clips("human", "wtc", drop_wtc=False)
    fd = "framediff_human" if args.inputs == "human" else "framediff"
    data = {"plain": load_split(args.inputs, "wtc", clips), "framediff": load_split(fd, "wtc", clips)}
    res = {}
    for g, prefix in GROUPS.items():
        names = [prefix + "_s%d" % s for s in range(3) if os.path.exists(os.path.join(DATA, "models", prefix + "_s%d.pt" % s))]
        if not names:
            continue
        d = data["framediff" if g.endswith("framediff") else "plain"]
        wiped = dict(d, m=np.zeros_like(d["m"]), mv=np.zeros_like(d["mv"]))
        no_tool = dict(wiped, tl=np.zeros_like(d["tl"]))
        rows = {"real": [], "no_history": [], "no_history_no_tool": [], "other_window_state": []}
        diff = {k: [] for k in rows if k != "real"}
        gru = []
        for n in names:
            net, _ = load_model(n, dev)
            gru.append(gru_stats(net, d, dev))
            p = {"real": predict(net, d, dev), "no_history": predict(net, wiped, dev),
                 "no_history_no_tool": predict(net, no_tool, dev), "other_window_state": predict_swap(net, d, dev)}
            for k, v in p.items():
                rows[k].append(ap3(v, d))
                if k != "real":
                    diff[k].append(float(np.abs(v - p["real"]).mean()))
        res[g] = {"models": names, "ap_per_seed": rows,
                  "ap_mean_over_seeds": {k: [round(float(x), 4) for x in np.mean(v, 0)] for k, v in rows.items()},
                  "mean_abs_pred_change": {k: float("%.3g" % np.mean(v)) for k, v in diff.items()},
                  "gru_state_per_seed": gru}
        print(g, res[g]["ap_mean_over_seeds"], res[g]["mean_abs_pred_change"], gru, flush=True)
    out = "history_use.json" if args.inputs == "human" else "history_use_%s.json" % args.inputs
    json.dump(res, open(os.path.join(RES, out), "w"), indent=1)


if __name__ == "__main__":
    main()
