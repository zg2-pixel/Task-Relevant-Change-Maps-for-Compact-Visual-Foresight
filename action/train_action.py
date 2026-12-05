# action model from the teammate's notes (sec 3.5-3.6), one person held out for testing. variants:
#   hist: e0, the teammate's forecaster as is (5 past frames)
#   hist_act: e1, + where the knife sweeps next (6 maps) + action vector via film, dropout 0.3
#   act: e2, action only, no frames. cur / cur_act: only the current frame (history hurt at 2 hz)
#   _rule: two rule maps as extra input. _res: rule logit + a learned correction that starts at 0
#   tok / tok_act: our 4-token stage 2 (m_ls4 setup)
# same targets, loss and budget as train_forecast.py (600 steps x 16, adam 2e-3, turns / flips)
# run: python action/train_action.py <spread_pipeline dir> scripts <actions dir> <out dir> --variant cur_act --test S02
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("pkg")
ap.add_argument("ours")
ap.add_argument("acts")
ap.add_argument("out")
ap.add_argument("--variant", default="hist_act")
ap.add_argument("--test", default="S02")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hz", type=int, default=2)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--neg", action="store_true", help="also train on the s04 slices that never get spread")
ap.add_argument("--drop", type=float, default=0.3, help="action dropout")
ap.add_argument("--suffix", default="", help="added to the run name, e.g. _rule0 for the untrained starting point")
ap.add_argument("--exclude", default="", help="persons also left out of training (for nested selection)")
ap.add_argument("--loss", default="his", choices=["his", "bce"], help="his: weighted bce + dice; bce: plain bce (keeps scores comparable across windows)")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--data", default="as", choices=["as", "tomato"], help="as: actionsense (the teammate's slices); tomato: the robotool sauce clips")
ap.add_argument("--extra", default="", choices=["", "tomato"], help="also train on every tomato slice (test stays on --data)")
ap.add_argument("--tomato", default=str(Path(__file__).resolve().parents[2] / "extra_data" / "robotool_tomato"))
ap.add_argument("--base-only", action="store_true", help="_res models: only fit the rule's numbers, the network stays at 0")
ap.add_argument("--knife-in", action="store_true", help="actionsense: our 8 hz knife as the knife input (it's empty on the main slices)")
args = ap.parse_args()
sys.path.insert(0, args.pkg)
sys.path.insert(0, args.ours)
import train_forecast as tf
from common import OBJECTS, grid_frac
from maps import change, state
from stage2 import Net

SUBJ = ["T_green", "T_orange"] if args.data == "tomato" else ["S00", "S02", "S03", "S04", "S05"]
AS_DATA = tf.DATA
V = args.variant
TOK = V.startswith("tok")
USE_ACT = V.endswith("act") or "_act" in V
RES = V.endswith("_res")
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def rule_maps(bare, spread):
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) + 0.5
    out = []
    for b, s in zip(bare, spread):
        bread = (b + s) > 0
        near = np.exp(-cv2.distanceTransform((s == 0).astype(np.uint8), cv2.DIST_L2, 5) / 8.0) if s.any() else np.zeros((64, 64))
        cy, cx = np.argwhere(bread).mean(0) + 0.5 if bread.any() else (32.0, 32.0)
        out.append(np.stack([near, np.exp(-np.hypot(yy - cy, xx - cx) / 16.0) * bread]))
    return np.stack(out).astype(np.float32)


def our_maps(d, kn=None):
    # same cell maps as ours_on_spread.py (the whole slice is the box)
    box = (0, 0, 256, 256)
    z = np.load(d / "seg.npz")
    st, knife, glove = z["state"], z["knife"], z["glove"]
    if kn is not None:
        # our 64 x 64 knife (input frames only) blown back up to 256 x 256
        knife = np.repeat(np.repeat(kn, 4, 1), 4, 2)
    src = {"p": [(s == 2).astype(np.float32) for s in st], "obj": [s > 0 for s in st], "known": [(s == 1) | (s == 2) for s in st]}
    i = tf.N_IN - 1
    s, sv, occ = state(src, i, box)
    m, mv, tl = np.zeros((3, 4, 32, 32), np.float32)
    for j in range(4):
        tl[j] = grid_frac(knife[i - j] | glove[i - j], box)
        m[j], mv[j] = change((src["p"][i - j - 1], src["known"][i - j - 1]), (src["p"][i - j], src["known"][i - j]),
                             src["known"][i], box, sv, occ)
    return {"m": m, "mv": mv, "s": s.astype(np.float32), "sv": sv.astype(np.float32), "tl": tl}


def load(subjects, neg=False, source=None):
    source = source or args.data
    # train_forecast's loader reads <DATA>/slices_<hz>hz, so point it at the right dataset
    tf.DATA = Path(args.tomato) if source == "tomato" else AS_DATA
    d, rows = tf.load_split(args.hz, subjects, main_only=not neg)
    root = tf.DATA / f"slices_{args.hz}hz"
    adir = (Path(args.tomato) / "actions" if source == "tomato" else Path(args.acts)) / f"slices_{args.hz}hz"
    az = [np.load(adir / f"{r['slice']}.npz") for r in rows]
    d["A"] = torch.from_numpy(np.stack([a["A"].astype(np.float32) for a in az]))
    d["g"] = torch.from_numpy(np.stack([a["g"] for a in az]))
    d["rules"] = torch.from_numpy(rule_maps(d["bare"].numpy(), d["spread"].numpy()))
    kn = None
    if args.knife_in and source == "as":
        # knife layer (6) of the 5 input frames: our in-use knife on every slice, so one source
        kn = np.stack([a["knife"][:tf.N_IN] >= 0.5 for a in az])
        d["x"][:, :, 6] = torch.from_numpy(kn.astype(np.float32))
    # strict pixels: bare or spread in all 3 future frames, so a knife on top can't decide the label
    vis = []
    for r in rows:
        st = np.load(root / r["slice"] / "seg.npz")["state"][tf.N_IN:]
        st = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_NEAREST) for x in st])
        vis.append(((st == 1) | (st == 2)).all(0))
    d["strict"] = torch.from_numpy(np.stack(vis).astype(np.float32))
    d["x"] = d["x"].half()   # thousands of tomato slices, keep the frames small in memory
    if TOK:
        ours = [our_maps(root / r["slice"], None if kn is None else kn[i]) for i, r in enumerate(rows)]
        for k in ours[0]:
            d[k] = torch.from_numpy(np.stack([o[k] for o in ours]))
        d["obj"] = torch.full((len(rows),), OBJECTS.index("bread"), dtype=torch.long)
        # action for our decoder: the area swept so far by +1 / +2 / +3 steps, on our 32 x 32 cells
        sw = torch.cummax(d["A"][:, :3], 1).values
        d["ta"] = F.avg_pool2d(sw, 2)
    return d, rows


def augment(b):
    # same random quarter turn / flip for every map, the direction maps also get (dx, dy) turned
    k = int(np.random.randint(4))
    flip = np.random.rand() < 0.5
    out = {}
    for key, v in b.items():
        if v.dim() >= 3:
            v = torch.rot90(v, k, (-2, -1))
            if flip:
                v = torch.flip(v, (-1,))
        out[key] = v
    if "A" in out:
        A = out["A"].clone()
        dx, dy = A[:, 3].clone(), A[:, 4].clone()
        for _ in range(k):
            dx, dy = dy, -dx
        if flip:
            dx = -dx
        A[:, 3], A[:, 4] = dx, dy
        out["A"] = A
    return out


def check_turns():
    # a dot moving +x and direction maps saying +x: after augment they must still agree
    img = torch.zeros(1, 2, 16, 16)
    img[0, 0, 5, 3], img[0, 1, 5, 6] = 1, 1
    A = torch.zeros(1, 6, 16, 16)
    A[:, 3] = 1.0
    for seed in range(16):
        np.random.seed(seed)
        o = augment({"img": img, "A": A})
        p0, p1 = [np.argwhere(o["img"][0, c].numpy())[0] for c in (0, 1)]
        move = (p1 - p0)[::-1]
        d = np.array([o["A"][0, 3, 0, 0].item(), o["A"][0, 4, 0, 0].item()])
        assert np.allclose(np.sign(move), np.sign(d)), (seed, move, d)


class His(nn.Module):
    def __init__(self, hist=True, act=False, rules=False, ch=24, first=0, res=False):
        super().__init__()
        self.hist, self.use_act, self.rules, self.first, self.res = hist, act, rules, first, res
        cin = 0
        if hist:
            self.enc = nn.Sequential(nn.Conv2d(9, ch, 3, padding=1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
            self.gru = tf.ConvGRU(ch)
            cin += 2 * ch
        if rules:
            cin += 2
        if act:
            self.act = nn.Sequential(nn.Conv2d(6, 8, 3, padding=1), nn.SiLU())
            # film starts as "do nothing"
            self.film = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 2 * ch))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
            cin += 8
        self.h1 = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1), nn.SiLU())
        self.h2 = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(ch, tf.N_OUT, 1))
        nn.init.constant_(self.h2[-1].bias, -3.0)
        if res:
            self.base = Base(act)
            nn.init.zeros_(self.h2[-1].weight)
            nn.init.zeros_(self.h2[-1].bias)

    def forward(self, b):
        parts = []
        if self.hist:
            x = b["x"]
            h = x.new_zeros(x.shape[0], self.gru.cand.out_channels, 64, 64)
            for j in range(self.first, tf.N_IN):
                f = self.enc(x[:, j])
                okj = x[:, j, 8:9, :1, :1]
                h = okj * self.gru(f, h) + (1 - okj) * h
            parts += [f, h]
        if self.rules:
            parts.append(b["rules"])
        if self.use_act:
            parts.append(self.act(b["A"]))
        z = self.h1(torch.cat(parts, 1))
        if self.use_act:
            gam, bet = self.film(b["g"]).chunk(2, 1)
            z = z * (1 + gam[..., None, None]) + bet[..., None, None]
        return self.h2(z) + (self.base(b) if self.res else 0)


class Base(nn.Module):
    # rule as a logit: knife sweep first, then closeness to the spread (a, b, c learned per horizon)
    def __init__(self, act):
        super().__init__()
        self.act = act
        self.a = nn.Parameter(torch.full((tf.N_OUT,), 4.0))
        self.b = nn.Parameter(torch.full((tf.N_OUT,), 3.0))
        self.c = nn.Parameter(torch.full((tf.N_OUT,), -4.0))

    def forward(self, b):
        out = self.b[None, :, None, None] * b["rules"][:, :1] + self.c[None, :, None, None]
        if self.act:
            out = out + self.a[None, :, None, None] * torch.cummax(b["A"][:, :3], 1).values
        return out


class Tok(nn.Module):
    def __init__(self, act=False, res=False):
        super().__init__()
        self.res = res
        self.net = Net(tokens=4, dim=64, tool=True, norm=True, ln=True, action=act)
        if res:
            self.base = Base(act)
            nn.init.zeros_(self.net.out[-1].weight)
            nn.init.zeros_(self.net.out[-1].bias)

    def forward(self, b):
        o = self.net(b["m"], b["mv"], b["s"], b["sv"], b["obj"], b["tl"], b["ta"])[0]
        return F.interpolate(o, scale_factor=2, mode="nearest") + (self.base(b) if self.res else 0)


def build():
    if TOK:
        return Tok(act=USE_ACT, res=RES)
    cur = V.startswith("cur")
    return His(hist=V.startswith(("hist", "cur")), act=USE_ACT, rules=V.endswith("rule"), first=tf.N_IN - 1 if cur else 0,
               res=RES)


def keys():
    k = ["y", "valid"]
    if RES:
        k += ["rules"] + (["A"] if USE_ACT else [])
    if TOK:
        return k + ["m", "mv", "s", "sv", "obj", "tl", "ta"]
    if V.startswith(("hist", "cur")):
        k.append("x")
    if V.endswith("rule") and "rules" not in k:
        k.append("rules")
    if USE_ACT:
        k += [x for x in ("A", "g") if x not in k]
    return k


def to_dev(b):
    return {k: (v.to(dev).float() if v.dtype == torch.float16 else v.to(dev)) for k, v in b.items()}


def predict(model, d, blank_action=False, bs=128):
    model.eval()
    out = []
    n = len(d["y"])
    for i in range(0, n, bs):
        b = {k: d[k][i:i + bs] for k in keys()}
        if blank_action:
            for k in ("A", "g", "ta"):
                if k in b:
                    b[k] = torch.zeros_like(b[k])
        with torch.no_grad():
            out.append(torch.sigmoid(model(to_dev(b))).cpu().numpy())
    return np.concatenate(out) * d["bare"].numpy()[:, None]


def ap3(pred, d, strict=False):
    out = []
    for k in range(tf.N_OUT):
        v = d["valid"][:, k].numpy() > 0
        if strict:
            v &= d["strict"].numpy() > 0
        y = d["y"][:, k].numpy()[v] > 0
        out.append(round(tf.average_precision(pred[:, k][v], y), 4) if y.any() else None)
    return out


def main():
    check_turns()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = [s for s in SUBJ if s != args.test and s not in args.exclude.split(",")]
    tr, _ = load(train, neg=args.neg)
    if args.extra:
        ex, _ = load(["T_green", "T_orange"], source="tomato")
        tr = {k: torch.cat([tr[k], ex[k]]) for k in tr}
    te, rows = load([args.test])
    model = build().to(dev)
    params = [p for n, p in model.named_parameters() if n.startswith("base.")] if args.base_only else list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    n = len(tr["y"])
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        idx = np.random.randint(0, n, 16)
        b = augment({k: tr[k][idx] for k in keys()})
        if USE_ACT and args.drop > 0:
            # action dropout: one model that also works when the knife isn't seen
            drop = torch.rand(len(idx)) < args.drop
            for k in ("A", "g", "ta"):
                if k in b:
                    b[k] = b[k].clone()
                    b[k][drop] = 0
        b = to_dev(b)
        out = model(b)
        if args.loss == "bce":
            loss = (F.binary_cross_entropy_with_logits(out, b["y"], reduction="none") * b["valid"]).sum() / b["valid"].sum().clamp(min=1)
        else:
            loss = tf.loss_fn(out, b["y"], b["valid"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    pred = predict(model, te)
    extra = {}
    res = {"args": vars(args), "train": train, "train_slices": n, "test_slices": len(rows),
           "params": sum(p.numel() for p in model.parameters()), "ap": ap3(pred, te), "ap_strict": ap3(pred, te, True)}
    if USE_ACT:
        p0 = predict(model, te, blank_action=True)
        res["ap_action_blanked"], res["ap_strict_action_blanked"] = ap3(p0, te), ap3(p0, te, True)
        extra["pred_blank"] = p0.astype(np.float16)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{'tom_' if args.data == 'tomato' else ''}{V}{'_neg' if args.neg else ''}{'_plustom' if args.extra else ''}{args.suffix}_{args.hz}hz_test{args.test}_s{args.seed}"
    if args.exclude:
        tag += "_without" + args.exclude.replace(",", "")
    json.dump(res, open(out / f"{tag}.json", "w"), indent=1)
    torch.save(model.state_dict(), out / f"{tag}.pt")
    np.savez_compressed(out / f"{tag}_pred.npz", pred=pred.astype(np.float16), slices=np.array([r["slice"] for r in rows]), **extra)
    print(tag, "ap", res["ap"], "strict", res["ap_strict"], res.get("ap_action_blanked", ""), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
