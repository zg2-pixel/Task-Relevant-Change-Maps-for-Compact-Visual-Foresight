# stage 2: conv gru over the recent change maps -> 4 tokens -> +1/+2/+3 s maps
import glob
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA, FRAMES, OBJECTS

K = 3


class ConvGRUCell(nn.Module):
    # gru where the matrix products are 3x3 convs (ballas et al. 2016)
    # ln: layer norm on each gate's input (groupnorm, one group per gate). without it the state
    # gets stuck at +-1 and looks the same for every window
    def __init__(self, cin, ch, k=3, ln=False):
        super().__init__()
        self.ch, self.ln = ch, ln
        self.gates = nn.Conv2d(cin + ch, 2 * ch, k, padding=k // 2)
        self.cand = nn.Conv2d(cin + ch, ch, k, padding=k // 2)
        if ln:
            self.ng = nn.GroupNorm(2, 2 * ch)
            self.nc = nn.GroupNorm(1, ch)

    def forward(self, x, h):
        g = self.gates(torch.cat([x, h], 1))
        z, r = torch.sigmoid(self.ng(g) if self.ln else g).chunk(2, 1)
        c = self.cand(torch.cat([x, r * h], 1))
        n = torch.tanh(self.nc(c) if self.ln else c)
        return (1 - z) * h + z * n


class TokenLearner(nn.Module):
    # tokenlearner: each token is a weighted average over the map
    def __init__(self, ch, tokens, dim, cin=None):
        super().__init__()
        cin = cin or ch
        self.attn = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, tokens, 1))
        self.val = nn.Conv2d(cin, dim, 1)

    def forward(self, h):
        a = torch.sigmoid(self.attn(h)).flatten(2)          # b, t, hw
        v = self.val(h).flatten(2)                          # b, d, hw
        return torch.einsum("bth,bdh->btd", a, v) / a.shape[-1], a


def norm_state(s, sv):
    # z-score the state map over each frame's valid cells (the teacher's level drifts across videos)
    w = sv.float()
    n = w.sum((1, 2), keepdim=True).clamp(min=1)
    mu = (s * w).sum((1, 2), keepdim=True) / n
    sd = (((s - mu) ** 2 * w).sum((1, 2), keepdim=True) / n).sqrt()
    return ((s - mu) / (sd + 0.05)).clamp(-3, 3) / 3 * w


def fourier(n=32, bands=8):
    # perceiver io style position code for every cell
    y, x = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
    pos = torch.stack([x, y], -1).view(-1, 2)
    f = 2 ** torch.arange(bands).float() * math.pi
    ang = pos[:, :, None] * f
    return torch.cat([pos, ang.sin().flatten(1), ang.cos().flatten(1)], 1)  # hw, 2 + 4 * bands


class Net(nn.Module):
    # tool: also read where the tool / hand was. action: decoder also gets where the tool goes next
    # direct: no tokens, a conv head reads the whole gru state (the no-compression reference)
    # norm: z-score the state map per frame. front: queries also get the "grow the last change" rule
    # qpos: queries are only the cell position, so it all goes through the tokens (they get it too)
    def __init__(self, tokens=4, dim=64, ch=64, layers=2, n_obj=len(OBJECTS), prior=0.02,
                 tool=False, action=False, direct=False, norm=False, qpos=False, ln=False, front=False):
        super().__init__()
        self.n_obj, self.tool, self.action, self.direct, self.norm = n_obj, tool, action, direct, norm
        self.qpos, self.front = qpos, front
        cin = 2 + 2 + n_obj + int(tool)  # m, mv (+ tool) per step + s, sv + object one-hot
        self.grus = nn.ModuleList([ConvGRUCell(cin if l == 0 else ch, ch, ln=ln) for l in range(layers)])
        na = K if action else 0
        if direct:
            self.head = nn.Sequential(nn.Conv2d(ch + 2 + na, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, K, 1))
            last = self.head[-1]
        else:
            npos = fourier().shape[1]
            self.pool = TokenLearner(ch, tokens, dim, ch + npos if qpos else ch)
            self.register_buffer("pos", fourier())
            # one query per cell, built from its position and the current state there (or position only)
            self.q = nn.Sequential(nn.Linear(npos + (0 if qpos else 2) + na + (K if front else 0), dim), nn.GELU(),
                                   nn.Linear(dim, dim))
            self.kv = nn.Linear(dim, 2 * dim)
            self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, K))
            # for the "bottleneck trained only to rebuild the current maps" ablation
            self.rq = nn.Sequential(nn.Linear(self.pos.shape[1], dim), nn.GELU(), nn.Linear(dim, dim))
            self.rout = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
            last = self.out[-1]
        # start the output at the base rate (focal loss paper trick)
        nn.init.constant_(last.bias, math.log(prior / (1 - prior)))

    def encode(self, m, mv, s, sv, obj, tl=None):
        b, L = m.shape[:2]
        q = F.one_hot(obj, self.n_obj).float()[:, :, None, None].expand(-1, -1, 32, 32)
        st = torch.stack([s, sv], 1)
        hs = [torch.zeros(b, g.ch, 32, 32, device=m.device) for g in self.grus]
        for j in range(L - 1, -1, -1):  # oldest first, index 0 is the newest map
            parts = [m[:, j:j + 1], mv[:, j:j + 1]] + ([tl[:, j:j + 1]] if self.tool else []) + [st, q]
            x = torch.cat(parts, 1)
            for l, g in enumerate(self.grus):
                hs[l] = g(x, hs[l])
                x = hs[l]
        if self.direct:
            return hs[-1], None
        h = hs[-1]
        if self.qpos:
            h = torch.cat([h, self.pos.t().reshape(1, -1, 32, 32).expand(b, -1, -1, -1)], 1)
        return self.pool(h)

    def attend(self, q, z):
        k, v = self.kv(z).chunk(2, -1)                      # b, t, d
        a = (q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])).softmax(-1)
        return torch.cat([q, a @ v], -1)

    def decode(self, z, s, sv, ta=None, fr=None):
        b = z.shape[0]
        if self.direct:
            parts = [z, s[:, None], sv[:, None]] + ([ta] if self.action else [])
            return self.head(torch.cat(parts, 1))
        cell = [self.pos[None].expand(b, -1, -1)]
        if not self.qpos:
            cell += [s.flatten(1)[..., None], sv.flatten(1)[..., None]]
        if self.action:
            cell.append(ta.flatten(2).transpose(1, 2))
        if self.front:
            cell.append(fr.flatten(2).transpose(1, 2))
        o = self.out(self.attend(self.q(torch.cat(cell, -1)), z))   # b, hw, K
        return o.transpose(1, 2).reshape(b, K, 32, 32)

    def rebuild(self, z):
        # current maps (newest change map, state) back from the tokens only
        b = z.shape[0]
        o = self.rout(self.attend(self.rq(self.pos[None].expand(b, -1, -1)), z))
        return o.transpose(1, 2).reshape(b, 2, 32, 32)

    def forward(self, m, mv, s, sv, obj, tl=None, ta=None):
        # the rule needs the raw state, so do it before the z-score
        fr = front_maps(m[:, 0], s, sv) if self.front else None
        if self.norm:
            s = norm_state(s, sv)
        z, attn = self.encode(m, mv, s, sv, obj, tl)
        return self.decode(z, s, sv, ta, fr), z, attn


def front_maps(m0, s, sv):
    # last change grown k cells out, only where it's still uncoated (same as the "front" rule in eval_h2)
    left = (1 - s) * sv
    return torch.stack([F.max_pool2d(m0[:, None], 2 * k + 1, 1, k)[:, 0] * left for k in range(1, K + 1)], 1)


def build(cfg):
    keys = ["tokens", "dim", "tool", "action", "direct", "norm", "qpos", "ln", "front"]
    return Net(**{k: cfg[k] for k in keys if k in cfg})


def load_model(name, dev):
    path = os.path.join(DATA, "models", name + ".json")
    # older models have no config file, they were plain token models
    cfg = json.load(open(path)) if os.path.exists(path) else {"tokens": int(name.split("_")[0][3:])}
    net = build(cfg).to(dev)
    missing, _ = net.load_state_dict(torch.load(os.path.join(DATA, "models", name + ".pt"), map_location=dev), strict=False)
    assert all(k.startswith(("rq.", "rout.")) for k in missing), missing
    return net.eval(), cfg


def clip_object(dset, clip):
    return json.load(open(os.path.join(FRAMES, dset, clip, "meta.json")))["osc"].split("_")[1]


def load_split(src, dset, clips):
    # stack all anchors of these clips
    keys = ["s", "sv", "y", "yv", "m", "mv", "tl", "ta"]
    out = {k: [] for k in keys}
    out["obj"], out["clip"], out["idx"] = [], [], []
    for c in clips:
        p = os.path.join(DATA, "labels", src, dset, c + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        for k in keys:
            # older label files have no tool maps
            out[k].append(d[k].astype(np.float32) if k in d else np.zeros_like(d["m"][:, :3] if k == "ta" else d["m"], np.float32))
        n = len(d["idx"])
        out["obj"] += [OBJECTS.index(clip_object(dset, c))] * n
        out["clip"] += [c] * n
        out["idx"] += d["idx"].tolist()
    for k in keys:
        out[k] = np.concatenate(out[k])
    out["obj"] = np.array(out["obj"])
    return out


def list_clips(src, dset, split=None, drop_wtc=True):
    out = []
    for p in sorted(glob.glob(os.path.join(DATA, "labels", src, dset, "*.npz"))):
        c = os.path.basename(p)[:-4]
        meta = json.load(open(os.path.join(FRAMES, dset, c, "meta.json")))
        if split and meta.get("split") != split:
            continue
        if drop_wtc and meta.get("in_wtc"):
            continue
        out.append(c)
    return out


def augment(batch):
    # random flips / 90 degree turns, the same for every map in a sample
    k = np.random.randint(4)
    flip = np.random.rand() < 0.5
    out = {}
    for key, v in batch.items():
        if v.dim() >= 3:
            v = torch.rot90(v, k, (-2, -1))
            if flip:
                v = torch.flip(v, (-1,))
        out[key] = v
    return out


def loss_fn(logit, y, yv, cap=24.0, w_bce=0.25, w_dml=0.75):
    # soft bce, changing cells weighted up (capped like dgmr), + dice semimetric loss on valid cells
    w = yv * (1 + (cap - 1) * y)
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logit) * yv
    t = y * yv
    a, b = p.sum(), t.sum()
    dml = 1 - (a + b - (p - t).abs().sum()) / (a + b).clamp(min=1e-6)
    return w_bce * bce + w_dml * dml
