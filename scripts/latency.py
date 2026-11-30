# how long does stage 2 take for one window? batch 1, warm up first, then time 100 runs
# run: python scripts/latency.py
import json
import os
import time

import numpy as np
import torch

from common import RES
from maps import L_HIST
from stage2 import Net


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def bench(net, dev, warm=10, runs=100):
    m = torch.rand(1, L_HIST, 32, 32, device=dev)
    mv = torch.ones_like(m)
    s = torch.rand(1, 32, 32, device=dev)
    sv = torch.ones_like(s)
    obj = torch.zeros(1, dtype=torch.long, device=dev)
    ts = []
    with torch.no_grad():
        for i in range(warm + runs):
            sync(dev)
            t0 = time.perf_counter()
            net(m, mv, s, sv, obj)
            sync(dev)
            if i >= warm:
                ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(ts)), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3)}


def main():
    out = {}
    for tokens in [1, 4, 16]:
        net = Net(tokens=tokens).eval()
        r = {"params": sum(p.numel() for p in net.parameters()), "bottleneck_numbers": tokens * 64}
        for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            r[dev] = bench(net.to(dev), dev)
        out["tok%d" % tokens] = r
        print(tokens, r)
    json.dump(out, open(os.path.join(RES, "latency.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
