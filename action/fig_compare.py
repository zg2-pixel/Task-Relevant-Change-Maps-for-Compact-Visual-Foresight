# figure: one test slice, model inputs, the truth, and the teammate's model / ours / the grow rule
# run: python action/fig_compare.py <project dir> <out jpg> [slice name] [k]
import runpy
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

proj, out = Path(sys.argv[1]), sys.argv[2]
want = sys.argv[3] if len(sys.argv) > 3 else ""
K = int(sys.argv[4]) if len(sys.argv) > 4 else 2
pkg = proj / "teammate_SHURE_1130/SHURE_spread_data_2026-11-30"
runs = proj / "teammate_SHURE_1130/runs"
sys.argv = ["x", str(pkg / "spread_pipeline"), str(proj / "code/scripts"), "/tmp/unused"]
g = runpy.run_path(str(runs / "ours_on_spread.py"), run_name="not_main")
tf, Net = g["tf"], g["Net"]
test, rows = g["load"](2, tf.SPLIT["test"])
names = [r["slice"] for r in rows]

his = tf.Forecaster()
his.load_state_dict(torch.load(pkg / "data/ActionSense/spread_all/results/forecast_2hz_history_s0.pt", map_location="cpu"))
p_his = tf.predict(his, test, False)
ours = Net(tokens=4, dim=64, tool=True, norm=True, ln=True)
ours.load_state_dict(torch.load(runs / "main_split/results/ours_2hz_history_s0.pt", map_location="cpu"))
p_ours = g["predict"](ours, test, "cpu")
p_grow = tf.baselines(test)["grow_r2"]

# default: the slice with the most new spread at this horizon
y, v = test["y"][:, K - 1].numpy(), test["valid"][:, K - 1].numpy()
i = names.index(want) if want else int(np.argmax((y * v).sum((1, 2))))
d = pkg / "data/ActionSense/spread_all/slices_2hz" / names[i]
st = np.load(d / "seg.npz")["state"]
cols = {1: (60, 200, 60), 2: (40, 40, 230), 3: (150, 150, 150)}


def overlay(j):
    img = cv2.imread(str(d / f"f{j}.jpg"))
    o = img.copy()
    for c, col in cols.items():
        m = st[j] == c
        o[m] = (0.55 * o[m] + 0.45 * np.array(col)).astype(np.uint8)
    return o[..., ::-1]


truth = np.full((64, 64, 3), 255, np.uint8)
truth[(test["bare"][i].numpy() > 0)] = (200, 235, 200)          # bare now
truth[(test["spread"][i].numpy() > 0)] = (235, 200, 200)        # spread already
truth[(y[i] > 0) & (v[i] > 0)] = (200, 30, 30)                  # newly spread within k steps

fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
panels = [(overlay(0), "f0 (2 s ago)"), (overlay(4), "f4 = now"), (truth, f"truth by +{K * 0.5:.1f} s (dark red = new)")]
for a, (im, t) in zip(ax[:3], panels):
    a.imshow(im)
    a.set_title(t, fontsize=11)
for a, (p, t) in zip(ax[3:], [(p_his[i, K - 1], "teammate's model"), (p_ours[i, K - 1], "our model (4 tokens)"),
                              (p_grow[i, K - 1], "grow rule (r2)")]):
    a.imshow(p, cmap="magma", vmin=0, vmax=max(float(p.max()), 1e-3))
    a.set_title(t, fontsize=11)
for a in ax:
    a.axis("off")
fig.suptitle(f"test slice {names[i]} (S02, 2 Hz), the one with the most new spread. frames: green = bare, red = spread, "
             f"gray = hidden. right three: chance of new spread by +{K * 0.5:.1f} s, brighter = higher", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("slice", names[i], "new px", int((y[i] * v[i]).sum()), "valid px", int(v[i].sum()))
