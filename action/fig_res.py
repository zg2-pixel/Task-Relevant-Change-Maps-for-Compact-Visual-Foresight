# figure: one S02 slice (S02 held out, seed 0), truth at +1.5 s, the teammate's model, the rule,
# and the rule + learned correction
# run: python action/fig_res.py <pkg> <ours> <actions> <lopo dir> <out jpg> [slice]
import runpy
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

pkg, ours, acts, lopo, out = sys.argv[1:6]
want = sys.argv[6] if len(sys.argv) > 6 else ""


def model_pred(variant, d_key=None):
    sys.argv = ["x", pkg, ours, acts, "/tmp/unused", "--variant", variant, "--test", "S02"]
    g = runpy.run_path(str(Path(__file__).with_name("train_action.py")), run_name="not_main")
    d, rows = g["load"](["S02"])
    m = g["build"]().to(g["dev"])
    f = Path(lopo) / f"{variant}{d_key or ''}_2hz_testS02_s0.pt"
    m.load_state_dict(torch.load(f, map_location=g["dev"]))
    return g["predict"](m, d), d, rows, g


p_his, d, rows, g = model_pred("hist")
p_res, _, _, _ = model_pred("hist_act_res")
p_rule, _, _, _ = model_pred("hist_act_res", "_rule0")
names = [r["slice"] for r in rows]
K = 3
y, v = d["y"][:, K - 1].numpy(), d["valid"][:, K - 1].numpy()
seen = d["A"][:, 5, 0, 0].numpy() > 0.99
i = names.index(want) if want else int(np.argmax((y * v).sum((1, 2)) * seen))
root = g["tf"].DATA / "slices_2hz" / names[i]
img = cv2.imread(str(root / "f4.jpg"))[..., ::-1].copy()
kn = np.load(Path(acts) / "slices_2hz" / f"{names[i]}.npz")["knife"].astype(np.float32)[4]
k = cv2.resize(kn, (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
img[k] = (0.3 * img[k] + 0.7 * np.array([0, 80, 255])).astype(np.uint8)
sweep = np.maximum.accumulate(d["A"][i, :3].numpy(), 0)[K - 1]
truth = np.full((64, 64, 3), 255, np.uint8)
truth[d["bare"][i].numpy() > 0] = (200, 235, 200)
truth[d["spread"][i].numpy() > 0] = (235, 200, 200)
truth[(y[i] > 0) & (v[i] > 0)] = (200, 30, 30)
fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
ax[0].imshow(img)
ax[0].set_title("now (blue = knife found)", fontsize=11)
ax[1].imshow(sweep, cmap="Blues", vmin=0, vmax=1)
ax[1].set_title("knife sweep to +1.5 s", fontsize=11)
ax[2].imshow(truth)
ax[2].set_title("truth by +1.5 s (dark red = new)", fontsize=11)
for a, (p, t) in zip(ax[3:], [(p_his, "his model"), (p_rule, "rule only (knife + near)"), (p_res, "rule + learned fix")]):
    a.imshow(p[i, K - 1], cmap="magma", vmin=0, vmax=max(float(p[i, K - 1].max()), 1e-3))
    a.set_title(t, fontsize=11)
for a in ax:
    a.axis("off")
fig.suptitle(f"held-out S02 slice {names[i]}: chance of new spread by +1.5 s, brighter = higher", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(names[i])
