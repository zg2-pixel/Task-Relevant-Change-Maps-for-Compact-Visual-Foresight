# figure: one slice, now + 3 future frames (knife in blue), the knife sweep, what really got spread
# run: python action/fig_action.py <spread_pipeline dir> <actions dir> <out jpg> [slice]
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, sys.argv[1])
import train_forecast as tf

adir, out = Path(sys.argv[2]) / "slices_2hz", sys.argv[3]
root = tf.DATA / "slices_2hz"
rows = [r for r in csv.DictReader(open(root / "slices.csv")) if r["clip_spread_on_board"] == "True"]
if len(sys.argv) > 4:
    name = sys.argv[4]
else:
    # the slice with the most new spread, among ones with the knife seen in every future step
    good = [r for r in rows if np.load(adir / f"{r['slice']}.npz")["g"][-1] >= 0.99]
    name = max(good, key=lambda r: int(r["new_px"]))["slice"]
d = root / name
z = np.load(d / "seg.npz")
a = np.load(adir / f"{name}.npz")
kn = a["knife"].astype(np.float32)
A = a["A"].astype(np.float32)
st = z["state"]
fig, ax = plt.subplots(1, 7, figsize=(21, 3.4))
for i, j in enumerate([4, 5, 6, 7]):
    img = cv2.imread(str(d / f"f{j}.jpg"))[..., ::-1].copy()
    k = cv2.resize(kn[j], (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
    img[k] = (0.3 * img[k] + 0.7 * np.array([0, 80, 255])).astype(np.uint8)
    ax[i].imshow(img)
    ax[i].set_title("now" if j == 4 else f"+{(j - 4) * 0.5:.1f} s", fontsize=11)
sweep = np.maximum.accumulate(A[:3], 0)[2]
ax[4].imshow(sweep, cmap="Blues", vmin=0, vmax=1)
ax[4].set_title("action: knife sweep to +1.5 s", fontsize=11)
truth = np.zeros((256, 256, 3), np.uint8) + 255
bare = st[4] == 1
truth[bare] = (200, 235, 200)
truth[st[4] == 2] = (235, 200, 200)
new = bare & (st[5:] == 2).any(0)
truth[new] = (200, 30, 30)
ax[5].imshow(truth)
ax[5].set_title("truth: new spread by +1.5 s", fontsize=11)
over = np.zeros((256, 256, 3), np.float32) + 1
sw = cv2.resize(sweep, (256, 256), interpolation=cv2.INTER_LINEAR) > 0.2
over[sw] = (0.6, 0.75, 1.0)
over[new] = (0.85, 0.2, 0.2)
over[new & sw] = (0.45, 0.1, 0.55)
ax[6].imshow(over)
ax[6].set_title("overlap (purple = both)", fontsize=11)
for x in ax:
    x.axis("off")
fig.suptitle(f"{name}: blue = knife in use found by the new detector; red = newly spread pixels", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=100)
print(name, "new px", int(new.sum()), "swept px", int(sw.sum()), "new inside sweep", int((new & sw).sum()))
