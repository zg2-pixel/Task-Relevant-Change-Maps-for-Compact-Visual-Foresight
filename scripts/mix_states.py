# average two saved teacher state maps (e.g. our clearclip + the teammate's named clipseg)
# run: python scripts/mix_states.py --dset htc --a states.npz --b states_clipseg.npz --out states_mix.npz
import argparse
import glob
import os

import numpy as np

from common import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dset", default="htc")
    ap.add_argument("--a", default="states.npz")
    ap.add_argument("--b", default="states_clipseg.npz")
    ap.add_argument("--out", default="states_mix.npz")
    args = ap.parse_args()
    n = 0
    for d in sorted(glob.glob(os.path.join(DATA, "teacher", args.dset, "*"))):
        fa, fb = os.path.join(d, args.a), os.path.join(d, args.b)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        pa = np.load(fa)["p"].astype(np.float32)
        pb = np.load(fb)["p"].astype(np.float32)
        np.savez_compressed(os.path.join(d, args.out), p=np.round((pa + pb) / 2).astype(np.uint8))
        n += 1
    print("mixed", n, "clips")


if __name__ == "__main__":
    main()
