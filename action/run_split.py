# run the teammate's train_forecast with another person split, results go to <out>/results
# run: python action/run_split.py <spread_pipeline dir> <out dir> '<split json>' --hz 2 --seed 0 [--action]
import json
import sys
from pathlib import Path

pkg, out, split = sys.argv[1:4]
sys.path.insert(0, pkg)
import train_forecast as tf

tf.SPLIT = json.loads(split)
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
# same slices, only where the results get written changes
for name in ("slices_1hz", "slices_2hz"):
    try:
        (out / name).symlink_to(tf.DATA / name)
    except FileExistsError:
        pass
tf.DATA = out
sys.argv = ["train_forecast.py"] + sys.argv[4:]
tf.main()
