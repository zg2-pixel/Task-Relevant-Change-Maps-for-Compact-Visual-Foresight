# get the howtochange csvs from the vidosc repo, keep the coating rows
# run: python scripts/make_lists.py [--exclude results/wtc_eval_ids.txt]
import argparse
import csv
import os
import urllib.request

RAW = "https://raw.githubusercontent.com/facebookresearch/VidOSC/main/data_files/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "vidosc_csv")
OUT = os.path.join(ROOT, "lists")


def fetch(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print("downloading", name)
        urllib.request.urlretrieve(RAW + name, path)
    return path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verb", default="coating")
    ap.add_argument("--exclude", default=None, help="txt file, one youtube id per line, dropped from train")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    ev = [r for r in read_csv(fetch("howtochange_eval.csv")) if r["osc"].startswith(args.verb + "_")]
    tr = [r for r in read_csv(fetch("howtochange_unlabeled_train.csv")) if r["osc"].startswith(args.verb + "_")]

    # a video that is in eval should never show up in train, not even as another clip
    banned = set(r["video_id"] for r in ev)
    if args.exclude:
        banned |= set(l.strip() for l in open(args.exclude) if l.strip())
    n = len(tr)
    tr = [r for r in tr if r["video_id"] not in banned]
    print("train: dropped", n - len(tr), "clips that share a video with eval")

    write_csv(ev, os.path.join(OUT, "htc_%s_eval.csv" % args.verb))
    write_csv(tr, os.path.join(OUT, "htc_%s_train.csv" % args.verb))


if __name__ == "__main__":
    main()
