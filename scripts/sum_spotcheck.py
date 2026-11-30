# count the hand-check answers in results/spotcheck/answers.csv (ta question 3)
# run: python scripts/sum_spotcheck.py
import csv
import json
import os
from collections import Counter

from common import RES

SKIP = ("id", "clip", "frame", "notes")


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "spotcheck", "answers.csv"))))
    done = [r for r in rows if any(r[k].strip() for k in r if k not in SKIP)]
    out = {"rows": len(rows), "filled": len(done)}
    for k in rows[0]:
        if k not in SKIP:
            out[k] = dict(Counter(r[k].strip().lower() for r in done if r[k].strip()))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(RES, "spotcheck_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
