"""Optdigits official writer-disjoint split. Supply the original UCI optdigits.tra."""
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
from benchmark import run_fold
from digits import encode


def main(path):
    raw = np.loadtxt(path, delimiter=",")
    xt, yt = load_digits(return_X_y=True)
    X = np.vstack((raw[:, :-1], xt))
    y = np.concatenate((raw[:, -1].astype(int), yt))
    selected = {}
    rows = run_fold("digits official", 0, X, y, np.arange(len(raw)),
                    np.arange(len(raw), len(y)), selected)
    with Path(__file__).with_name("official.csv").open("w", newline="") as f:
        for i, row in enumerate(rows):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["size"], row["method"], row["correct"], flush=True)
    encode(raw, selected)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1])
