"""Real-data benchmark for exact exchange on fixed-size classification subsets."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from exchange import Selector, dot_rows


RIDGE = .1
SEED = 417
BUDGETS = [1, 3, 10]


def classwise(X, y, K, count, seed):
    """Compare equal-per-class choices under a common total budget."""
    rng = np.random.default_rng(seed)
    ids = {key: [] for key in ("balanced random", "k-means exemplars", "kernel herding")}
    for label in np.unique(y):
        idx, = np.nonzero(y == label)
        ids["balanced random"].extend(rng.choice(idx, count, replace=False))
        fit = KMeans(count, n_init=10, random_state=seed).fit(X[idx])
        dist = euclidean_distances(fit.cluster_centers_, X[idx])
        for j in range(count):
            k = np.argmin(np.where(fit.labels_ == j, dist[j], np.inf))
            ids["k-means exemplars"].append(idx[k])
        gram = K[np.ix_(idx, idx)]
        mean = gram.mean(axis=0)
        scores = mean.copy()
        for _ in range(count):
            k = scores.argmax()
            ids["kernel herding"].append(idx[k])
            scores += mean - gram[k]
            scores[k] = -np.inf
    return {name: np.array(indices) for name, indices in ids.items()}


def run_fold(name, fold, X, y, train, test, selected=None):
    c = int(y.max()) + 1
    if name.startswith("digits"):
        X = normalize(X)
        gamma = 1.5
    else:
        X = StandardScaler().fit(X[train]).transform(X)
        gamma = 1 / X.shape[1]
    x, z = X[train], X[test]
    y, t = y[train], y[test]
    Y = np.eye(c)[y] - 1/c
    T = np.eye(c)[t] - 1/c
    K, B = rbf_kernel(x, gamma=gamma), rbf_kernel(z, x, gamma=gamma)

    def measure(method, S, moves=0, gain=None, seconds=None):
        W = np.linalg.solve(K[np.ix_(S, S)] + RIDGE*np.eye(len(S)), Y[S])
        train_prediction, prediction = K[:, S]@W, B[:, S]@W
        return dict(task=name, fold=fold, train=len(train), test=len(test), size=len(S),
                    method=method, classes_kept=len(np.unique(y[S])),
                    train_loss=np.sum((Y-train_prediction)**2)/len(y),
                    test_loss=np.sum((T-prediction)**2)/len(t),
                    correct=int(np.sum(prediction.argmax(1) == t)),
                    moves=moves, max_exchange_gain=gain, exchange_seconds=seconds)

    yield measure("all data", np.arange(len(train)))
    forward = Selector(K, Y, RIDGE)
    gradient = Selector(K, Y, RIDGE)
    for count in BUDGETS:
        size = count*c
        for method, S in classwise(x, y, K, count, SEED+fold).items():
            yield measure(method, S)
        while len(gradient.S) < size:
            slope = dot_rows(gradient.E, gradient.U)
            gradient.update(int(np.argmax(np.where(gradient.mask, -np.inf, slope))))
        yield measure("infinitesimal forward", gradient.S)
        yield measure("exact forward", forward.grow(size))
        # Each search starts from the independent exact-forward solution for this size.
        state = Selector(K, Y, RIDGE)
        for j in forward.S:
            state.update(j)
        start = perf_counter()
        moves, gain = state.improve(4*size)
        elapsed = perf_counter() - start
        if selected is not None:
            selected[size] = state.S.copy()
        yield measure("exact exchange", state.S, moves, gain, elapsed)


def main():
    tasks = [
        ("digits", datasets.load_digits),
        ("digits contiguous", datasets.load_digits),
        ("breast cancer", datasets.load_breast_cancer),
        ("wine", datasets.load_wine),
        ("iris", datasets.load_iris),
    ]
    with Path(__file__).with_name("folds.csv").open("w", newline="") as f:
        writer = None
        for name, load in tasks:
            X, y = load(return_X_y=True)
            splits = (KFold(5) if name == "digits contiguous"
                      else StratifiedKFold(5, shuffle=True, random_state=SEED))
            for fold, (tr, te) in enumerate(splits.split(X, y)):
                rows = list(run_fold(name, fold, X, y, tr, te))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(name, fold, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
