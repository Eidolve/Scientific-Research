"""Optimal bounded-memory predictors from the affine span of binary examples."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def annihilator(x):
    """Right nullspace over GF(2), one vector per row."""
    a = x.astype(np.uint8, copy=True)
    pivots = []
    for col in range(a.shape[1]):
        pos = len(pivots)
        rows = np.flatnonzero(a[pos:, col])
        if not len(rows):
            continue
        pivot = pos + rows[0]
        a[[pos, pivot]] = a[[pivot, pos]]
        other = np.flatnonzero(a[:, col])
        a[other[other != pos]] ^= a[pos]
        pivots.append(col)
    free = np.setdiff1d(np.arange(a.shape[1]), pivots)
    basis = np.eye(a.shape[1], dtype=np.uint8)[free]
    basis[:, pivots] = a[:len(pivots), free].T
    return basis


def shortest_checks(examples):
    """Each check is a vector with a fixed right-hand side on the training span."""
    h = annihilator(examples ^ examples[:1])
    # Each elementary replacement strictly shortens one interval.
    while True:
        for reverse in (False, True):
            by_pivot = {}
            for i, row in enumerate(h):
                nz = np.flatnonzero(row)
                pivot = nz[-1] if reverse else nz[0]
                span = nz[-1] - nz[0]
                if pivot in by_pivot:
                    old_span, old_i = by_pivot[pivot]
                    target, source = (old_i, i) if old_span > span else (i, old_i)
                    h[target] ^= h[source]
                    break
                by_pivot[pivot] = span, i
            else:
                continue
            break
        else:
            return h, (h @ examples[0]) % 2


def intervals(h):
    left = np.argmax(h, axis=1)
    right = h.shape[1] - 1 - np.argmax(h[:, ::-1], axis=1)
    return left, right


def allocate(h, capacity, weights):
    """Integral LP for the weighted optimum. Time t is the cut after token t."""
    if not len(h):
        return np.empty(0, dtype=bool)
    left, right = intervals(h)
    cuts = np.arange(h.shape[1] - 1)[:, None]
    active = (left <= cuts) & (cuts < right)
    opt = linprog(-weights[right], A_ub=active, b_ub=capacity,
                  bounds=(0, 1), method="highs-ds")
    if not opt.success or np.max(np.abs(opt.x - np.rint(opt.x))) > 1e-7:
        raise ArithmeticError(opt.message)
    return opt.x > .5


def execute(h, bias, words, weights):
    """Score all examples. The dictionary contains only live parity registers."""
    left, right = intervals(h)
    start = dict(zip(left, range(len(h))))
    end = dict(zip(right, range(len(h))))
    state = {}
    bits = 0
    profile = []
    for t, observed in enumerate(words.T):
        if t in end:
            row = end[t]
            predicted = bias[row] ^ state.pop(row, 0)
            if not np.all(predicted == observed):
                raise ValueError("Example is outside the selected affine constraints.")
        else:
            bits += weights[t]
        for row in state:
            if h[row, t]:
                state[row] ^= observed
        if t in start and right[start[t]] > t:
            state[start[t]] = observed.copy()
        profile.append(len(state))
    return bits, np.asarray(profile[:-1])


def convolution(data):
    """Rate-one-half convolutional source with a zero initial state."""
    outputs = []
    for mask in (0o171, 0o133):
        out = np.zeros_like(data)
        for shift in range(mask.bit_length()):
            if mask & (1 << shift):
                out[:, shift:] ^= data[:, :data.shape[1] - shift]
        outputs.append(out)
    return np.stack(outputs, axis=2).reshape(len(data), -1)


def paired(data, nested):
    """Two copy sources with identical rank on every prefix cut."""
    n = data.shape[1]
    ends = np.r_[np.arange(2, 2*n - 1, 2), 2*n - 1]
    starts = np.r_[0, np.arange(1, 2*n - 1, 2)]
    words = np.empty((len(data), 2*n), dtype=np.uint8)
    words[:, starts] = data
    words[:, ends] = np.roll(data, -1, axis=1) if nested else data
    return words


def experiment():
    data = np.random.default_rng(19).integers(0, 2, (1280, 128), dtype=np.uint8)
    with Path("registers.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["source", "weights", "memory", "opt_loss", "window_loss",
                         "checks", "max_used", "integrated_cut_bits"])
        for family, examples in [
            ("nested", paired(data, True)),
            ("chain", paired(data, False)),
            ("convolution", convolution(data)),
        ]:
            train, test = examples[:256], examples[256:]
            h, bias = shortest_checks(train)
            left, right = intervals(h)
            assert len(h) == 128
            for label, weights in [
                ("unit", np.ones(train.shape[1], dtype=int)),
                ("priority", np.where(np.arange(train.shape[1]) % 5 == 0, 5, 1)),
            ]:
                for bits in (0, 1, 2, 3, 4, 5, 6, 8, 12, 16):
                    cap = np.full(train.shape[1] - 1, bits)
                    keep = allocate(h, cap, weights)
                    loss, profile = execute(h[keep], bias[keep], test, weights)
                    assert np.all(profile <= cap)
                    window = right - left <= bits
                    window_loss, _ = execute(h[window], bias[window], test, weights)
                    writer.writerow([family, label, bits, loss, window_loss, len(h),
                                     profile.max(), (right - left).sum()])


if __name__ == "__main__":
    experiment()
