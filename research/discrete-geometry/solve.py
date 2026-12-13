"""Search for the axial weights. Write a candidate table to standard output."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def solve(bins=40, scale=10_000):
    i, j, k = np.indices((bins,) * 3).reshape(3, -1)
    allowed = (abs(i + j + 1 - bins) > 1) & (abs(i + k + 1 - bins) > 1)
    i, j, k = i[allowed], j[allowed], k[allowed]
    count = len(i)

    def group(indices, size):
        return sparse.csr_matrix(
            (np.ones(count), (indices, np.arange(count))), shape=(size, count)
        )

    def append_load(matrix, coefficient):
        return sparse.hstack((matrix, coefficient[:, None]), format="csr")

    unit = append_load(group(i, bins), np.zeros(bins))
    line = append_load(group(bins * j + k, bins**2), np.full(bins**2, -bins))
    knots = 2 * bins - 1
    bisector = append_load(
        group(i + j, knots) + group(i + k, knots),
        -bins * abs(np.arange(knots) + 1 - bins),
    )
    result = linprog(
        np.r_[np.zeros(count), 1],
        A_eq=unit,
        b_eq=np.full(bins, bins**2),
        A_ub=sparse.vstack((line, bisector)),
        b_ub=np.zeros(bins**2 + knots),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    # Round each point slice separately, retaining exactly the prescribed total.
    raw = np.zeros((bins,) * 3)
    raw[i, j, k] = result.x[:-1] * scale
    weights = np.floor(raw).astype(int)
    for index, row in enumerate(weights):
        deficit = scale * bins**2 - row.sum()
        positions = np.argsort((row - raw[index]).ravel())[:deficit]
        row.flat[positions] += 1
    return weights


if __name__ == "__main__":
    weights = solve()
    print("point,first,second,numerator")
    for i, j, k in zip(*np.nonzero(weights)):
        print(i, j, k, weights[i, j, k], sep=",")
