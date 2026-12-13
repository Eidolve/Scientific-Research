"""Explicit quadrature of a variance-preserving flow near the Gaussian end."""
from functools import lru_cache

import numpy as np
from scipy.special import roots_jacobi


@lru_cache(None)
def coefficients(calls=4, stages="ordered"):
    """Weights for raw velocities. The final row maps velocity to endpoint."""
    if not 1 <= calls <= 6:
        raise ValueError("This floating-point implementation supports 1 to 6 calls.")
    x, w = roots_jacobi(calls, 0, 2)
    x, w = (x + 1) / 2, w / 8
    a = np.zeros((calls + 1, calls))
    a[-1] = w
    if stages == "ordered":
        if calls > 1:
            i, j = np.tril_indices(calls, -1)
            powers = [(p, q) for p in range(calls - 1)
                      for q in range(calls - 1 - p)]
            matrix = [w[i] * x[i]**p * x[j]**q for p, q in powers]
            rhs = [1 / ((3+q)*(6+p+q)) for p, q in powers]
            a[i, j] = np.linalg.solve(matrix, rhs)
    elif stages == "interpolate":
        # Fit each partial integral to all available lower-degree moments.
        for i in range(1, calls):
            p = np.arange(i)
            a[i, :i] = np.linalg.solve(x[None, :i]**p[:, None],
                                       x[i]**(3+p) / (3+p))
    elif stages != "frozen":
        raise ValueError(stages)
    return x, a / x[None, :]**2


def generate(velocity, noise, end, calls=4, stages="ordered"):
    """Integrate dx/dt = velocity(x,t) from 0 to end using exactly calls queries.

    The vector field should start as t² times a smooth function. All stage
    times are interior. Only scalar coefficients are used across coordinates.
    """
    x, a = coefficients(calls, stages)
    values = []

    def combine(row):
        return noise + sum((end * weight) * v for weight, v in zip(row, values))

    for node, row in zip(x, a):
        values.append(velocity(combine(row), node * end))
    return combine(a[-1])
