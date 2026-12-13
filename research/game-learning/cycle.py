"""Compare the predicted ambiguity with the rank of a full observation operator on a cycle."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


def nullity(r, half_length, extra, seed=17):
    # Each player observes one private type and chooses an action.
    # One action per vertex, one further action off the support.
    rng = np.random.default_rng(seed)
    n = half_length
    def probes():
        p = rng.exponential(size=(n+1, r, r+extra))
        return (p / p.sum(axis=0))[:-1]
    X, Y = probes(), probes()
    edge = [(i, j) for i in range(n) for j in (i, (i+1) % n)]
    size = len(edge)*r*r
    E = np.eye(size).reshape(size, len(edge), r, r)
    obs = np.zeros((size, 2*n, r, r+extra))
    for t, (i, j) in enumerate(edge):
        obs[:, i] += E[:, t] @ Y[j]
        obs[:, n+j] += E[:, t].transpose(0, 2, 1) @ X[i]
    return size - np.linalg.matrix_rank(obs.reshape(size, -1))


if __name__ == "__main__":
    print("R  cycle_length  extra_queries  predicted  measured")
    for n in [2, 3, 4]:
        for s in range(6):
            expected = max(0, 5-s*(n-1))**2
            print(5, 2*n, s, expected, nullity(5, n, s))
