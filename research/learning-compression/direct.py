"""Compare every predicted swap loss to a full refit on the UCI digits data."""
from time import perf_counter
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from exchange import Selector, FeatureSelector, dot_rows


def remove_then_insert(state, j):
    """Rank-one downdate per removed example, then all insertions in one batch."""
    H, E = state.H, state.E
    gains = []
    sse = np.sum(E**2)
    base = H[:, j]
    for i in state.S:
        v = H[:, i, None] / (H[i, i] - state.ridge)
        R = E - v*E[i]
        D = base - v*H[i, j]
        denom = D[j, np.arange(len(j))] + state.ridge
        norm = np.einsum("ij,ij->j", D, D)
        gain = (2*dot_rows(R[j], D.T @ R) -
                norm*dot_rows(R[j], R[j])/denom)/denom
        gains.append(sse - np.sum(R**2) + gain)
    return np.array(gains)


def run(n=512, size=30, ridge=.1):
    x, y = load_digits(return_X_y=True)
    x = normalize(x[:n])
    Y = np.eye(10)[y[:n]] - .1
    K = x@x.T
    dense = Selector(K, Y, ridge)
    features = FeatureSelector(x, Y, ridge)
    S = dense.grow(size)
    for i in S:
        features.update(i)
    # Include accepted exchanges before querying the two states.
    for _ in range(5):
        j, gain = dense.exchanges()
        slot, k = np.unravel_index(gain.argmax(), gain.shape)
        dense.update(j[k], slot)
        features.update(j[k], slot)
    S = dense.S.copy()

    def loss(s):
        coefs = np.linalg.solve(K[np.ix_(s, s)] + ridge*np.eye(size), Y[s])
        return np.sum((Y - K[:, s] @ coefs)**2)

    j, gain = dense.exchanges()
    _, primal = features.exchanges()
    original = loss(S)
    exact = np.empty_like(gain)
    start = perf_counter()
    for slot in range(size):
        s = S.copy()
        for k, i in enumerate(j):
            s[slot] = i
            exact[slot, k] = original - loss(s)
    elapsed = perf_counter() - start
    print(f"Full refits: {exact.size} exchanges in {elapsed:.5f} s")
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        batch = remove_then_insert(dense, j)
        elapsed.append(perf_counter()-start)
    print(f"Batch after removal: median {np.median(elapsed):.6f} s, "
          f"max |delta| {np.max(abs(exact-batch)):.3g}")
    for state, approx in [(dense, gain), (features, primal)]:
        times = []
        for _ in range(100):
            start = perf_counter()
            state.exchanges()
            times.append(perf_counter()-start)
        print(f"{type(state).__name__}: median {np.median(times):.6f} s, "
              f"max |delta| {np.max(abs(exact-approx)):.3g}, "
              f"same best swap {exact.argmax()==approx.argmax()}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
