"""Arithmetic exponents and finite constructions for prescribed dot products."""
from fractions import Fraction as F
from itertools import permutations, product
from math import log, sqrt
from random import Random


def omega(*shape):
    u, v, w = sorted(map(F, shape), reverse=True)
    if not w:
        return u + v
    return u + v + max(0, (u + v) * w - u * v) ** 2 / (4 * u * v * w)


def blocks(L, like):
    """Enumerate disjoint vertex blocks. Both label sets start at zero."""
    H, B = L**3, L**2
    if like:
        yield range(H), range(H)
        for i in range(B):
            low = range(H + i * B, H + (i + 1) * B)
            yield low, low
    else:
        for i in range(L):
            high = range(i * B, (i + 1) * B)
            low = range(H + i * H, H + (i + 1) * H)
            yield high, low
            yield low, high


def degrees(L, like):
    row = [0] * (L**4 + L**3)
    col = row.copy()
    for rows, cols in blocks(L, like):
        for i, j in product(rows, cols):
            row[i] += 1
            col[j] += 1
    return row, col


def compare():
    for L in range(2, 9):
        target = [L**3] * L**3 + [L**2] * L**4
        assert degrees(L, True) == degrees(L, False) == (target, target)
        assert sum(target) == 2 * L**6
    a, b = F(3, 4), F(1, 2)
    like = max(omega(a, 1, a), b + omega(b, 1, b))
    unlike = F(1, 4) + omega(a, 1, b)
    print(f"Identical degrees for L = 2..8. Exponents {like}, {unlike}. Gap {like-unlike}.")
    assert like - unlike == F(5, 96)
    beta = 4 * sqrt(2) - 5
    print(f"Width n, extremal gap {beta**2/4:.9f} at b = {beta:.9f}.")


def clock_orders():
    """Check the weighted two-endpoint survival bound without sampling."""
    tiles = [
        ({0, 1}, {0, 1}), ({1, 2}, {1, 2}),
        ({2, 3}, {0, 3}), ({0, 3}, {2, 3}),
    ]
    rate = [F(1, 4), F(1, 2), F(1, 3), F(1, 2)]
    ids = range(len(tiles))
    for side, vertex in product(range(2), range(4)):
        assert sum(rate[t] for t in ids if vertex in tiles[t][side]) <= 1
    survival = {(t, i, j): F(0) for t in ids for i, j in product(*tiles[t])}
    total = F(0)
    for order in permutations(ids):
        prob = F(1)
        owner = {}
        remaining = sum(rate)
        for t in order:
            prob *= rate[t] / remaining
            remaining -= rate[t]
            for side, vertices in enumerate(tiles[t]):
                for v in vertices:
                    owner.setdefault((side, v), t)
        total += prob
        for t, i, j in survival:
            if owner[0, i] == owner[1, j] == t:
                survival[t, i, j] += prob
    assert total == 1
    ratios = [v / rate[t] for (t, i, j), v in survival.items()]
    assert min(ratios) >= F(1, 2)
    print(f"24 orders, {len(ratios)} incidences. Minimum survival / weight = {min(ratios)}.")


def restriction():
    """Identify input columns, then keep one requested output of each color."""
    rng = Random(91)
    a = c = 128
    D, d = 64, 7
    C = max(1, int(D / (2 * log(2 * a * c))))
    neighbors = [rng.sample(range(c), D) for _ in range(a)]
    while True:
        colors = [rng.randrange(C) for _ in range(c)]
        keep = [{colors[j]: j for j in row} for row in neighbors]
        if all(len(row) == C for row in keep):
            break
    rows = [[rng.randint(-9, 9) for _ in range(d)] for _ in range(a)]
    cols = [[rng.randint(-9, 9) for _ in range(d)] for _ in range(C)]

    def dot(x, y):
        return sum(v * w for v, w in zip(x, y))

    masked = {(i, j): dot(rows[i], cols[colors[j]])
              for i in range(a) for j in neighbors[i]}
    for i, k in product(range(a), range(C)):
        assert masked[i, keep[i][k]] == dot(rows[i], cols[k])
    print(f"Restricted {a} x {c} mask with {a*D} edges to a full {a} x {d} by {d} x {C} product.")


if __name__ == "__main__":
    compare()
    clock_orders()
    restriction()
