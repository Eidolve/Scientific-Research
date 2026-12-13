"""Optimal token hit masses for k iid proposals. See weighted.md for the proof."""

from math import expm1, log1p


def _increment(base, delta, k):
    """Coverage gained by disjoint sets of draft masses base, delta."""
    left = 1 - base
    if isinstance(left, float) or isinstance(delta, float):
        if left <= 0 or delta <= 0:
            return 0.0
        if delta >= left:
            return left**k
        return left**k * -expm1(k * log1p(-delta / left))
    return left**k - (left - delta)**k


def allocation(p, q, k, gains):
    """Return optimal accepted masses in token order, including zero-gain tokens.

    p and q are normalized target and proposal probabilities. Use Fraction
    entries for exact probabilities. gains must be nonnegative.
    """
    size = len(p)
    if size == 0 or len(q) != size or len(gains) != size:
        raise ValueError("p, q, gains must have the same positive length")
    if k < 0 or any(min(row) < 0 for row in (p, q, gains)):
        raise ValueError("negative count, probability or gain")
    if k == 0:
        return [0 * x for x in p]

    order = sorted(range(size), key=gains.__getitem__, reverse=True)
    position = [0] * size
    for j, token in enumerate(order):
        position[token] = j

    # q=0 items go first, including 0/0 items for an inclusion-maximal tie.
    ratio = sorted(range(size), key=lambda i: (q[i] == 0, p[i]/q[i] if q[i] else 0),
                   reverse=True)

    def partition(items, limit, base):
        # Scan only available tokens. The last maximizing prefix gives the
        # largest optimizer, even when some tokens have equal likelihood ratios.
        dp = dq = best = chosen_q = end = 0
        for j, i in enumerate(items):
            if position[i] < limit:
                dp += p[i]
                dq += q[i]
                score = dp - _increment(base, dq, k)
                if score >= best:
                    best, chosen_q, end = score, dq, j + 1
        chosen, other = [], []
        for j, i in enumerate(items):
            if j < end and position[i] < limit:
                chosen.append(i)
            else:
                other.append(i)
        return chosen, other, chosen_q

    result = list(p)
    full, _, _ = partition(ratio, size, 0)
    # Each task carries M(hi) minus M(lo) in ratio order and q(M(lo)).
    work = [(0, size, 0, full)]
    while work:
        lo, hi, base, items = work.pop()
        if not items:
            continue
        if hi == lo + 1:
            token = order[lo]
            # The new optimizer must contain the newly available token.
            cost = sum(p[i] for i in items if i != token)
            hit = _increment(base, sum(q[i] for i in items), k) - cost
            result[token] = min(p[token], max(0, hit))
        else:
            mid = (lo + hi) // 2
            left, right, dq = partition(items, mid, base)
            work.append((mid, hi, base + dq, right))
            work.append((lo, mid, base, left))
    return result


def _tuple_lp(p, q, k, gains):
    """Independent, exponential reference with all tuple and output marginals."""
    from itertools import product
    from math import prod
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    size = len(p)
    rows, cols, costs, masses = [], [], [], []
    for j, tokens in enumerate(product(range(size), repeat=k)):
        masses.append(float(prod(q[t] for t in tokens)))
        for i in range(size):
            rows.extend((i, size + j))
            cols.extend((len(costs), len(costs)))
            costs.append(-gains[i] if i in tokens else 0)
    A = coo_matrix(([1] * len(rows), (rows, cols)))
    solution = linprog(costs, A_eq=A, b_eq=list(map(float, p))+masses, method="highs")
    if not solution.success:
        raise RuntimeError(solution.message)
    return -solution.fun


def _compare():
    from fractions import Fraction
    from random import Random

    random = Random(7843)

    def probabilities(n):
        values = [random.randrange(6) for _ in range(n)]
        values[random.randrange(n)] += 1
        return [Fraction(x, sum(values)) for x in values]

    largest, count = 0, 0
    for n in (2, 3, 4, 5):
        for k in (1, 2, 3, 4):
            for _ in range(4):
                p, q = probabilities(n), probabilities(n)
                w = [random.randrange(6) for _ in p]
                hits = allocation(p, q, k, w)
                for mask in range(1 << n):
                    group = [i for i in range(n) if mask >> i & 1]
                    mass = sum(q[i] for i in group)
                    assert sum(hits[i] for i in group) <= 1 - (1-mass)**k
                value = sum(a*b for a, b in zip(hits, w))
                largest = max(largest, abs(float(value)-_tuple_lp(p, q, k, w)))
                count += 1
    print(f"{count} weighted tuple LPs, maximum objective difference {largest:.3g}")
    assert largest < 1e-9


if __name__ == "__main__":
    _compare()
