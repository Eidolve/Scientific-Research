"""Optimal single-step verifier for k IID proposals. Real arithmetic reference.

Use fractions.Fraction to keep plan construction and enumeration exact.
A row of mass[i] gives the conditional law of a score mark given token i.
"""
from collections import deque, defaultdict
from fractions import Fraction
from itertools import product
from math import prod


def plan(p, q, k, demand=None):
    """Return mark distributions, winner law, and final correction law.

    p and q are probability vectors. Optional demand is a subdistribution
    bounded by p satisfying every proposed-set coverage constraint.
    """
    if k < 1 or len(p) != len(q):
        raise ValueError('use k >= 1, and equal vocabulary sizes')
    a = p if demand is None else demand
    order = sorted((i for i, x in enumerate(q) if x), key=lambda i: a[i]/q[i])
    n = len(q)
    bins = [dict() for _ in q]
    winner = [0]*n
    rate = [0]*n
    rank = {}
    waiting = deque()
    prefix = 0
    for j, i in enumerate(order):
        rank[i] = j
        bins[i][j] = q[i]
        old = prefix
        prefix += q[i]
        winner[i] = prefix**k-old**k
        rate[i] = winner[i]/q[i]
        if winner[i] < a[i]:
            waiting.append(i)
        while waiting and winner[i] > a[i]:
            t = waiting[0]
            fill = a[t]-winner[t]
            extra = winner[i]-a[i]
            delta = min(fill, extra)
            swap = delta/(rate[i]-rate[t])
            bins[i][j] -= swap
            bins[t][rank[t]] -= swap
            bins[i][rank[t]] = swap
            bins[t][j] = swap
            if fill <= extra:
                winner[t] = a[t]
                waiting.popleft()
            else:
                winner[t] += delta
            winner[i] = a[i] if fill >= extra else winner[i]-delta
    for i in order:
        bins[i] = {j: b/q[i] for j, b in bins[i].items() if b > 0}
    residual = [max(0, t-b) for t, b in zip(p, winner)]
    total = sum(residual)
    if total:
        residual = [v/total for v in residual]
    return bins, winner, residual


def choose(rng, labels, weights):
    return rng.choices(labels, weights=weights, k=1)[0]


def sample(p, q, drafts, rng, demand=None):
    """Return (target token, hit). drafts must have independent law q."""
    bins, winner, residual = plan(p, q, len(drafts), demand)
    marks = [choose(rng, list(bins[i]), list(bins[i].values())) for i in drafts]
    # First position breaks a tie. Conditional on the marks, tied positions
    # have identical token laws.
    i = drafts[marks.index(max(marks))]
    if rng.random()*winner[i] < p[i]:
        return i, True
    return choose(rng, range(len(p)), residual), False


def rational_check(p, q, k, gains=None):
    if gains is None:
        demand = None
    else:
        from weighted import allocation
        demand = allocation(p, q, k, gains)
    bins, win, residual = plan(p, q, k, demand)
    pairs = [(i, j, q[i]*v) for i in range(len(q)) for j, v in bins[i].items()]
    exact, final = defaultdict(int), defaultdict(int)
    for path in product(pairs, repeat=k):
        i = max(path, key=lambda t: t[1])[0]
        pr = prod(t[2] for t in path)
        accept = min(1, p[i]/win[i])
        exact[i] += pr
        final[i] += pr*accept
        if accept < 1:
            assert all(not residual[t[0]] for t in path)
            for j, u in enumerate(residual):
                final[j] += pr*(1-accept)*u
    assert [exact[i] for i in range(len(q))] == win
    assert [final[i] for i in range(len(q))] == p
    assert all(sum(row.values()) == 1 for row in bins if row)
    rejected = max(sum(x*s for x, s in zip(q, subset))**k
                   - sum(x*s for x, s in zip(p, subset))
                   for subset in product((0, 1), repeat=len(q)))
    assert sum(min(b, t) for b, t in zip(win, p)) == 1-rejected
    if demand is not None:
        assert [min(b, t) for b, t in zip(win, p)] == demand


if __name__ == '__main__':
    grid = [[Fraction(x, 4), Fraction(y, 4), Fraction(4-x-y, 4)]
            for x in range(5) for y in range(5-x)]
    count = 0
    for p, q, k, gains in product(grid, grid, (1, 2, 3), (None, (2, 5, 1))):
        rational_check(p, q, k, gains)
        count += 1
    print(count, 'exact laws and optima verified by joint enumeration')
