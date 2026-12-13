"""Forest construction, small-network partition bounds and an i.i.d. exponent."""
from collections import deque
from fractions import Fraction
from math import log2


def partitions(n):
    """Restricted growth strings, for examples small enough to enumerate."""
    def visit(prefix, k):
        if len(prefix) == n:
            yield tuple(prefix), k
        else:
            for x in range(k+1):
                yield from visit(prefix+[x], max(k, x+1))
    yield from visit([0], 1)


def cut_minima(n, graph):
    """Minimum crossing capacity among partitions of each size, with witnesses."""
    cuts = {}
    for p, k in partitions(n):
        capacity = sum(c for i, j, c in graph if p[i] != p[j])
        if k not in cuts or capacity < cuts[k][0]:
            cuts[k] = (capacity, p)
    return cuts


def deficit(bits, cuts):
    return max((k-1)*bits - cost for k, (cost, _) in cuts.items())


def overlap_exponent(bits, cuts):
    return max(((k-1)*bits - cost)/k for k, (cost, _) in cuts.items())


def path(adj, i, j):
    """Edge identifiers on the unique i-j path of one forest, or None."""
    queue = deque([(i, [])])
    seen = {i}
    while queue:
        u, prefix = queue.popleft()
        if u == j:
            return prefix
        for v, e in adj[u]:
            if v not in seen:
                seen.add(v)
                queue.append((v, prefix+[e]))
    return None


def pack(n, graph, h):
    """Maximum matroid union by shortest augmenting paths on labelled parallel edges."""
    edges = [(i, j) for i, j, capacity in graph for _ in range(capacity)]
    color = [-1]*len(edges)
    while True:
        trees = [[[] for _ in range(n)] for _ in range(h)]
        for e, (i, j) in enumerate(edges):
            if color[e] >= 0:
                adj = trees[color[e]]
                adj[i].append((j, e))
                adj[j].append((i, e))
        q = deque(e for e, c in enumerate(color) if c < 0)
        previous = {e: None for e in q}
        augmented = False
        while q and not augmented:
            e = q.popleft()
            for bit, adj in enumerate(trees):
                if bit == color[e]:
                    continue
                cycle = path(adj, *edges[e])
                if cycle is None:
                    # Move along the path in reverse, freeing a place at each step.
                    while e is not None:
                        color[e], bit = bit, color[e]
                        e = previous[e]
                    augmented = True
                    break
                for f in cycle:
                    if f not in previous:
                        previous[f] = e
                        q.append(f)
        if not augmented:
            return [[edge for edge, c in zip(edges, color) if c == bit] for bit in range(h)]


def equation_check(n, graph, bits):
    """Compare the theoretical partition bound with explicit independent component coins."""
    cuts = cut_minima(n, graph)
    exponent = overlap_exponent(Fraction(bits), cuts)
    h = int(bits-exponent)
    print("Best TV overlap exponent is in", (exponent, bits-h))
    for width in dict.fromkeys((h, bits)):
        forests = pack(n, graph, width)
        D = 0
        for forest in forests:
            adj = [[] for _ in range(n)]
            for e, (i, j) in enumerate(forest):
                if path(adj, i, j) is not None:
                    raise ArithmeticError("cycle inside a bit layer")
                adj[i].append((j, e))
                adj[j].append((i, e))
            D += n-1-len(forest)
        if D != deficit(width, cuts):
            raise ArithmeticError("forest optimum and partition bound differ")
        print(f"h={width}  agreement=2^-{D}  TV overlap=2^-{max(D, bits-width)}")
        print("Forests", forests)


def iid_exponent(probs, cuts):
    """Minimize the type exponent via Q proportional to P**beta for beta >= 1."""
    losses = [-log2(p) for p in probs]

    best = min(losses)

    def evaluate(beta):
        weights = [1. if x == best else 2**(-beta*(x-best)) for x in losses]
        total = sum(weights)
        Q = [x/total for x in weights]
        L = sum(x*y for x, y in zip(Q, losses))
        D = L + sum(q*log2(q) for q in Q if q)
        return D, overlap_exponent(L, cuts), Q

    # A tied set of most likely labels can keep D below T in the limit.
    D, T, Q = evaluate(float('inf'))
    if D <= T:
        return T, Q
    low, high = 1., 1.
    while True:
        D, T, Q = evaluate(high)
        if D >= T:
            break
        high *= 2
    for _ in range(80):
        mid = (low+high)/2
        D, T, Q = evaluate(mid)
        if D < T:
            low = mid
        else:
            high = mid
    return max(D, T), Q


if __name__ == "__main__":
    # Three strongly connected pairs joined by two weak links.
    graph = [(0, 1, 7), (2, 3, 7), (4, 5, 7), (1, 2, 1), (3, 4, 1)]
    equation_check(6, graph, 7)
    # A triangle needs exchanges between bit layers under the supplied edge order.
    equation_check(3, [(0, 1, 2), (1, 2, 2), (0, 2, 2)], 3)
    rates = [(i, j, 1. if c == 7 else .25) for i, j, c in graph]
    for probs in ([.5, .5], [.9, .1], [.99, .01]):
        E, Q = iid_exponent(probs, cut_minima(6, rates))
        print(f"P={probs}  exponent={E:.9f}  Q={Q}")
