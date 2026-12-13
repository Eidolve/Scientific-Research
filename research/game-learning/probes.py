"""Identify an unknown sequence-form game from two-sided realization gradients."""
from collections import deque, defaultdict
import numpy as np
from leduc import matrix


class Oracle:
    """One call yields the exact sequence gradient on one side, optionally with white noise."""
    def __init__(self, A, noise=0., seed=0):
        self._A = A
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.calls = [0, 0]

    def _measure(self, x, player):
        self.calls[player] += 1
        return x + self.rng.normal(scale=self.noise, size=x.shape) if self.noise else x

    def row(self, y):
        return self._measure(self._A @ y, 0)

    def col(self, x):
        return self._measure(self._A.T @ x, 1)


def balanced_design(p):
    """Maximize the worst per-sequence singular value in the I / (J-I) probe family."""
    demand = np.ones(p.n)
    for parent, seq, _ in reversed(p.nodes):
        if parent >= 0:
            demand[parent] = max(demand[parent], demand[seq].sum())
    columns = []
    for t in range(p.ranks):
        policy = p.uniform.copy()
        for parent, seq, _ in p.nodes:
            weights = demand[seq]
            if parent < 0:
                selected = weights.argmax()
                weights[selected] = 0.
            policy[seq] = weights[:, None] / weights.sum()
            if parent < 0:
                policy[seq, t] = 0.
                policy[seq[selected], t] = 1.
        columns.append(p.realize(policy))
    return np.column_stack(columns)


def design(p, random=None, count=None, split=None):
    """Simultaneous probes across all private ranks. The deterministic design uses R rounds."""
    R = p.ranks
    probes = []
    for t in range(count or R):
        if random is None:
            policy = p.uniform.copy()
            for parent, seq, _ in p.nodes:
                if parent < 0:
                    # The initial action labels the private type selected by this query.
                    policy[seq[0], :] = 0.
                    policy[seq[1:], :] = 1/(len(seq)-1)
                    policy[seq, t] = 0.
                    policy[seq[0], t] = 1.
            if split is not None:
                pairs, side = split
                for j, k in pairs:
                    policy[j if side else k] += policy[k if side else j]
                    policy[k if side else j] = 0.
        else:
            policy = random.exponential(size=p.uniform.shape)
            for _, seq in p.layers:
                policy[seq] /= policy[seq].sum(axis=1, keepdims=True)
        probes.append(p.realize(policy))
    return np.column_stack(probes)


def balance(incidence, X, Y, rhs):
    """Gaussian least-squares projection onto compatible node sums, one matrix per component."""
    n = len(X)
    seen = set()
    for node, neighbors in enumerate(incidence):
        if not neighbors or node in seen:
            continue
        stack, component = [node], set()
        while stack:
            v = stack.pop()
            if v not in component:
                component.add(v)
                stack.extend(incidence[v] - component)
        seen.update(component)
        left = [v for v in component if v < n]
        right = [v for v in component if v >= n]
        L = X[left].transpose(0, 2, 1) @ X[left]
        W = Y[np.array(right)-n]
        B = W.transpose(0, 2, 1) @ W
        mismatch = rhs[left].sum(axis=0) - rhs[right].sum(axis=0)
        d, U = np.linalg.eigh(L.sum(axis=0))
        f, V = np.linalg.eigh(B.sum(axis=0))
        Z = (U.T @ mismatch @ V) / (d[:, None]+f[None, :])
        correction = U @ Z @ V.T
        rhs[left] -= L @ correction
        rhs[right] += correction @ B


def recover(players, edges, oracle, seed=None, joint=True, balanced=False):
    """Transform observations into node sums, then eliminate leaves."""
    a, b = players
    R = a.ranks
    rng = None if seed is None else np.random.default_rng(seed)
    X, Y = (balanced_design(a), balanced_design(b)) if balanced else (design(a, rng), design(b, rng))
    G = np.column_stack([oracle.row(y) for y in Y.T]).reshape(a.n, R, R)
    H = np.column_stack([oracle.col(x) for x in X.T]).reshape(b.n, R, R)
    X, Y = X.reshape(a.n, R, R), Y.reshape(b.n, R, R)
    rhs = np.concatenate((X.transpose(0, 2, 1) @ G, H.transpose(0, 2, 1) @ Y))
    incidence = [set() for _ in rhs]
    for i, j in edges:
        incidence[i].add(a.n+j)
        incidence[a.n+j].add(i)
    if joint:
        balance(incidence, X, Y, rhs)
    queue = deque(i for i, adj in enumerate(incidence) if len(adj) == 1)
    flows = {}
    while queue:
        leaf = queue.popleft()
        if not incidence[leaf]:
            continue
        parent = incidence[leaf].pop()
        flows[min(leaf, parent), max(leaf, parent)-a.n] = rhs[leaf].copy()
        rhs[parent] -= rhs[leaf]
        incidence[parent].remove(leaf)
        if len(incidence[parent]) == 1:
            queue.append(parent)
    if len(flows) != len(edges):
        raise ValueError("cycles leave unidentified blocks")
    i, j = np.array(edges).T
    F = np.stack([flows[e] for e in edges])
    D = np.linalg.solve(X[i].transpose(0, 2, 1), F)
    blocks = np.linalg.solve(Y[j].transpose(0, 2, 1), D.transpose(0, 2, 1))
    return matrix(players, dict(zip(edges, blocks.transpose(0, 2, 1))))


def one_sided(players, edges, oracle, seed=None):
    """Direct probing at the one-sided dimension lower bound for Leduc."""
    a, b = players
    R = a.ranks
    rows = defaultdict(list)
    for i, j in edges:
        rows[i].append(j)
    T = max(map(len, rows.values())) * R
    if seed is None:
        pairs = [v for v in rows.values() if len(v) == 2]
        Y = np.column_stack([design(b, split=(pairs, side)) for side in (0, 1)])
    else:
        Y = design(b, np.random.default_rng(seed), T)
    G = np.column_stack([oracle.row(y) for y in Y.T]).reshape(a.n, R, T)
    blocks = {}
    for i, neighbors in rows.items():
        Z = Y.reshape(b.n, R, T)[neighbors].reshape(-1, T)
        result, _, rank, _ = np.linalg.lstsq(Z.T, G[i].T, rcond=None)
        if rank < len(Z):
            raise ArithmeticError("unidentifiable block row")
        for j, block in zip(neighbors, result.reshape(-1, R, R)):
            blocks[i, j] = block.T
    return matrix(players, blocks)
