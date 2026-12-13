"""Full two-round Leduc game with rank observations and sequence-form baselines."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


@dataclass
class Player:
    ranks: int
    nodes: list  # parent sequence, legal sequences, own decision depth

    def __post_init__(self):
        R = self.ranks
        self.n = sum(len(seq) for _, seq, _ in self.nodes)
        self.layers = []
        self.uniform = np.empty((self.n, R))
        rows, cols, val, rhs = [], [], [], []
        for h, (parent, seq, _) in enumerate(self.nodes):
            for j in seq:
                self.uniform[j] = 1/len(seq)
                rows.append(h)
                cols.append(j)
                val.append(1)
            if parent >= 0:
                rows.append(h)
                cols.append(parent)
                val.append(-1)
            rhs.append(int(parent < 0))
        E = sparse.coo_matrix((val, (rows, cols)), shape=(len(rhs), self.n))
        self.E = sparse.kron(E, sparse.eye(R), format="csr")
        self.e = np.repeat(rhs, R).astype(float)
        for depth, size in sorted({(d, len(seq)) for _, seq, d in self.nodes}):
            group = [(p, seq) for p, seq, d in self.nodes if d == depth and len(seq) == size]
            self.layers.append((np.array([p for p, _ in group]), np.array([a for _, a in group])))

    def realize(self, policy):
        x = policy.copy()
        for parent, seq in self.layers:
            if parent[0] >= 0:
                x[seq] *= x[parent, None, :]
        return x.ravel()

    def backward(self, gradient, policy=None):
        """Exact best response if policy is absent, otherwise counterfactual regrets."""
        values = gradient.reshape(self.n, self.ranks).copy()
        out = np.zeros_like(values)
        total = 0.
        for parent, seq in reversed(self.layers):
            q = values[seq]
            if policy is None:
                best = q.argmax(axis=1)
                out[seq] = np.arange(seq.shape[1])[None, :, None] == best[:, None, :]
                v = q.max(axis=1)
            else:
                v = (q * policy[seq]).sum(axis=1)
                out[seq] = q - v[:, None, :]
            if parent[0] >= 0:
                np.add.at(values, parent, v)
            else:
                total += v.sum()
        if policy is None:
            return total, self.realize(out)
        return out

    def match(self, score):
        policy = np.maximum(score, 0.)
        for _, seq in self.layers:
            mass = policy[seq].sum(axis=1, keepdims=True)
            policy[seq] = np.divide(policy[seq], mass, out=self.uniform[seq], where=mass > 0)
        return policy


def matrix(players, blocks):
    """Assemble sparse sequence payoff from public edges and private rank blocks."""
    a, b = players
    R = a.ranks
    i, j = np.indices((R, R))
    x, y = np.array(list(blocks)).T
    coo = sparse.coo_matrix((np.array(list(blocks.values())).ravel(),
                             ((R*x[:, None] + i.ravel()).ravel(),
                              (R*y[:, None] + j.ravel()).ravel())),
                            shape=(R*a.n, R*b.n))
    return coo.tocsr()


def game(ranks=3, seed=None):
    """Return public structure and hidden matrix. Seeded games add private terminal transfers."""
    R = ranks
    rng = np.random.default_rng(seed)
    i, j = np.indices((R, R))
    deal = 2 * (2. - (i == j)) / (2*R * (2*R-1))
    blocks = {}
    nodes, counts = [[], []], [0, 0]

    def terminal(seq, board, paid, folder=None):
        chance = deal
        if board >= 0:
            chance = chance * (2. - (i == board) - (j == board)) / (2*R-2)
        if folder is None:
            strength = np.arange(R) + R * (np.arange(R) == board)
            reward = paid[0] * np.sign(strength[i] - strength[j])
        else:
            reward = (1 if folder == 1 else -1) * paid[folder]
        if seed is not None:
            reward = reward + min(paid) * rng.uniform(-1., 1., size=(R, R))
        assert min(seq) >= 0 and seq not in blocks
        blocks[seq] = chance * reward

    def visit(seq, depths, board, paid, actor=0, raises=0):
        other = 1-actor
        facing = paid[actor] < paid[other]
        actions = (["fold"] if facing else []) + ["call"] + (["raise"] if raises < 2 else [])
        children = list(range(counts[actor], counts[actor]+len(actions)))
        counts[actor] += len(actions)
        nodes[actor].append((seq[actor], children, depths[actor]))
        new_depths = list(depths)
        new_depths[actor] += 1
        for action, child in zip(actions, children):
            s = list(seq)
            s[actor] = child
            s = tuple(s)
            p = list(paid)
            if action == "fold":
                terminal(s, board, paid, actor)
            elif action == "raise":
                p[actor] = paid[other] + (2 if board < 0 else 4)
                visit(s, new_depths, board, p, other, raises+1)
            elif not facing and actor == 0:
                visit(s, new_depths, board, p, other, raises)
            else:
                p[actor] = paid[other]
                if board < 0:
                    for public in range(R):
                        visit(s, new_depths, public, p)
                else:
                    terminal(s, board, p)

    visit((-1, -1), [0, 0], -1, [1, 1])
    players = tuple(Player(R, node) for node in nodes)
    return players, tuple(blocks), matrix(players, blocks)


def solve(players, A):
    """Solve one sequence-form LP and extract the other player's realization plan from its dual."""
    a, b = players
    m = b.e.size
    objective = np.r_[np.zeros(A.shape[0]), -b.e]
    eq = sparse.hstack((a.E, sparse.csr_matrix((a.e.size, m))), format="csr")
    ineq = sparse.hstack((-A.T, b.E.T), format="csr")
    result = linprog(objective, A_ub=ineq, b_ub=np.zeros(A.shape[1]),
                     A_eq=eq, b_eq=a.e, bounds=[(0, None)]*A.shape[0]+[(None, None)]*m,
                     method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                              "dual_feasibility_tolerance": 1e-9})
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x[:A.shape[0]], -result.ineqlin.marginals


def evaluate(players, A, x, y):
    """Exact best-response duality gap, in chips per hand, and value."""
    a, b = players
    for p, z in zip(players, (x, y)):
        if z.min() < -1e-7 or abs(p.E @ z - p.e).max() > 1e-7:
            raise ArithmeticError("infeasible realization plan")
    hi = a.backward(A @ y)[0]
    lo = -b.backward(-(A.T @ x))[0]
    return max(0., hi-lo), x @ (A @ y)


def play(players, oracle, method, steps):
    """One query per side per iteration. FP is simultaneous, CFR variants alternate."""
    a, b = players
    p, q = a.uniform, b.uniform
    x, y = a.realize(p), b.realize(q)
    r, s = np.zeros_like(p), np.zeros_like(q)
    sx, sy, mass = 0., 0., 0.
    for t in range(1, steps+1):
        if method == "fp":
            _, bx = a.backward(oracle.row(y))
            _, by = b.backward(-oracle.col(x))
            x += (bx-x) / (t+1)
            y += (by-y) / (t+1)
            yield x, y
        else:
            predictive = method == "pcfr+"
            dr = a.backward(oracle.row(y), p)
            r = np.maximum(r+dr, 0.)
            p = a.match(r+dr if predictive else r)
            x = a.realize(p)
            ds = b.backward(-oracle.col(x), q)
            s = np.maximum(s+ds, 0.)
            q = b.match(s+ds if predictive else s)
            y = b.realize(q)
            w = t*t if predictive else t
            mass += w
            sx = sx + w*x
            sy = sy + w*y
            yield sx/mass, sy/mass
