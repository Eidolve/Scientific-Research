"""Two full-tree optimization references and evaluation of the online selector.

No target inference is done here. Every transition of a small complete tree
is supplied to the optimizer. The main benchmark never calls these solvers.
"""
from collections import defaultdict
from itertools import product, combinations_with_replacement
from math import factorial, prod

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from paths import Level, point


def histograms(p, k):
    for hits in combinations_with_replacement(range(len(p)), k):
        counts = np.bincount(hits, minlength=len(p))
        mass = factorial(k)*prod(p[i]**r/factorial(r) for i, r in enumerate(counts) if r)
        yield [(i, counts[i]) for i in sorted(set(hits))], mass


class Program:
    """Mass variables are nonnegative. A constraint is a list of (column, weight)."""

    def __init__(self):
        self.cost, self.eq, self.le = [], [], []

    def variable(self, benefit=0.):
        self.cost.append(-benefit)
        return len(self.cost)-1

    def matrix(self, constraints):
        entries = [(i,j,w) for i,(terms,_) in enumerate(constraints) for j,w in terms]
        rows, cols, values = zip(*entries)
        A = coo_matrix((values, (rows, cols)), shape=(len(constraints), len(self.cost)))
        return A, [rhs for _,rhs in constraints]

    def solve(self):
        A, b = self.matrix(self.le)
        T, r = self.matrix(self.eq)
        ret = linprog(self.cost, A_ub=A, b_ub=b, A_eq=T, b_eq=r, method="highs")
        if not ret.success:
            raise ValueError(ret.message)
        return -ret.fun


def oracle(p, q, k, rule):
    """Explicit small-tree LP. 'adapted' uses histograms, 'pair' cuts and 'full' leaves."""
    vocab = len(p[()])
    depth = 1+max(map(len, p))
    words = [v for d in range(depth+1) for v in product(range(vocab), repeat=d)]
    lp = Program()
    a = {v: lp.variable(1.) for v in words}
    lp.eq.append(([(a[()],1)],1))
    Q = {(): 1.}
    for v in words[1:]:
        Q[v] = Q[v[:-1]]*q[v[:-1]][v[-1]]
        lp.le.append(([(a[v],1),(a[v[:-1]],-p[v[:-1]][v[-1]])],0))
    if rule == "adapted":
        x = {(v,m): lp.variable() for v in words for m in range(1,k+1)}
        incoming = defaultdict(list)
        for v in words:
            lp.le.append(([(a[v],1)]+[(x[v,m],-1) for m in range(1,k+1)],0))
            for m in range(1,k+1):
                lp.eq.append(([(x[v,m],1)]+incoming[v,m], float(v == () and m == k)))
                if v in p:
                    for hits, mass in histograms(q[v],m):
                        options = []
                        for i,r in hits:
                            y = lp.variable()
                            options.append((y,1))
                            incoming[v+(i,),r].append((y,-1))
                        lp.eq.append((options+[(x[v,m],-mass)],0))
        return lp.solve()

    b = {v: lp.variable() for v in words}
    lp.eq.append(([(b[()],1)],1))
    for v in words:
        lp.le.append(([(a[v],1),(b[v],-1)],0))
        if v in p:
            lp.eq.append(([(b[v],-1)]+[(b[v+(i,)],1) for i in range(vocab)],0))
            if rule == "pair":
                assert k == 2
                lp.le.append(([(b[v],-1)], -Q[v]**2))
                for mask in range(1,2**vocab-1):
                    indices = [i for i in range(vocab) if mask >> i & 1]
                    w = sum(q[v][i] for i in indices)
                    lp.le.append(([(b[v+(i,)],1) for i in indices]+[(b[v],-w)],
                                  Q[v]**2*w*(1-w)))
    if rule == "full":
        # Separate by the prefix maximizing b(S) - [1 - (1-Q(S))^k].
        # The final LP has optimal value unchanged by the last separation call.
        leaves = [v for v in words if len(v)==depth]
        while True:
            A, rhs = lp.matrix(lp.le)
            T, r = lp.matrix(lp.eq)
            res = linprog(lp.cost, A_ub=A, b_ub=rhs, A_eq=T, b_eq=r, method="highs",
                          options={"primal_feasibility_tolerance":1e-9})
            if not res.success:
                raise ValueError(res.message)
            ranked = sorted(leaves, key=lambda v: res.x[b[v]] / Q[v], reverse=True)
            total = mass = 0.
            violated = False
            for j,v in enumerate(ranked):
                total += res.x[b[v]]
                mass += Q[v]
                rhs = 1-(1-mass)**k
                if total > rhs+2e-9:
                    lp.le.append(([(b[u],1) for u in ranked[:j+1]],rhs))
                    violated = True
            if not violated:
                return -res.fun
    return lp.solve()


def online(p, q, k, level, exchange=True):
    """Expected length by traversing all winner prefixes and posterior laws."""
    def visit(v, s, pi):
        if v not in p:
            return s
        value = s
        for i in range(len(p[v])):
            # Force token i to request its posterior, independent of realized count.
            _, w, post = level(p[v], q[v], pi, np.full(k,i), np.zeros(k), s, exchange)
            if w[i] > 0:
                value += w[i]*visit(v+(i,), min(1.,s*p[v][i]/w[i]), post)
        return value
    return visit((), 1., point(k))


def study(path):
    rng = np.random.default_rng(408)
    level = Level(path)
    maxdiff = 0.
    for vocab, depth, k in [(2,3,2),(3,2,2),(2,3,4),(3,2,4)]:
        results=[]
        nodes = [v for d in range(depth) for v in product(range(vocab),repeat=d)]
        for _ in range(64):
            p, q = [{v:rng.dirichlet(np.ones(vocab)) for v in nodes} for _ in range(2)]
            adapted = oracle(p,q,k,"adapted")
            full = oracle(p,q,k,"full")
            if k==2:
                maxdiff = max(maxdiff,abs(oracle(p,q,k,"pair")-adapted))
            ours, gbv = [online(p,q,k,level,choice) for choice in [True,False]]
            assert max(ours,gbv) <= adapted+1e-7 and adapted<=full+1e-7
            results.append([gbv,ours,adapted,full])
        z=np.asarray(results)
        print(vocab,depth,k,z.mean(0), "GBV wins",sum(z[:,0]>z[:,1]+1e-7),
              "strict oracle gaps",sum(z[:,3]>z[:,2]+1e-7),flush=True)
    print("pair-vs-histogram disagreement",maxdiff)


if __name__ == "__main__":
    import sys
    study(sys.argv[1] if len(sys.argv)>1 else "./step.so")
