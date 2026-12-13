"""Independent enumeration of winner/count pairs and sequential KV replay."""
import itertools
import math
from fractions import Fraction as F
import sys

import numpy as np
from paths import Level, Tree, corpus, trigram, load, propose, verify
from cached import Stream


def enumerate_joint(p, q, pi, s):
    """Build the score plan rationally and enumerate *all* token and mark tuples."""
    def cdf(x):
        return sum(w*x**m for m,w in enumerate(pi))

    n = len(q)
    order = sorted(range(n), key=lambda i: p[i]/q[i])
    marks = [dict() for _ in q]
    rank, rates, w, queue = {}, {}, {}, []
    left = F()
    for j,i in enumerate(order):
        marks[i][j] = q[i]
        rank[i] = j
        w[i] = cdf(left + q[i]) - cdf(left)
        rates[i] = w[i]/q[i]
        left += q[i]
        if w[i] < s*p[i]:
            queue.append(i)
        while queue and w[i] > s*p[i]:
            h = queue[0]
            m = min(w[i]-s*p[i], s*p[h]-w[h])
            z = m/(rates[i]-rates[h])
            w[h] += m
            w[i] -= m
            marks[i][j] -= z
            marks[h][rank[h]] -= z
            marks[i][rank[h]] = z
            marks[h][j] = z
            if w[h]==s*p[h]:
                queue.pop(0)
    pairs = [(i,j,mass) for i,row in enumerate(marks)
             for j,mass in row.items() if mass]
    joint = [[F() for _ in pi] for _ in q]
    for m,weight in enumerate(pi):
        if not weight:
            continue
        for trials in itertools.product(pairs,repeat=m):
            i = max(trials,key=lambda a:a[1])[0]
            r = sum(h==i for h,_,_ in trials)
            joint[i][r] += weight*math.prod(a[2] for a in trials)
    assert [sum(row) for row in joint] == [w[i] for i in range(n)]
    accepted = sum(min(s*p[i], w[i]) for i in range(n))
    mass = lambda row, bits: sum(a*b for a,b in zip(row,bits))
    excess = max(cdf(mass(q,bits))-s*mass(p,bits)
                 for bits in itertools.product((0,1), repeat=n))
    assert accepted == 1-excess
    return joint


def compare(level):
    rng = np.random.default_rng(755)
    def vector(n):
        w = list(map(int, rng.integers(1,9,n)))
        return [F(x,sum(w)) for x in w]
    worst = 0.
    for trial in range(120):
        n, k = 2+trial%3, 1+trial%4
        p, q = vector(n), vector(n)
        pi = [F()] + vector(k)
        s = F(trial%7+1,7)
        joint = enumerate_joint(p,q,pi,s)
        for i in range(n):
            _, w, post = level(np.array(p,float), np.array(q,float), np.array(pi,float),
                               np.full(1,i), np.zeros(1), float(s), True)
            worst = max(worst, max(abs(w[i]*post - np.array(joint[i],float))))
    print("Maximum joint-mass difference over 120 exact enumerations",worst)
    assert worst < 1e-10


def replay(level, path):
    alphabet,train,_,test = corpus(path)
    table = trigram(train,len(alphabet))
    rng = np.random.default_rng(4049)
    worst = 0.
    for seed in (10,11,12):
        model = load(seed,len(alphabet))
        tree = Tree(model,48)
        seq = list(test[:64])
        tree.start(seq[:-1])
        ref = Stream(model,1)
        for i in seq[:-1]:
            ref.predict([i])
            ref.commit()
        for _ in range(64):
            paths = propose(table,seq,rng.random((8,6)))
            p = tree.score(paths[1],paths[2])
            _, block, chain = verify(level,"posterior",table,seq,paths,p,
                                     rng.random((6,8)),rng)
            for idx in chain:
                row = ref.predict([paths[1][idx]])[0]
                ref.commit()
                worst = max(worst, np.max(np.abs(row-p[idx])))
            tree.retain(chain)
            seq.extend(block)
    print("Largest retained-row discrepancy vs one-at-a-time decoding", worst)
    assert worst < 1e-5


if __name__ == "__main__":
    level = Level(sys.argv[2] if len(sys.argv)>2 else "./step.so")
    compare(level)
    replay(level,sys.argv[1])
