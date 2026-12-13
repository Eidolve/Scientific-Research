"""Joint verification of iid continuations with an internal multiplicity law."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "speculative-verification"
sys.path.insert(0, str(BASE))
from cached import Stream
from experiment import draw, trigram, save
from language import Transformer, corpus

MODES = ("single", "gbv", "one suffix", "count-conditioned", "posterior")


class Level:
    def __init__(self, path):
        self.library = ct.CDLL(str(Path(path).resolve()))
        self.run = self.library.verification_level
        self.run.argtypes = [ct.c_int]*4 + [ct.c_double] + [ct.c_void_p]*7
        self.run.restype = ct.c_int
        self.error = 0.

    def __call__(self, p, q, pi, ids, marks, budget, exchange):
        w = np.empty_like(p)
        joint = np.empty_like(pi)
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        a = (p, q, pi, ids, marks, w, joint)
        assert all(x.ndim == 1 and x.flags.c_contiguous and
                   (x.dtype == np.float64 or x is ids) for x in a)
        i = self.run(len(p), len(pi)-1, len(ids), exchange, budget,
                     *(x.ctypes.data for x in a))
        total = joint.sum()
        self.error = max(self.error, abs(total-w[i]), abs(w.sum()-1))
        return i, w, joint/total


class Tree(Stream):
    """Rolling KV cache. parent indices refer to nodes in this flat call only."""

    def score(self, tokens, parents):
        b = len(tokens)
        n = self.length
        depth = np.zeros(b, dtype=int)
        ancestor = np.eye(b, dtype=bool)
        for child in range(1, b):
            parent = parents[child]
            depth[child] = depth[parent]+1
            ancestor[child] |= ancestor[parent]
        pos = np.r_[np.arange(n), n+depth]
        dist = pos[n:, None] - pos
        hide = dist >= self.model.context
        hide[:, n:] |= ~ancestor
        self.current = np.where(hide, -np.inf, self.slopes[:, None, None]*dist).astype('f')
        return self.predict(tokens)

    def mask(self, branches):
        return self.current

    def retain(self, nodes):
        keep = np.r_[np.arange(self.length), self.length+np.asarray(nodes)]
        keep = keep[-self.model.context+1:]
        for kv in self.cache:
            for arr in kv:
                arr[:, :len(keep)] = arr[:, keep]
        self.length = len(keep)

    def start(self, prefix):
        self.length = 0
        self.score(prefix, np.arange(len(prefix))-1)
        self.retain(np.arange(len(prefix)))


def propose(table, context, marks):
    """Draw k independent paths. Score each distinct prefix exactly once."""
    k, length = marks.shape
    tokens, parents, edges = [context[-1]], [-1], {}
    a, b = context[-2:]
    ids = np.empty_like(marks, dtype=np.int32)
    for t in range(length):
        q = table[a,b]
        ids[:, t] = np.minimum(len(table)-1, (q.cumsum(-1) < marks[:, t, None]).sum(-1))
        a, b = b, ids[:, t]
    for path in ids:
        node = 0
        for i in path:
            key = node, i
            if key not in edges:
                edges[key] = len(tokens)
                tokens.append(i)
                parents.append(node)
            node = edges[key]
    return ids, tokens, parents, edges


def point(n):
    law = np.zeros(n+1)
    law[n] = 1.
    return law


def verify(level, mode, table, context, proposal, probs, marks, rng=None):
    """Return conditional mean terms and optionally an exact output block."""
    paths, tokens, parents, edges = proposal
    k, length = paths.shape
    prior = point(1 if mode == "single" else k)
    left = np.arange(len(prior)-1)
    s = 1.
    node = 0
    chain = [0]
    history = []
    terms = []
    for t in range(length):
        if mode == "count-conditioned":
            prior = point(len(left))
        p = probs[node]
        q = table[context[-2] if t == 0 else tokens[parents[node]], tokens[node]]
        ids = paths[left, t]
        i, w, prior = level(p, q, prior, ids, marks[t], s, mode != "gbv")
        accepted = np.minimum(s*p, w)
        a = accepted.sum()
        terms.append(a)
        if rng is not None:
            # If no deeper prefix survives the reverse sweep, stop at this one.
            stop = max(0., s-a)
            residual = np.maximum(0., s*p-w)
            history.append((stop/(1-a) if a < 1 else 0., residual))
        s = min(1., s*p[i]/w[i])
        left = left[ids == i]
        if mode == "one suffix":
            left = left[:1]
            prior = point(1)
        node = edges[node, i]
        chain.append(node)

    if rng is None:
        return terms
    if rng.random() < s:
        correction = draw(probs[node], rng)
    else:
        for t in reversed(range(length)):
            chance, residual = history[t]
            if t == 0 or rng.random() < chance:
                correction = draw(residual/residual.sum(), rng)
                chain = chain[:t+1]
                break
    output = [tokens[j] for j in chain[1:]] + [correction]
    return terms, output, chain


def load(seed, vocab):
    model = Transformer(vocab)
    with np.load(BASE / "models" / f"model{seed}.npz") as f:
        model.w = dict(f)
    return model
