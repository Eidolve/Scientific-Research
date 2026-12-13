"""Two mixed coefficients of a circuit with nested, dependent exponentials.

Use Fraction arithmetic in R[e,t]/(e²,t²) after substituting the exponential
outputs. A separate floating-point check compares the original circuit to
ordinary masked attention away from the expansion point.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import exp
from random import Random


@dataclass(frozen=True)
class Jet:
    base: F = F(0)
    e: F = F(0)
    t: F = F(0)
    et: F = F(0)

    def __add__(self, b):
        return Jet(self.base+b.base, self.e+b.e, self.t+b.t, self.et+b.et)

    def __sub__(self, b):
        return self + b * Jet(F(-1))

    def __mul__(self, b):
        return Jet(self.base*b.base,
                   self.e*b.base+self.base*b.e,
                   self.t*b.base+self.base*b.t,
                   self.et*b.base+self.e*b.t+self.t*b.e+self.base*b.et)

    def __truediv__(self, b):
        value = self.base / b.base
        e = (self.e-value*b.e) / b.base
        t = (self.t-value*b.t) / b.base
        return Jet(value, e, t, (self.et-value*b.et-e*b.t-t*b.e)/b.base)


def dot(a, b, zero):
    return sum((x*y for x, y in zip(a, b)), zero)


def evaluate(mask, q, k, v, exponential, zero, one):
    # Let a=exp(q[0,0])-1. The nonreference odds are
    # exp((score difference+a)/2)^2 / exp(a/2)^2.
    # The second copy of the numerator is obtained via a redundant gate.
    two = one+one
    a = exponential("inner", q[0][0])-one
    v0 = exponential("offset", a/two)
    arguments, outputs = {}, []
    for i, row in enumerate(mask):
        b = row[0]
        base = dot(q[i], k[b], zero)
        odds = {b: one}
        for j in row[1:]:
            g = (dot(q[i], k[j], zero)-base+a)/two
            u = exponential((i, j, 1), g)
            square = exponential((i, j, 2), g*two)
            odds[j] = (u*u+square)/(two*v0*v0)
            arguments[i, j] = two*g-a
        total = sum(odds.values(), zero)
        outputs.append([sum((odds[j]*v[j][l] for j in row), zero)/total
                        for l in range(len(v[0]))])
    return arguments, outputs


def example(mask, d, h, rng):
    def number():
        return F(rng.randint(-6, 6), 7)

    def matrix(n, m):
        return [[number() for _ in range(m)] for _ in range(n)]

    rows, keys = len(mask), 1+max(map(max, mask))
    A, B, W, U = matrix(rows, d), matrix(keys, d), matrix(keys, h), matrix(rows, keys)
    floats = lambda M: [[float(t) for t in r] for r in M]
    _, y = evaluate(mask, floats(A), floats(B), floats(W),
                    lambda label, x: exp(x), 0., 1.)
    errors = []
    for i, row in enumerate(mask):
        scores = [exp(float(dot(A[i], B[j], F(0)))) for j in row]
        for l in range(h):
            ref = sum(s*float(W[j][l]) for s, j in zip(scores, row))/sum(scores)
            errors.append(abs(y[i][l]-ref))

    # At Q=K=0 all exponential outputs equal one. The inverse probability
    # derivative is delta(log odds_j) = |row| * (U_j + sum U_nonreference).
    z = {"inner": Jet(F(1), number()), "offset": Jet(F(1), number())}
    for i, row in enumerate(mask):
        total = sum((U[i][j] for j in row[1:]), F(0))
        for j in row[1:]:
            u = Jet(F(1), z["offset"].e+len(row)*(U[i][j]+total)/2)
            z[i, j, 1], z[i, j, 2] = u, u*u
    q = [[Jet(e=x) for x in row] for row in A]
    k = [[Jet(t=x) for x in row] for row in B]
    v = [[Jet(number(), t=x) for x in row] for row in W]
    recovered, result = evaluate(mask, q, k, v, lambda label, x: z[label],
                                 Jet(), Jet(F(1)))
    for i, row in enumerate(mask):
        b = row[0]
        for j in row[1:]:
            expected = sum(A[i][l]*(B[j][l]-B[b][l]) for l in range(d))
            assert recovered[i, j].et == expected
        for l in range(h):
            expected = sum(U[i][j]*(W[j][l]-W[b][l]) for j in row[1:])
            assert result[i][l].et == expected
    return len(recovered)+rows*h, max(errors)


if __name__ == "__main__":
    rng = Random(20261213)
    n = 12
    masks = [
        [list(range(n)) for i in range(n)],
        [list(range(max(0, i-3), i+1)) for i in range(n)],
        [rng.sample(range(n), rng.randint(1, n)) for i in range(n)],
    ]
    results = [example(G, d, h, rng) for G in masks
               for d, h in [(1, 1), (1, 16), (16, 1), (4, 7)]]
    print(f"{len(results)} cases, {sum(r[0] for r in results)} exact mixed coefficients.")
    print(f"Maximum absolute forward difference: {max(r[1] for r in results):.3g}")
