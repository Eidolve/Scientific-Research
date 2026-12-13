"""Exact weak-coupling expansion and finite witnesses for the pole argument.

Run with Python 3.10+. The only inputs are the two tilts (via cos²), the
Bessel series and Euler's even zeta formula. No floating point arithmetic.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import comb, factorial, prod


@cache
def moment(i, j, n):
    """Absolute Bessel product coefficient after the Bose integral."""
    if n < i + j or (n - i - j) % 2:
        return 0
    a = (n - i - j) // 2
    den = prod(factorial(b) for b in (a, a + i, a + j, a + i + j))
    return Q(factorial(n - 1) * factorial(n), den)


@cache
def bernoulli(n):
    if n == 0:
        return Q(1)
    return -sum(comb(n + 1, j) * bernoulli(j) for j in range(n)) / (n + 1)


def even(n):
    """zeta(n) / zeta(2)**(n/2), for even n."""
    return abs(bernoulli(n)) * 24**(n // 2) / (2 * factorial(n))


def expansion(cos2, loops):
    """[g^(2L-2)] Gamma/(4g²) for L=1,...,loops. Keys are zeta monomials."""
    bound = 2 * loops - 2
    u = 4 * cos2 * (1 - cos2)
    # A walk starts at vertex 1. Charge each pair of parity changes on the
    # return to odd parity, which keeps the whole calculation rational.
    walks = [defaultdict(lambda: defaultdict(Q)) for _ in range(bound + 1)]
    walks[0][1][()] = Q(1)
    for degree in range(bound):
        for i, terms in walks[degree].items():
            for n in range(i + 1, bound - degree + 1):
                for j in range(n - i, 0, -2):
                    if j > 1 and degree + n + j + 1 > bound:
                        continue
                    tilt = (1 if i % 2 else u) if n % 2 else 2 * cos2
                    sign = (-1)**(1 + i*j + j + (n-i-j)//2)
                    factor = sign * 2*j * tilt * moment(i, j, n)
                    atom = (n,) if n % 2 else (2,) * (n // 2)
                    if n % 2 == 0:
                        factor *= even(n)
                    dest = walks[degree + n][j]
                    for monomial, value in terms.items():
                        dest[tuple(sorted(monomial + atom))] += factor * value
    return [dict(walks[d][1]) for d in range(0, bound + 1, 2)]


def leading(cos2, loops):
    f = expansion(cos2, loops)
    u = 4 * cos2 * (1 - cos2)
    for ell in range(4, loops + 1):
        n = 2*ell-5
        expected = (-8 if n == 3 else -16) * (-1)**((n-3)//2) * u * moment(1, 2, n)
        fresh = {key: value for key, value in f[ell-1].items()
                 if value and max(key) >= n}
        assert fresh == {(3, n): expected}
    return f


def responses(p, n):
    """Positive magnitudes of the one- and three-p responses at odd n>2p.

    Includes the n-dependent common factor B(n). Signs are constant per
    response up to a common column sign, so neither affects the rank.
    """
    odd = range(1, p, 2)
    ev = range(2, p, 2)
    a = {j: moment(1, j, p) for j in ev}
    b = {j: moment(1, j, n) for j in ev}
    h1 = 8 * sum(j * a[j] * b[j] for j in ev)
    h3 = Q(0)
    for i in odd:
        middle = sum(k * a[k] * moment(k, i, p) for k in ev)
        inner = sum(j * a[j] * moment(i, j, n) for j in ev)
        outer = sum(j * b[j] * moment(i, j, p) for j in ev)
        h3 += 32 * i * middle * (inner + outer)
    return h1, h3


def rank(rows):
    """Exact elimination over the rationals."""
    basis = {}
    for row in rows:
        for i, v in enumerate(row):
            if not v:
                continue
            if i not in basis:
                basis[i] = [x/v for x in row]
                break
            row = [x-v*y for x, y in zip(row, basis[i])]
    return len(basis)


def jet_rank(p, order):
    cols = []
    for n in range(2*p + 1, 2*p + 4*(order+1), 2):
        h1, h3 = responses(p, n)
        cols.append([(n+p)**m * h1 for m in range(order+1)]
                    + [(n+3*p)**m * h3 for m in range(order+1)])
    return rank(cols)


def main():
    loops = 12
    cusp = leading(Q(1, 2), loops)
    hexa = leading(Q(1, 4), loops)
    # Table I of Basso, Dixon and Papathanasiou gives Gamma, with 4 restored.
    for series, pure, mixed in [
        (cusp, [4, -8, 88, -876, Q(28384, 3)], [-32, 128, 640]),
        (hexa, [4, -4, 34, Q(-603, 2), Q(18287, 6)], [-24, 48, 480]),
    ]:
        for j, value in enumerate(pure):
            assert 4 * series[j][(2,) * j] == value * (even(2*j) if j else 1)
        assert [4 * series[j][key] for j, key in
                [(3, (3, 3)), (4, (2, 3, 3)), (4, (3, 5))]] == mixed
    print("Coefficients of zeta(3) zeta(n) in Gamma/(4g²)")
    print(" L   n       cusp          hex")
    for ell in range(4, loops + 1):
        n = 2*ell-5
        print(f"{ell:2}  {n:2} {str(cusp[ell-1][(3, n)]):>11} {str(hexa[ell-1][(3, n)]):>12}")
    for p, r in [(11, 2), (17, 4), (29, 8)]:
        result = jet_rank(p, r)
        print(f"p={p}, jet order {r}, rank {result}/{2*(r+1)}")
        assert result == 2*(r+1)


if __name__ == "__main__":
    main()
