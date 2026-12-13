"""Mixed-route formulas, elementary cut bounds, and finite real identities."""

from fractions import Fraction
from itertools import product
from math import log2, sqrt


def effective_squared(c, u, v):
    """Largest squared first-wire exponent compatible with second wire c."""
    return max(max(0, max(u, v) - c) ** 2, (u*u + v*v) / 2 - c*c)


def feasible(a, c, first_two, third, pure):
    """First two swaps have a common cap. Use Fraction for exact arithmetic."""
    return (effective_squared(c, pure, third)
            + max(0, first_two**2 - c**2) >= 4*a*a)


def mixed_exponent(a, c):
    return (c + sqrt(c*c + 8*a*a)) / 2


def one_missing_upper(k):
    """Positive root of 2^(k-3) (L^2 - k) = L - 1, k >= 3."""
    m = 2**(k-3)
    return (1 + sqrt(1 + 4*m*(m*k - 1))) / (2*m)


def best_individual_cut(allowed):
    """Every subset of x_1,...,x_k,y_1,...,y_k as a flattening."""
    k = len(allowed[0])
    best = 0
    for cut in product((0, 1), repeat=2*k):
        target = sum(cut[i] != cut[i+k] for i in range(k))
        channel = 0
        for route in allowed:
            left = sum(cut[i+k*b] for i, b in enumerate(route))
            right = sum(cut) - left
            channel = max(channel, min(left, k-left) + min(right, k-right))
        best = max(best, target-channel)
    return best


def hexagon(log_n, h):
    """Stable form of (2 + h - 2 sqrt(1 - h + h^2))/h via rationalization."""
    exponent = (8 - 3*h)/(2 + h + 2*sqrt(1 - h + h*h))
    return exponent*log_n - (1.5/h - 1)*log2(3)


def basis_product(n, i, j):
    """Return sign and basis index of e_i e_j by Cayley-Dickson doubling.

    (a,b)(c,d) = (ac - conjugate(d)b, da + b conjugate(c)).
    """
    if n == 1:
        return 1, 0
    m = n // 2
    if i < m and j < m:
        return basis_product(m, i, j)
    if i < m:
        sign, r = basis_product(m, j-m, i)
        return sign, r+m
    if j < m:
        sign, r = basis_product(m, i-m, j)
        return (-sign if j else sign), r+m
    sign, r = basis_product(m, j-m, i-m)
    return (sign if j != m else -sign), r


def check_identity(n):
    """Check all n^6 coefficients of 4 times the real mixed-only formula."""
    table = [[basis_product(n, i, j) for j in range(n)] for i in range(n)]

    def dot(x, y):
        return x[0]*y[0] if x[1] == y[1] else 0

    def append(pair, index):
        sign, r = table[pair[1]][index]
        return sign*pair[0], r

    for i, j, k, u, v, w in product(range(n), repeat=6):
        third = 2 * dot(table[i][j], table[u][v]) * (k == w)
        x, y = table[i][v], table[u][j]
        second = dot(append(x, k), append(y, w))
        first = dot(append(x, w), append(y, k))
        if first + second + third != 4 * (i == u and j == v and k == w):
            raise ArithmeticError((i, j, k, u, v, w))


if __name__ == "__main__":
    for n in (2, 4, 8):
        check_identity(n)
        print(f"d={n}: {n**6} coefficients agree, widths {n}, {n}, {n*n}")

    mixed = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for i in range(1, 5):
        allowed = (mixed + [(0, 0, 0)])[:i]
        print(f"{i} routes: strongest individual cut gives {best_individual_cut(allowed)}")

    print("pure cap | optimal common cap on the three mixed routes")
    for p in (0, 0.5, 1, 1.5, sqrt(3)):
        print(f"{p:8.5f} | {sqrt(4 - p*p/3):.6f}")

    print("log2 n | h | hexagon lower bound on log2(total width)")
    for bits in (8, 16, 64, 128, 1024):
        score, h = max((hexagon(bits, j/10000), j/10000)
                       for j in range(1, 10001))
        print(f"{bits:6} | {h:.4f} | {score:.6f}")

    print("a,c | optimal common mixed-only exponent")
    for a, c in ((1, 1), (1, 2), (2, 1)):
        print(f"{a},{c} | {mixed_exponent(a, c):.6f}")

    print("k | single missing route lower and upper exponents")
    for k in (3, 4, 5, 8, 16):
        print(f"{k:2} | {2 if k == 3 else sqrt(k):.6f} {one_missing_upper(k):.6f}")

    print("unit exponents, first two swaps capped at 2, pure forbidden")
    for b in (Fraction(199, 100), Fraction(2)):
        print(f"third swap cap {b}: feasible = {feasible(1, 1, 2, b, Fraction(0))}")
