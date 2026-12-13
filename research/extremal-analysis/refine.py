"""Exact dyadic refinement of step-function autoconvolution bounds.

No arguments: derive two bounds from the published grid sizes, sums and
peaks in G. Du's SPEC.md files linked in README.md. With integer arguments:
construct the refined array and evaluate its actual score by direct summation.
"""

from fractions import Fraction
from math import isqrt
import sys


def scale(n):
    """Smallest integer L >= 4 with L^4 >= 2n-1."""
    return max(4, 1 + isqrt(isqrt(2 * n - 2)))


def gain(n, signed):
    denominator = 32 * scale(n)**2 if signed else 100
    return Fraction(1, denominator * n**2)


def split(a, signed):
    """Yield child heights as integers, dropping one common scale factor."""
    n = len(a)
    if signed:
        ell = scale(n)
        denominator = 8 * ell**2 * n**2
    else:
        denominator = 20 * n**2
    for i, value in enumerate(a):
        offset = 2 * ell * n + 2 * i - n + 1 if signed else 2 * n + 3 * i
        yield value * (denominator - offset)
        yield value * (denominator + offset)


def score(a):
    """Direct exact calculation for small arrays."""
    c = [0] * (2 * len(a) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(a):
            c[i+j] += x * y
    return Fraction(2 * len(a) * max(map(abs, c)), sum(a)**2)


def ceiling(x, places):
    base = 10**places
    z = -((-x.numerator * base) // x.denominator)
    return f"{z // base}.{z % base:0{places}d}"


def published_bounds():
    for name, n, total, peak, places in [
        ("1a", 8388608, 367588625116044119002,
         12102254763192348836874467757729634, 18),
        ("1d", 13107200, 224818210567584263225,
         2798208794858941200555684614166915, 21),
    ]:
        original = Fraction(2*n*peak, total**2)
        bound = original * (1 - gain(n, name == "1d"))
        print(name, "input", original)
        print(name, "derived upper bound", bound)
        print(name, "rounded up", ceiling(bound, places))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        published_bounds()
    else:
        a = list(map(int, sys.argv[1:]))
        if not sum(a):
            sys.exit("The heights must have nonzero sum.")
        signed = min(a) < 0
        b = list(split(a, signed))
        print("children", *b)
        print("original score", score(a))
        print("guaranteed upper bound", score(a) * (1 - gain(len(a), signed)))
        print("actual child score", score(b))
