"""Cyclic integer frames for rank-constrained periodic encoders.

For stable evaluation compute the residue before converting to floating point.
Matrices returned by encoder are rational numbers in units of 2*pi/Q.
"""
from pathlib import Path
import csv
import math

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp


def frame(n, d):
    """First d rows are the identity. Every cyclic d-window is unimodular."""
    if not 1 <= d <= n:
        raise ValueError("Require 1 <= d <= n")
    # Remove whole repeated periods at once. When d < n < 2d,
    # dualize the smaller frame, normalizing its last n-d rows.
    copies, tail = divmod(n, d)
    eye = np.eye(d, dtype=np.int64)
    if tail == 0:
        return np.tile(eye, (copies, 1))
    dual = frame(d + tail, tail)
    # Both ends of the smaller frame are the identity.
    core = np.vstack((eye, -dual[:d].T))
    return np.vstack((core, np.tile(eye, (copies - 1, 1))))


def cyclic_factors(s, r):
    """Return U,V over Z. V[:,j] is dual to the last row of a moving basis."""
    if not 1 <= r < s:
        raise ValueError("Require 1 <= r < s")
    u = frame(s, r)
    v = np.empty((r, s), dtype=np.int64)
    inv = np.eye(r, dtype=np.int64)
    for step in range(s):
        j = (r - 1 + step) % s
        v[:, j] = inv[:, -1]
        coef = u[(j + 1) % s] @ inv
        if abs(coef[0]) != 1:
            raise ArithmeticError("Non-unimodular window")
        last = inv[:, 0] * coef[0]
        inv = np.column_stack((inv[:, 1:] - np.outer(last, coef[1:]), last))
    return u, v


def smith_factors(a, q):
    """Integer P,R with PR congruent to a and minimum possible inner dimension."""
    if q < 2 or any(not x.is_Integer for x in a):
        raise ValueError("Use an integer alphabet size >= 2 and integer symbols")
    d, left, right = smith_normal_decomp(a.applyfunc(lambda x: x % q), domain=sp.ZZ)
    s = sum(x % q != 0 for x in d.diagonal())
    return left.inv()[:, :s] * d[:s, :s], right.inv()[:s, :]


def encoder(a, q, r, base):
    """Exact rational factors of a rank-r drive. No per-entry rounding."""
    if base < q or base % q:
        raise ValueError("base must be a positive multiple of q")
    p, t = smith_factors(sp.Matrix(a), q)
    s = p.cols
    if r >= s:
        return p, t
    u, v = cyclic_factors(s, r)
    d = sp.diag(*(sp.Integer(base)**i for i in range(s)))
    return p * d * sp.Matrix(u), sp.Matrix(v) * d.inv() * t


def measures(z, a, q, tau):
    """Wrapped Euclidean error, drive norm, and expected scaled square field error."""
    alpha = 2 * math.pi / q
    residual = (z - a).applyfunc(lambda t: (t + sp.Rational(q, 2)) % q - sp.Rational(q, 2))
    e = np.array(residual, dtype=float)
    values = np.array(z, dtype=float)
    power = (tau * alpha * values)**2 / 2
    square = -2*np.expm1(-power) + 4*np.exp(-power)*np.sin(alpha*e/2)**2
    return np.linalg.norm(e), np.linalg.norm(values), square.sum()/alpha**2


def sweep(limit=64):
    """Integer identities only. No floating-point rank estimate."""
    count = 0
    for s in range(2, limit + 1):
        for r in range(1, s):
            k = s - r
            u, v = cyclic_factors(s, r)
            f = u @ v
            off = np.arange(s)[:, None] - np.arange(s)
            zero = (off > k) | (off < -max(r, k)) | ((off < 0) & (off > -r))
            assert np.all(f[zero] == 0) and np.all(f.diagonal() == 1)
            assert np.all(abs(f.diagonal(-k)) == 1) and np.all(abs(f.diagonal(r)) == 1)
            assert np.max(abs(f)) == 1
            count += 1
    return count


def main():
    print("Cyclic factor pairs verified:", sweep())
    a = sp.diag(2, 2, 2, 2, 2)
    l, h = encoder(a, 4, 2, 16)
    z = l * h
    print("Q=4, 2I_5, exact lift rank", smith_factors(a, 4)[0].cols,
          "drive rank", z.rank(), "wrapped error", measures(z, a, 4, 0)[0])
    print("s=5, r=2 cyclic matrix")
    u, v = cyclic_factors(5, 2)
    print(u @ v)
    with Path(__file__).with_name("tradeoff.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["s", "r", "B", "grid_denominator", "tau", "phase_error",
                    "drive_norm", "loss", "phase_ratio", "drive_ratio", "loss_ratio"])
        for s, r in [(5, 2), (5, 3), (11, 4), (11, 7), (17, 8)]:
            k = s - r
            a = sp.eye(s)
            for power in (1, 2, 3, 4, 6, 8):
                b = 2**power
                den = b**max(r, k)
                tau = b**(-s)
                l, h = encoder(a, 2, r, b)
                z = l*h
                assert z.rank() == r and all(x.is_Integer for x in z*den)
                e, norm, loss = measures(z, a, 2, tau)
                ratios = (e*b**r/math.sqrt(k), norm/b**k/math.sqrt(r), loss*b**(2*r)/s)
                w.writerow([s, r, b, den, tau, e, norm, loss, *ratios])
                if power == 4:
                    print(s, r, "B=16 ratios", *(round(x, 8) for x in ratios))


if __name__ == "__main__":
    main()
