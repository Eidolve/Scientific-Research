"""Finite-width crossing example. Python 3 and NumPy only."""

from math import sqrt

import numpy as np


def transpose_second(matrix, p, q):
    return matrix.reshape(p, q, p, q).transpose(0, 3, 2, 1).reshape(p*q, p*q)


def lower_bound(u, v, a, b):
    angle = (sqrt(u*(1-v)) + sqrt(v*(1-u)))**2
    return (a*(1-v) + b*(1-u) + a*b) / (angle + a + b + a*b)


def calibration(u, v, a, b):
    k, ell = sqrt((1-u)/u), sqrt((1-v)/v)
    H, J, e = (1+a)/u, (1+b)/v, k*ell-1
    D = H*J-e**2
    r, s = (J+e)/D, (H+e)/D
    lam = k*r/(ell*s)
    return r, s, lam, 1+a-1/lam, 1+b-lam


def energy(matrix):
    return np.vdot(matrix, matrix) / matrix.shape[0]


def risk(A, C, a, b):
    return energy(A+C-np.eye(len(A))) + a*energy(A) + b*energy(C)


def block_features(d):
    """Coefficient rows in each native grouping, stacked over all block pairs."""
    dots, minors = [], []
    for i in range(0, d, 4):
        for j in range(0, d, 4):
            T = np.zeros((d, d))
            T[i:i+4, j:j+4] = np.eye(4)/2
            dots.append(T.ravel())
            for l in range(4):
                for k in range(l):
                    T = np.zeros((d, d))
                    T[i+k, j+l] = 1
                    T[i+l, j+k] = -1
                    minors.append(T.ravel()/sqrt(2))
    return np.stack(dots), np.stack(minors)


def raw_outputs(x, y, z, w):
    """Return the dot and exterior contractions without building projectors."""
    first = second = 0.0
    for i in range(0, len(x), 4):
        xx, zz = x[i:i+4], z[i:i+4]
        for j in range(0, len(y), 4):
            yy, ww = y[j:j+4], w[j:j+4]
            first += (xx @ yy)*(zz @ ww)/4
            for l in range(4):
                for k in range(l):
                    second += ((xx[k]*ww[l] - xx[l]*ww[k])
                               * (zz[k]*yy[l] - zz[l]*yy[k]))/2
    return np.array([first, second])


def allocation_example(rng):
    d, a = 8, 0.01
    zeta = 25/16 + a - a*a
    b = 2*a*a/(zeta + sqrt(zeta*zeta+4*(1+a)*a*a))
    print(f"Gain standard deviations: {sqrt(a):.9%}, {sqrt(b):.9%}")
    dots, minors = block_features(d)
    P, Q = dots.T @ dots, minors.T @ minors
    for _ in range(16):
        x, y, z, w = rng.normal(size=(4, d))
        direct = raw_outputs(x, y, z, w)
        matrix = [np.kron(x, y) @ R @ np.kron(z, w)
                  for R in (P, transpose_second(Q, d, d))]
        np.testing.assert_allclose(direct, matrix, atol=1e-12)
        np.testing.assert_allclose(4*direct[0]+2*direct[1], (x @ z)*(y @ w),
                                   atol=1e-12)

    N = d*d
    total = 7*N//16
    bounds = [lower_bound(m/N, (total-m)/N, a, b) for m in range(total+1)]
    assert np.argmin(bounds) == N//16
    np.testing.assert_allclose(min(bounds), a-b)
    for m, n, left, right in [(4, 24, P, Q), (24, 4, Q, P)]:
        u, v = m/N, n/N
        r, s, *_ = calibration(u, v, a, b)
        R = risk(left*(r/u), transpose_second(right, d, d)*(s/v), a, b)
        np.testing.assert_allclose(R, bounds[m], atol=1e-14)
        print(f"Widths ({m:2}, {n:2}): RMSE {sqrt(R):.6%}, "
              f"branch multipliers {r/u:.8f}, {s/v:.8f}")
    print(f"Widths (14, 14): RMSE at least {sqrt(bounds[14]):.6%}")


def square_identity(rng):
    p, q, m, n = 3, 5, 2, 6
    N = p*q
    u, v, a, b = m/N, n/N, 0.04, 0.01
    r_star, s_star, lam, c1, c2 = calibration(u, v, a, b)
    k, ell = sqrt((1-u)/u), sqrt((1-v)/v)
    I = np.eye(N)
    largest = 0.0
    for _ in range(64):
        U, _ = np.linalg.qr(rng.normal(size=(N, m)))
        V, _ = np.linalg.qr(rng.normal(size=(N, n)))
        P, Q = U @ U.T, V @ V.T
        A = U @ rng.normal(size=(m, N))
        C = transpose_second(V @ rng.normal(size=(n, N)), p, q)
        r, s = np.trace(A)/N, np.trace(C)/N
        gap = risk(A, C, a, b) - lower_bound(u, v, a, b)
        terms = [
            energy((A-r*I)/sqrt(lam) + sqrt(lam)*(C-s*I)),
            c1*energy(A-r*P/u),
            c2*energy(C-s*transpose_second(Q, p, q)/v),
            (r-r_star+s-s_star)**2,
            (a+c1*k*k)*(r-r_star)**2,
            (b+c2*ell*ell)*(s-s_star)**2,
        ]
        largest = max(largest, abs(gap - sum(terms)))
    print(f"Largest absolute discrepancy in the excess-risk identity: {largest:.2g}")
    assert largest < 1e-12


def narrow_penalty(p, q, m, n, a, b):
    """Additional lower bound on MSE from the small-rank obstruction."""
    N = p*q
    u, v = m/N, n/N
    nu = sqrt(u*(1-u)/(v*(1-v)))
    alpha, beta = u+nu*v, u-nu*(1-v)
    h = alpha + beta
    K = sqrt(m)+max(abs(alpha), abs(beta))
    T = (abs(h)*max(0.0, sqrt(m)-m*m/sqrt(N))
         / (1+abs(h)*m*(sqrt(p)+sqrt(q))/(2*(1-h))))
    r, s, lam, c1, c2 = calibration(u, v, a, b)
    k, ell = sqrt((1-u)/u), sqrt((1-v)/v)
    return k*ell*r*s/(1+1/(lam*c1)+lam/c2) * (T/K)**2/(N*u*(1-u))


if __name__ == "__main__":
    random = np.random.default_rng(104729)
    allocation_example(random)
    square_identity(random)
    print("Extra MSE bound at p=q=16, m=n=2 and a=b=0.01:",
          f"{narrow_penalty(16, 16, 2, 2, 0.01, 0.01):.8g}")
