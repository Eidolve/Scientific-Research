"""Learn ten scalar weights, or three preserving the first ordered moments.

Fit on independent digit trajectories. Transfer directly to WDBC.
"""
import csv

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from solver import coefficients
from experiment import HERE, EmpiricalFlow, rk4

X, A = coefficients()
I, J = np.tril_indices(5, -1, m=4)
START = A[I, J]
OUT = A[-1]


def free_directions():
    # Hold terminal weights fixed, preserve p+q <= 1 of the pair moments.
    i, j = I[:6], J[:6]
    equations = [OUT[i]*X[i]**(2+p)*X[j]**(2+q) for p, q in [(0, 0), (1, 0), (0, 1)]]
    return np.pad(null_space(equations), ((0, 4), (0, 0)))


def apply(flow, z, end, params, derivative=False):
    """Forward-mode differentiation through the four posterior calls."""
    mat = np.zeros_like(A)
    mat[I, J] = params
    vel = []
    diff = []
    for i in range(5):
        y = z + end*sum(mat[i,j]*vel[j] for j in range(i))
        if derivative:
            jac = np.zeros((*z.shape, len(params)))
            for j in range(i):
                jac[:, :, i*(i-1)//2+j] += end*vel[j]
                jac += end*mat[i,j]*diff[j]
        if i == 4:
            return (y, jac) if derivative else y
        t = end * X[i]
        var = 1 - t*t
        w = (t * (y @ flow.z.T) - t*t*flow.energy) / var
        w -= w.max(1, keepdims=True)
        np.exp(w, out=w)
        w /= w.sum(1, keepdims=True)
        mean = w @ flow.z
        vel.append((mean - t*y)/var)
        if derivative:
            if i == 0:
                diff.append(jac)
                continue
            # dm/dy = t Cov(Z | y) / var.
            m2 = w @ flow.pairs
            cov = m2.reshape(len(z), z.shape[1], z.shape[1]) - mean[:, :, None]*mean[:, None, :]
            diff.append(t*((cov @ jac)/var - jac)/var)


def train(flow, z, ref, end, basis):
    cached = {}

    def evaluate(x):
        if "x" not in cached or not np.array_equal(cached["x"], x):
            pred, jac = apply(flow, z, end, START + basis @ x, True)
            cached.update(x=x.copy(), residual=(pred-ref).ravel(),
                          jac=jac.reshape(-1, 10) @ basis)
        return cached

    fit = least_squares(lambda x: evaluate(x)["residual"], np.zeros(basis.shape[1]),
                        jac=lambda x: evaluate(x)["jac"], max_nfev=16,
                        gtol=1e-12, xtol=1e-10, ftol=1e-10)
    return START + basis @ fit.x, fit.nfev


def run():
    digits = EmpiricalFlow("digits")
    wdbc = EmpiricalFlow("wdbc")
    digits.pairs = (digits.z[:, :, None]*digits.z[:, None, :]).reshape(len(digits.z), -1)
    train_noise = np.random.default_rng(5182).standard_normal((256, 12))
    with (HERE / "transfer.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["end", "method", "fit_evaluations", "train_rms", "digits_rms",
                      "wdbc_rms"] + [f"a_{i}_{j}" for i, j in zip(I,J)])
        for end in (.7, .9, .97, .995):
            teacher = rk4(digits, train_noise, end, 32, "angle")
            params = {"fixed": (START, 0),
                      "retain": train(digits, train_noise, teacher, end, free_directions()),
                      "free": train(digits, train_noise, teacher, end, np.eye(10))}
            scores = {k: [] for k in params}
            for flow in (digits, wdbc):
                seeds = np.random.default_rng(60271).standard_normal((1536, flow.z.shape[1]))
                err = {k: [] for k in params}
                for block in np.array_split(seeds, 12):
                    ref = rk4(flow, block, end, 32, "angle")
                    for k, (theta, _) in params.items():
                        err[k].append(((apply(flow, block, end, theta)-ref)**2).mean())
                for k in params:
                    scores[k].append(np.mean(err[k])**.5)
            for k, (theta, steps) in params.items():
                train_err = ((apply(digits, train_noise, end, theta)-teacher)**2).mean()**.5
                out.writerow([end, k, steps, train_err, *scores[k], *theta])
                print(end, k, train_err, *scores[k], flush=True)
            file.flush()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
