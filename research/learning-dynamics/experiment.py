"""Paired numerical integration on Gaussian-smoothed empirical distributions."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from solver import generate

HERE = Path(__file__).resolve().parent


class EmpiricalFlow:
    """Exact posterior and deterministic velocity of X_t=tZ+sqrt(1-t²)G."""
    def __init__(self, name):
        if name == "digits":
            data = load_digits().data
            dim = 12
        elif name == "wdbc":
            data = load_breast_cancer().data
            data = (data - data.mean(0)) / data.std(0)
            dim = 10
        z = PCA(dim, whiten=True, svd_solver="full").fit_transform(data)
        self.z = np.ascontiguousarray(z * np.sqrt(len(z) / (len(z)-1)))
        self.energy = (self.z**2).sum(1) / 2

    def posterior(self, x, t):
        w = (t * (x @ self.z.T) - t*t*self.energy) / (1 - t*t)
        w -= w.max(1, keepdims=True)
        np.exp(w, out=w)
        return (w @ self.z) / w.sum(1, keepdims=True)

    def __call__(self, x, t):
        if t == 0:
            return np.zeros_like(x)
        return (self.posterior(x, t) - t*x) / (1 - t*t)


def clock(end, kind):
    if kind == "linear":
        return lambda u: (u * end, end)
    if kind == "angle":
        m = np.arcsin(end)
        return lambda u: (np.sin(m*u), m*np.cos(m*u))
    if kind == "tanh":
        m = np.arctanh(end)
        return lambda u: (np.tanh(m*u), m / np.cosh(m*u)**2)
    raise ValueError(kind)


def rk4(flow, z, end, steps, kind):
    transform = clock(end, kind)

    def velocity(y, u):
        t, dt = transform(u)
        return dt * flow(y, t)

    h, y = 1 / steps, z
    for i in range(steps):
        a = velocity(y, i*h)
        b = velocity(y+h*a/2, (i+.5)*h)
        c = velocity(y+h*b/2, (i+.5)*h)
        d = velocity(y+h*c, (i+1)*h)
        y = y + h*(a+2*b+2*c+d)/6
    return y


def ddim(flow, z, end, kind, second, calls=4):
    """DDIM or DPM-Solver++(2M), using the known zero data mean at t=0."""
    transform = clock(end, kind)
    nodes = np.array([transform(i / (calls+1))[0] for i in range(1, calls+2)])
    y = z * np.sqrt(1 - nodes[0]**2)
    last = None
    for t, u in zip(nodes, nodes[1:]):
        ratio = np.sqrt((1-u*u)/(1-t*t))
        h = np.log(u/(t*ratio))
        m = flow.posterior(y, t)
        pred = m if not second or last is None else m + .5*(h/prev_h)*(m-last)
        y = ratio*y + (u - t*ratio)*pred
        last, prev_h = m, h
    return y


def angular_heun(flow, z, end):
    """Two predictor-corrector steps in variance-preserving angle."""
    y, h = z, np.arcsin(end) / 2
    for i in range(2):
        a = np.cos(i*h) * flow(y, np.sin(i*h))
        b = np.cos((i+1)*h) * flow(y + h*a, np.sin((i+1)*h))
        y = y + h*(a+b)/2
    return y


def samples(flow, z, end):
    yield "ordered", generate(flow, z, end)
    yield "interpolate", generate(flow, z, end, stages="interpolate")
    yield "frozen", generate(flow, z, end, stages="frozen")
    for kind in ("linear", "angle", "tanh"):
        yield "DPM2M-"+kind, ddim(flow, z, end, kind, True)
        yield "DDIM-"+kind, ddim(flow, z, end, kind, False)
        yield "RK4-"+kind, rk4(flow, z, end, 1, kind)
    yield "Heun-angle", angular_heun(flow, z, end)
    yield "reference-32", rk4(flow, z, end, 32, "angle")
    yield "reference-64", rk4(flow, z, end, 64, "angle")


def evaluate(name, end, count=1536):
    flow = EmpiricalFlow(name)
    rng = np.random.default_rng(60271)
    z = rng.standard_normal((count, flow.z.shape[1]))
    results = {}
    for block in np.array_split(z, count // 128):
        for label, x in samples(flow, block, end):
            results.setdefault(label, []).append(x)
    results = {k: np.concatenate(v) for k, v in results.items()}
    ref = results["reference-64"]

    # Fixed Fourier probes of the generated marginal against its exact target.
    omega = rng.standard_normal((flow.z.shape[1], 256))
    omega /= np.linalg.norm(omega, axis=0)
    omega *= np.repeat([1, 2], 128)
    target = ((np.exp(1j*end*(flow.z @ omega))).mean(0)
              * np.exp(-.5*(1-end*end)*(omega**2).sum(0)))

    err = {k: ((v-ref)**2).mean(1) for k, v in results.items()}
    bootstrap = rng.integers(count, size=(1500, count))
    proposed = err["ordered"][bootstrap].mean(1)**.5
    for label, output in results.items():
        delta = proposed - err[label][bootstrap].mean(1)**.5
        lower, upper = np.quantile(delta, [.025, .975])
        diff = np.exp(1j*(output @ omega)).mean(0) - target
        cost = (int(label.split("-")[1])*4-1 if label.startswith("reference")
                else 3 if label.startswith(("RK4", "Heun")) else 4)
        yield (name, end, count, label, cost, np.sqrt(err[label].mean()),
               lower, upper, np.sqrt((np.abs(diff)**2).mean()))


def run():
    with (HERE / "results.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["data", "end", "seeds", "method", "posterior_calls",
                      "rms", "delta_lo", "delta_hi", "fourier_rms"])
        for name in ("digits", "wdbc"):
            for t in (.7, .9, .97, .995):
                start = perf_counter()
                rows = list(evaluate(name, t))
                out.writerows(rows)
                file.flush()
                print(name, t, sorted((round(x[5], 5), x[3]) for x in rows)[:7],
                      round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
