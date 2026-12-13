"""Observed endpoint orders on the empirical digit flow in float64."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiment import EmpiricalFlow, rk4
from solver import generate


def main():
    flow = EmpiricalFlow("digits")
    z = np.random.default_rng(2026).standard_normal((96, 12))
    print("T        ordered      interpolate  frozen")
    old = None
    for t in (.2, .1, .05, .025):
        # Solver error should dominate the integration error of the reference.
        ref = rk4(flow, z, t, 64, "linear")
        err = np.array([np.sqrt(np.mean((generate(flow, z, t, stages=stage)-ref)**2))
                        for stage in ("ordered", "interpolate", "frozen")])
        print(f"{t:<8g}", *(f"{v:11.4e}" for v in err))
        if old is not None:
            print("orders   ", *(f"{v:11.3f}" for v in np.log2(old/err)))
        old = err


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
