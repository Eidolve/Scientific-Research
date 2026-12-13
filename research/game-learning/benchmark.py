"""Run from this directory. The evaluator keeps the true payoff outside each learner."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from time import perf_counter
from pathlib import Path
import numpy as np
from leduc import game, evaluate, solve, play
from probes import Oracle, recover, one_sided


def record(writer, players, truth, label, method, calls, seconds, plans, estimate=None,
           noise=0., seed=0):
    gap, value = evaluate(players, truth, *plans)
    relative = "" if estimate is None else np.linalg.norm((estimate-truth).data) / np.linalg.norm(truth.data)
    writer.writerow([label, method, *calls, noise, seed, gap, value, relative, seconds])


def identify(writer, players, edges, truth, label, method, noise, seed):
    oracle = Oracle(truth, noise, seed)
    start = perf_counter()
    if method in ("one-sided", "random-one-sided"):
        B = one_sided(players, edges, oracle, None if method == "one-sided" else seed)
    else:
        B = recover(players, edges, oracle, seed if method == "random" else None,
                    joint=method != "leaves", balanced=method == "balanced")
    plans = solve(players, B)
    elapsed = perf_counter() - start
    record(writer, players, truth, label, method, oracle.calls, elapsed, plans, B, noise, seed)


def run():
    # Warm the LP implementation once, independent of the timed tasks.
    p, _, A = game(3)
    solve(p, A)
    with Path("results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["game", "method", "row_calls", "col_calls", "noise_sd", "seed",
                         "duality_gap", "value", "relative_matrix_error", "seconds"])
        for R, transfer in ((3, None), (5, None), (9, None), (3, 10), (5, 10), (9, 10)):
            players, edges, A = game(R, transfer)
            label = f"R{R}" + ("-transfer" if transfer is not None else "")
            print(label, A.shape, len(edges), flush=True)
            for method in ("fp", "cfr+", "pcfr+"):
                oracle = Oracle(A)
                seconds = 0.
                tick = perf_counter()
                for t, pair in enumerate(play(players, oracle, method, 1024), 1):
                    if t in (R, 32, 256, 1024):
                        seconds += perf_counter()-tick
                        record(writer, players, A, label, method, oracle.calls, seconds, pair)
                        tick = perf_counter()
            for _ in range(3):
                tick = perf_counter()
                pair = solve(players, A)
                elapsed = perf_counter()-tick
                record(writer, players, A, label, "known-LP", (0, 0), elapsed, pair)
                for method in ("coded", "one-sided"):
                    identify(writer, players, edges, A, label, method, 0., 0)
            if R in (3, 5) and transfer is None:
                for seed in range(20):
                    for method in ("coded", "leaves", "random", "one-sided", "random-one-sided"):
                        identify(writer, players, edges, A, label, method, 1e-6, seed)
            stream.flush()


if __name__ == "__main__":
    run()
    # Keep the allocation experiment separate from the common design comparisons.
    with Path("results.csv").open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for R in (3, 5):
            p, edges, A = game(R)
            for seed in range(20):
                identify(writer, p, edges, A, f"R{R}", "balanced", 1e-6, seed)
