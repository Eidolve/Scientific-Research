"""Exact check of the axis weights and diagonal excess bounds. No solver required."""

import csv
from fractions import Fraction as F
from pathlib import Path

D = F(269, 100)


def axes():
    bins, scale = 40, 10_000
    masses = [0] * bins
    lines = [[0] * bins for _ in range(bins)]
    sums = [0] * (2 * bins - 1)
    with Path(__file__).with_name("axis.csv").open() as stream:
        rows = csv.reader(stream)
        next(rows)
        for row in rows:
            i, j, k, value = map(int, row)
            assert 0 <= i < bins and 0 <= j < bins and 0 <= k < bins
            assert value > 0
            assert abs(i + j + 1 - bins) > 1 and abs(i + k + 1 - bins) > 1
            masses[i] += value
            lines[j][k] += value
            sums[i + j] += value
            sums[i + k] += value
    assert all(mass == bins**2 * scale for mass in masses)
    line_max = F(max(map(max, lines)), bins * scale)
    assert line_max <= D
    bisector_max = F(0)
    for r, value in enumerate(sums):
        distance = abs(r + 1 - bins)
        assert value <= D * bins * distance * scale
        if distance:
            bisector_max = max(bisector_max, F(value, bins * distance * scale))
    return line_max, bisector_max


def diagonal():
    # At the lower left corner Q = numerator / denominator.
    steps, scale = 1024, 10**10
    denominator = 12 * steps**3
    strips = [0] * steps
    line = F(0)
    for i in range(steps):
        constant = 4 * steps**3 + (steps + i) ** 3
        load = 0
        for j in range(steps - i):
            numerator = constant + 3 * (steps + i) * j**2
            strips[i + j] += -(-(denominator * scale) // numerator)
            load += -(-(denominator**2 * scale) // numerator**2)
        upper = F(load, steps * scale)
        assert 9 * upper <= 16 * D
        g = F(i + 1, steps)
        line += g**2 * max(0, upper - D) + 2 * g * max(0, 3 * upper / 4 - D)
    bisector = F(0)
    total = 0
    for i in range(steps):
        total += strips[i]
        upper = F(4 * total, steps**2 * scale)
        s = F(steps - i, steps)
        bisector += (2 * s - s**2) * max(0, upper - D)
    return 4 * line / steps, 4 * bisector / steps


if __name__ == "__main__":
    line, bisector = axes()
    print("Axis load bounds", line, bisector)
    line, bisector = diagonal()
    assert line < F(106, 10000) and bisector < F(19741, 10**6)
    coefficient = 2 + (1 - line - bisector) / D
    assert coefficient > F(23604, 10**4)
    print("Diagonal excess bounds", float(line), float(bisector))
    print("Asymptotic coefficient at least", coefficient)
    print("Coefficient rounded to 10 decimals", round(float(coefficient), 10))
