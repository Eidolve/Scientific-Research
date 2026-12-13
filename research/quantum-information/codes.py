"""Exact high-distance EA stabilizer constructions. Run with --help for examples."""

from argparse import ArgumentParser
from itertools import combinations, product
from math import comb, isqrt


def modulus(p, e):
    """Find a monic irreducible polynomial by trial division (low terms first)."""
    if e == 1:
        return (0, 1)

    def divides(f, g):
        remainder = list(f)
        degree = len(g) - 1
        for i in range(e - degree, -1, -1):
            lead = remainder[i + degree]
            for j, value in enumerate(g):
                remainder[i+j] = (remainder[i+j] - lead * value) % p
        return not any(remainder)

    for coeff in product(range(p), repeat=e):
        if not coeff[0]:
            continue
        f = coeff + (1,)
        if not any(divides(f, g + (1,)) for d in range(1, e // 2 + 1)
                   for g in product(range(p), repeat=d)):
            return f


class Field:
    """Table arithmetic for small prime powers, encoded as base-p integers."""

    def __init__(self, q):
        if q < 2:
            raise ValueError("q must be a prime power")
        p = next((i for i in range(2, isqrt(q)+1) if q % i == 0), q)
        e, rest = 0, q
        while rest % p == 0:
            rest //= p
            e += 1
        if rest != 1:
            raise ValueError("q must be a prime power")
        self.q, self.p, self.f = q, p, modulus(p, e)
        digits = [[x // p**j % p for j in range(e)] for x in range(q)]

        def encode(coeff):
            return sum((v % p) * p**j for j, v in enumerate(coeff))

        def multiply(x, y):
            z = [0] * (2*e - 1)
            for i, a in enumerate(x):
                for j, b in enumerate(y):
                    z[i+j] += a*b
            for i in range(e-2, -1, -1):
                for j, a in enumerate(self.f):
                    z[i+j] -= a * z[i+e]
            return encode(z[:e])

        self.add = [[encode(a+b for a, b in zip(x, y)) for y in digits] for x in digits]
        self.mul = [[multiply(x, y) for y in digits] for x in digits]
        self.neg = [row.index(0) for row in self.add]
        self.inv = [0] + [row.index(1) for row in self.mul[1:]]

    def reduce(self, rows):
        """Return the reduced row basis and pivot columns."""
        a = [list(row) for row in rows if any(row)]
        pivots = []
        if not a:
            return [], []
        for j in range(len(a[0])):
            i = len(pivots)
            t = next((s for s in range(i, len(a)) if a[s][j]), None)
            if t is None:
                continue
            a[i], a[t] = a[t], a[i]
            scale = self.mul[self.inv[a[i][j]]]
            a[i] = [scale[x] for x in a[i]]
            for s, row in enumerate(a):
                if s != i and row[j]:
                    scale = self.mul[self.neg[row[j]]]
                    a[s] = [self.add[x][scale[y]] for x, y in zip(row, a[i])]
            pivots.append(j)
            if len(pivots) == len(a):
                break
        return a[:len(pivots)], pivots

    def rank(self, rows):
        return len(self.reduce(rows)[1])

    def kernel(self, rows):
        reduced, pivots = self.reduce(rows)
        width = len(rows[0])
        basis = []
        for j in range(width):
            if j not in pivots:
                v = [0] * width
                v[j] = 1
                for row, i in zip(reduced, pivots):
                    v[i] = self.neg[row[j]]
                basis.append(v)
        return basis

    def dot(self, a, b):
        z = 0
        for x, y in zip(a, b):
            z = self.add[z][self.mul[x][y]]
        return z

    def gram(self, rows):
        dual = [[v[i+1] if i % 2 == 0 else self.neg[v[i-1]]
                 for i in range(len(v))] for v in rows]
        return [[self.dot(u, v) for v in dual] for u in rows]


def minimum(q, n, k, s=1):
    """Minimum number of pairs for distance at least n-s, or None if impossible."""
    if n < 2 or k < 1:
        raise ValueError("require n >= 2, k >= 1")
    if s < 0 or (s != 1 and (n < 2*s+2 or k != 1)):
        raise ValueError("use s=1 or s>=0 with k=1 and n>=2*s+2")
    if s == 0:
        return None if q == 2 and n % 2 == 0 else n-1
    if s >= 2:
        M = (q+1)*s
        if n <= M:
            return 1
        if n < M+q:
            return n-M+1
        if n == M+q:
            return q
        return n-M-1 + int(q == 2 and (n-M) % 2 == 0)
    if k >= 2:
        return n-2 if k == 2 and n <= (3 if q == 2 else q*q+1) else None
    if n == 2:
        return 0
    if q == 2:
        return 1 if n <= 4 else n-4 + n % 2
    if n == 3:
        return 0
    if n < 2*q:
        return max(1, n-q)
    return n-q-1 if n <= 2*q+1 else n-q-2


def one_qudit(F, n, zeros):
    """Rows of a normalizer basis, ordered by (x_1,z_1,...,x_n,z_n)."""
    q = F.q
    if zeros == 0:
        value = next(a for a in range(1, q) if F.add[(n-1) % F.p][a])
        return [[1, 0]*n, [0, 1]*(n-1) + [0, value]]
    if n == 2:
        return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    if n == 3 and q > 2:
        b = next(t for t in range(1, q) if F.add[1][t])
        d = [1, b, F.neg[F.add[1][b]]]
        return F.kernel([[0, d[0], 0, d[1], 0, d[2]], [1, 0, 1, 0, 1, 0]])
    if q == 2 and n == 4:
        return [[bit for s in word for bit in (int(s in "XY"), int(s in "ZY"))]
                for word in ("IXYX", "IZXZ", "XZZX", "ZYYZ")]

    # ell=(s,t), a=(a,b) with determinant a*t-b*s=1.
    directions = [(1, t, 0, F.neg[1]) for t in range(q)] + [(0, 1, 1, 0)]
    u, w = [0]*(2*n), [0]*(2*n)
    radical = []
    r = n-1-minimum(q, n, 1, zeros)
    if r <= (q+1)*zeros-2:
        h = r+2
        value = (1 - (n-h)) % F.p
        for i in range(h):
            s, t, a, b = directions[i // zeros]
            u[2*i:2*i+2] = [F.mul[value][a] if i == 0 else 0, s]
            w[2*i:2*i+2] = [F.mul[value][b] if i == 0 else 0, t]
        for v in F.kernel([u[1:2*h:2], w[1:2*h:2]]):
            row = [0]*(2*n)
            row[:2*h:2] = v
            radical.append(row)
    else:
        prior = (n-r-1) % F.p
        last = next(t for t in range(1, q) if F.add[prior][t])
        h = 0
        for i, (s, t, a, b) in enumerate(directions):
            size = min(zeros, r-i*zeros)
            if size == 0:
                break
            value = last if (i+1)*zeros >= r else 1
            for j in range(h, h+size):
                u[2*j+1], w[2*j+1] = s, t
                row = [0]*(2*n)
                row[2*j], row[2*(h+size)] = 1, F.neg[1]
                radical.append(row)
            h += size
            u[2*h:2*h+2] = [F.mul[value][a], s]
            w[2*h:2*h+2] = [F.mul[value][b], t]
            h += 1
    for i in range(h, n):
        u[2*i], w[2*i+1] = 1, 1
    return [u, w] + radical


def two_qudits(F, n):
    """Spread from a quadratic extension, with nondegenerate total form."""
    q, mul, add, neg = F.q, F.mul, F.add, F.neg
    # theta^2 = a*theta + b, with no root in F.
    a, b = next((a, b) for a, b in product(range(q), repeat=2)
                if all(mul[t][t] != add[mul[a][t]][b] for t in range(q)))
    rows = [[1, 0], [0, 1], [0, 0], [0, 0]]
    for x, y in product(range(q), repeat=2):
        # y_input - (x + y*theta) * x_input, in the basis 1,theta.
        site = [(neg[x], neg[y]), (neg[mul[y][b]], neg[add[x][mul[y][a]]]),
                (1, 0), (0, 1)]
        for scale in range(1, q):
            trial = [row + [mul[scale][s], t] for row, (s, t) in zip(rows, site)]
            if F.rank(F.gram(trial)) == 4:
                rows = trial
                break
        else:
            raise ArithmeticError("no nondegenerate extension")
        if len(rows[0]) == 2*n:
            return rows


def parameters(F, rows, s):
    """Recover k and c from L. Prove exact d=n-s by projection ranks."""
    n = len(rows[0]) // 2
    if F.rank(rows) != len(rows):
        raise ValueError("dependent basis")
    gram = F.gram(rows)
    k = F.rank(gram) // 2
    rad = F.kernel(gram)
    cols = list(zip(*rows))
    rcols = [[F.dot(v, col) for v in rad] for col in cols]

    def increment(sites):
        indices = [2*i+j for i in sites for j in (0, 1)]
        return F.rank([cols[j] for j in indices]) - F.rank([rcols[j] for j in indices])

    for sites in combinations(range(n), s+1):
        if increment(sites) != 2*k:
            raise ValueError(f"projection fails at {sites}")
    if all(increment(sites) == 2*k for sites in combinations(range(n), s)):
        raise ValueError("distance exceeds n-s")
    return n, k, n-s, n-k-len(rad)


def construct(F, n, k, s=1):
    c = minimum(F.q, n, k, s)
    if c is None:
        raise ValueError("no code exists in this linear stabilizer class at the requested parameters")
    rows = one_qudit(F, n, s) if k == 1 else two_qudits(F, n)
    result = parameters(F, rows, s)
    if result != (n, k, n-s, c):
        raise ArithmeticError(result)
    return rows, result


def sweep():
    total = 0
    for q in (2, 3, 4, 5, 7, 8, 9, 11):
        F = Field(q)
        cases = [(n, 1) for n in range(2, 2*q+7)]
        top = 3 if q == 2 else q*q+1
        cases += [(n, 2) for n in sorted({2, 3, top-1, top})]
        for n, k in cases:
            construct(F, n, k)
        print(f"q={q:2d}  {len(cases):2d} constructions  k=1 through n={2*q+6}, k=2 through n={top} (selected)")
        total += len(cases)
        for s in (2, 3):
            if q > 5 or (s == 3 and q > 3):
                continue
            lengths = range(2*s+2, (q+1)*(s+1)+3)
            for n in lengths:
                construct(F, n, 1, s)
            print(f"q={q:2d}  {len(lengths):2d} constructions  k=1, s={s}, n={min(lengths)} to {max(lengths)}")
            total += len(lengths)
    print(f"{total} exact parameter calculations")


def main():
    parser = ArgumentParser(description=__doc__, epilog="Example: python3 codes.py 4 10 --show")
    parser.add_argument("q", type=int, nargs="?")
    parser.add_argument("n", type=int, nargs="?")
    parser.add_argument("--s", type=int, default=1, help="target distance n-s")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--show", action="store_true", help="print the normalizer basis")
    parser.add_argument("--sweep", action="store_true", help="exercise all construction regimes")
    args = parser.parse_args()
    if args.sweep:
        return sweep()
    if args.q is None or args.n is None:
        parser.error("provide q n or --sweep")
    try:
        F = Field(args.q)
        rows, (n, k, d, c) = construct(F, args.n, args.k, args.s)
    except ValueError as error:
        parser.error(str(error))
    print(f"[[{n},{k},{d};{c}]]_{F.q}   {comb(n, args.s+1)} recovery sets checked")
    if args.show:
        print(f"p={F.p}, polynomial coefficients={F.f} (low to high)")
        for row in rows:
            print(*row)


if __name__ == "__main__":
    main()
