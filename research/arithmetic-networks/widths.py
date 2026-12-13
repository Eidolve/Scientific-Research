"""Finite lower and upper bounds for two-encoder parity models. Python 3."""
from itertools import product
from math import comb, isqrt, log, log2, pi, sin, sqrt


def entropy(*p):
    return -sum(x*log2(x) for x in p if x)


def layouts(k, b):
    return sum(comb(k, j) for j in range(1, b+1, 2))


def lower(k, b, cosine=1., bits=None, d=2):
    """Log-width bound. bits=(fractional bits, wrap exponent, RMS) for binary parity."""
    h = k // b
    rho = sqrt(b) / (k*sin(pi/(2*h)))
    width = 2*k*sin(pi/(2*k)) if b == 1 else 2*sqrt(pi*log(2*k))
    if bits is None:
        penalty = -2*log2(cosine)
    else:
        frac, wrap, error = bits
        a = log2(1+3*error)
        beta = (frac+k)/(frac+wrap)
        t = 1-a-beta
        if d != 2 or wrap <= k or t <= 0:
            raise ValueError("Need binary parity, wrap > k and theta > 0.")
        penalty = entropy(a, beta, t)/t
    load = width*(log2(layouts(k, b)) + penalty)/(2*k*log2(d))
    if load >= 1:
        return 0.
    return k*log2(d)*max(0., (1-load)*rho - sqrt((1-rho*rho)*load*(2-load)))


def residue_interval(k, q):
    """Bounds on log2 width of exact parity modulo 2**q, single switch."""
    if q == 1:
        return 0., 0.
    lo = .5*log2(k)
    for r in range(2, min(q, k//2+1)):
        m = k//r
        lo = max(lo, lower(r, 1, d=m) - log2(m+2))
    if q > k:
        lo = max(lo, lower(k, 1))
    hi = log2(sum(comb(k, t) for t in range(min(k+1, q))))
    if q == 2:
        hi = min(hi, log2(min((k+g-1)//g + 2*g-1 for g in range(1, k+1))))
    return lo, hi


def odd_distinct():
    """Coefficients of prod_{i odd}(1+x^i) via Euler's pentagonal identity."""
    # F(x) Euler(x) = Euler(x^2)^2 / Euler(x^4)
    #                 = sum_{j in Z} (-1)^j x^(2j^2), by Jacobi.
    a = [1]
    pentagon = []
    j = 1
    yield 1
    while True:
        n = len(a)
        if n == j*(3*j-1)//2:
            pentagon.extend([(n, (-1)**(j+1)), (n+j, (-1)**(j+1))])
            j += 1
        r = isqrt(n//2)
        value = 2*(-1)**r if 2*r*r == n else 0
        for offset, sign in pentagon:
            if offset <= n:
                value += a[n-offset]*sign
        a.append(value)
        yield value


def fusion(k, blocks):
    """Pokutta's exact-level upper bound with powers of two block counts."""
    if blocks & (blocks-1) or k % blocks:
        raise ValueError("Use a power of two dividing k.")
    rank = 2**(k//blocks)
    counts = []
    levels = []
    seq = odd_distinct()

    def grow(size):
        while len(counts) <= size:
            counts.append(next(seq))

    h = 1
    for _ in range(blocks.bit_length()-1):
        grow(2*h)
        while counts[2*h] < rank:
            h += 1
            grow(2*h)
        levels.append(h)
        grow(4*h)
        rank = sum(counts[:4*h+1])
    return (blocks-1)+log2(rank), levels


def mod4_circuit(x, y, g):
    """Separate local products, one index for each column or boundary term."""
    h = (len(x)+g-1)//g
    x, y = [list(s)+[0]*(g*h-len(s)) for s in (x,y)]
    a = [x[j*h:(j+1)*h] for j in range(g)]
    b = [y[j*h:(j+1)*h] for j in range(g)]
    z = 1 - 2*sum(sum(col)*sum(row) for col, row in zip(zip(*a), zip(*b)))
    for j in range(1,g):
        z += 2*sum(sum(c)*v for c,v in zip(zip(*a[:j]), b[j]))
        z += 2*sum(sum(c)*v for c,v in zip(zip(*b[:j]), a[j]))
    return z % 4


def check():
    vectors = list(product((0, 1), repeat=7))
    for x, y in product(vectors, repeat=2):
        target = (-1)**sum(a*b for a,b in zip(x,y))
        assert mod4_circuit(x,y,2) == target % 4
    print("Modulo 4, all 16,384 input pairs at k=7 agree.")
    # Check the sine-window lower estimate across all antiperiodic patterns.
    for n in range(2, 11):
        for s in product((-1,1), repeat=n):
            ext = s+tuple(-a for a in s)
            b = sum(x != y for x,y in zip(s,ext[1:]))
            h = n//b
            z = [sin(pi*(j+.5)/h) for j in range(h)]
            norm2 = sum(sum(x*y for x,y in zip(z,ext[j:]))**2 for j in range(n))
            norm2 /= sum(x*x for x in z)
            assert norm2 >= b/sin(pi/(2*h))**2 - 1.e-9
    print("Sine inequality holds for all patterns at lengths 2 through 10.")


if __name__ == "__main__":
    check()
    for k in (512, 768, 1024):
        upper, levels = fusion(k, 16)
        print(f"k={k}, log2 widths: cyclic(cos=.8) >= {lower(k,1,.8):.4f}, "
              f"cyclic(wrapped RMS=.02) >= {lower(k,1,bits=(8,2*k,.02)):.4f}, "
              f"16 blocks exact <= {upper:.4f}, levels {levels}")
    for q in (2,4,8,16,32,64,128,256,512,1025):
        lo, hi = residue_interval(1024,q)
        print(f"q={q}: {lo:.4f} <= log2 M <= {hi:.4f}")
