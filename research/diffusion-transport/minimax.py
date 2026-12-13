"""Four-query schedules, refined at candidate alternating modes.

Only the search uses floating point. All endpoints and weights entering
bound() are decimal rationals and all inequalities there use integers.
"""
from math import isqrt
import csv
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
D = 10**50
OUT = 10**30

# Candidate modes from an exchange search. The seeds are relative nodes
# and relative weights. The resulting bounds need no search assumptions.
SEEDS = {
    "0.7": ([3,4,5,6,7,9,12,17,25], [.25664,.5582,.81304,.96415],
            [.29222,.29229,.20817,.09187]),
    "0.9": ([3,4,5,6,9,13,20,32,54], [.33460,.65679,.87303,.97771],
            [.34806,.27705,.15618,.05837]),
    "0.97": ([3,4,5,8,13,21,36,65,128], [.42028,.74909,.92159,.98771],
             [.39616,.24801,.10806,.03308]),
    "0.995": ([3,4,6,11,21,41,84,182,455], [.52468,.84232,.96253,.99523],
              [.43695,.20033,.06118,.01352]),
    "1": ([3,4,9,20,51,143,462,1993,11999], [.66331,.93284,.99186,.99957],
          [.45297,.12460,.01959,.00163]),
}


def refine(end):
    modes, nodes, weights = SEEDS[end]
    with mp.workdps(80):
        t = mp.mpf(end)

        def equations(*z):
            return [t**n/mp.sqrt(n) - mp.sqrt(n)*sum(
                    z[i+4]*z[i]**(n-1) for i in range(4))
                    - (-1)**j*z[-1] for j, n in enumerate(modes)]

        result = mp.findroot(equations, [v*t for v in nodes+weights]+[0],
                             tol=mp.mpf('1e-65'))
        values = [int(mp.nint(v*D)) for v in result]
        return int(mp.nint(t*D)), values[:4], values[4:8]


def bound(t, nodes, weights, modes):
    """Enclose optimum times OUT. All arguments except modes use scale D."""
    assert all(0 < x <= t <= D for x in nodes) and all(0 < w <= D for w in weights)
    # Bound n=3,...,N. Powers are repeatedly rounded down at scale D,
    # so the error in the nth power is < n/D. For n>N use monotonicity.
    N = 40000
    assert all((N+2)*x*x <= (N+1)*D*D for x in nodes)
    powers = [D]*4
    target = D
    a, b, j = OUT, 0, 0
    for n in range(1,N+1):
        target = target * t // D
        if n >= 3:
            lo = target*D - n*sum(w*(p+n-1) for w,p in zip(weights,powers))
            hi = (target+n)*D - n*sum(w*p for w,p in zip(weights,powers))
            b = max(b, 1 + isqrt((max(-lo,hi)*OUT)**2 // (n*D**4)))
            if j<len(modes) and n == modes[j]:
                margin = lo if j%2 == 0 else -hi
                assert margin>0
                a = min(a, isqrt((margin*OUT)**2 // (n*D**4)))
                j += 1
        powers = [p*x//D for p,x in zip(powers,nodes)]
    # Triangle bound at n=N+1, with t^(N+1) <= t^N.
    n = N+1
    tail = (target+N)*D + n*sum(w*(p+N) for w,p in zip(weights,powers))
    assert j == len(modes) == 9 and (tail*OUT)**2 < n*(b*D**2)**2
    assert 0 <= b-a <= 2
    return a, b


def decimal(x, scale):
    return f"{x//scale}.{x%scale:0{len(str(scale))-1}d}"


def run():
    with (HERE/"schedules.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["T","lower","upper","modes","t1","t2","t3","t4","b1","b2","b3","b4"])
        for tag, (modes, _, _) in SEEDS.items():
            t, x, w = refine(tag)
            a, b = bound(t,x,w,modes)
            writer.writerow([tag, decimal(a,OUT), decimal(b,OUT)," ".join(map(str,modes)),
                             *[decimal(v,D) for v in x+w]])
            print(tag,decimal(a,OUT),decimal(b,OUT))


if __name__=="__main__":
    run()
