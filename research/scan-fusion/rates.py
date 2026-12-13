"""Two identical binary squared spectra. Error exponent by monotone bracketing."""
from math import log2, sqrt
import csv
import numpy as np
from scipy.special import xlogy


def entropy(x):
    return -(xlogy(x,x)+xlogy(1-x,1-x))/np.log(2)


def relative(x,p):
    return -entropy(x)-x*np.log2(p)-(1-x)*np.log2(1-p)


def inverse(h):
    lo=np.zeros_like(h)
    hi=lo+0.5
    for _ in range(55):
        mid=(lo+hi)/2
        left=entropy(mid)<h
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return (lo+hi)/2


def enclose(p,z,steps):
    # Equal rank rate sqrt(2) H(z). By symmetry x<=y. At optimum x,y in [p,1/2].
    assert p<z<0.5
    rate=sqrt(2)*entropy(z)
    start=max(p,float(inverse(np.sqrt(max(0.,rate**2-1)))))
    x=np.linspace(start,z,steps+1)
    y=inverse(np.sqrt(np.clip(rate**2-entropy(x)**2,0.,1.)))
    dx,dy=relative(x,p),relative(y,p)
    j=np.argmin(dx+dy)
    return dict(p=p,z=z,rate=rate,diagonal_exponent=2*relative(z,p),
                lower=min(dx[:-1]+dy[1:]),upper=dx[j]+dy[j],
                best_grid_x=x[j],best_grid_y=y[j])


def visual(side,cosine):
    # Direct correlation inequality, with one additional bit for the two summands.
    penalty=2*sqrt(2)*(1+log2(1/cosine**2))
    # Lower bound from moving the two cut centers toward the opposite clusters.
    bits=side**2/4
    t=np.linspace(1e-6,1/sqrt(2),50000)
    moved=np.sqrt(1+t*t-sqrt(2)*t)
    lb=np.max((4*bits*(1-moved)-penalty)/(2*t))
    return lb


if __name__ == '__main__':
    rows=[enclose(p,x,32768) for p in (2**-16,.01,.1)
          for x in (1/128,1/32,1/16,1/8,.2,.33,.45) if p<x]
    with open("rates.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for n in (16,32,64,128):
        print(n, "log2 maximum width lower bound at cosine .8",visual(n,.8))
    print("Example R",sqrt(2)*entropy(1/32),"R increase",entropy(.0494)-sqrt(2)*entropy(1/32))
