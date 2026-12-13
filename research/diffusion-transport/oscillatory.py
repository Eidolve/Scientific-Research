"""A standardized smooth density with a closed-form CDF and exact velocity."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import erfcx, ndtr
from threadpoolctl import threadpool_limits

from experiment import HERE, rule, stages, integrate, coefficients


def correction(k, x):
    """Integral from -infinity to x of phi(u)[cos(ku) - exp(-k²/2)]."""
    left = -np.abs(x)
    a = (-left + 1j*k) / np.sqrt(2)
    cdf = (np.exp(1j*k*left)*erfcx(a)).real * np.exp(-left**2/2) / 2
    centered = cdf - np.exp(-k*k/2)*ndtr(left)
    return np.where(x<=0, centered, -centered)


class Oscillation:
    def __init__(self, k, eps):
        self.k, self.eps = k, eps
        self.b = k*k*np.exp((1-k*k)/2)

    def __call__(self,x,t):
        k,b = self.k,self.b
        a = np.exp(-(1-t*t)*k*k/2)
        c = np.exp(-(1-t*t)/2)
        den = 1+self.eps*(a*np.cos(k*t*x)-np.exp(-k*k/2)
                          - b*(c*np.cos(t*x)-np.exp(-.5)))
        return self.eps*(-k*a*np.sin(k*t*x)+b*c*np.sin(t*x))/den

    def quantile(self,z):
        # The law is symmetric. Work on the negative half for accurate tails.
        k,b = self.k,self.b
        p = ndtr(-np.abs(z))
        lo,hi = np.full_like(p,-12.),np.zeros_like(p)
        for _ in range(55):
            x = (lo+hi)/2
            y = ndtr(x)+self.eps*(correction(k,x)-b*correction(1,x))
            lo,hi = np.where(y<p,x,lo),np.where(y<p,hi,x)
        return np.where(z<=0,x,-x)


def rows(size):
    with (HERE/"schedules.csv").open() as f:
        end,x,b=rule(list(csv.DictReader(f))[-1])
    assert end==1
    a=stages(x,b)
    schedules={"minimax":(x,a),"parallel":(x,np.vstack((np.zeros((4,4)),b))),
               "interpolate":coefficients(4,"interpolate"),"ordered":coefficients(4)}
    z=np.linspace(-9,9,size,endpoint=False)+9/size
    w=np.exp(-z*z/2)
    w/=w.sum()
    rms=lambda x:np.sqrt(np.dot(w,x*x))
    for eps in (.02,.4):
        for k in (3,6,10,16,24,45,70,108):
            flow=Oscillation(k,eps)
            ref=flow.quantile(z)
            values=[rms(integrate(flow,z,c,m)-ref) for c,m in schedules.values()]
            yield [size,eps,k,rms(ref-z),*values]


if __name__=="__main__":
    with threadpool_limits(limits=1), (HERE/"oscillatory.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["grid","amplitude","frequency","true_displacement",
                         "minimax","parallel","interpolate","ordered"])
        for size in (12000,24000):
            writer.writerows(rows(size))
