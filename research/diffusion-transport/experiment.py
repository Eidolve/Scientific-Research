"""Finite-interval response vs nonlinear integration, using the same four queries."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"learning-dynamics"))
from solver import coefficients
# Loading by file path avoids a name collision with this experiment.
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("previous",HERE.parent/"learning-dynamics"/"experiment.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)


def rule(row):
    end = float(row["T"])
    x = np.array([float(row["t"+str(i)]) for i in range(1,5)])
    b = np.array([float(row["b"+str(i)]) for i in range(1,5)])
    return end,x,b


def stages(x,b):
    # Finite-mode LP for the state presented at each intermediate call.
    # The first-order endpoint theorem holds for any of these stage rows.
    a = np.zeros((5,4))
    for i in range(1,4):
        n = np.arange(3, 1+int(28/(-np.log(x[i]))))
        target = x[i]**n / np.sqrt(n)
        m = np.sqrt(n[:,None])*x[None,:i]**(n[:,None]-1)
        ids = np.arange(len(n))
        if len(n)>5000:
            ids = np.unique(np.geomspace(3, n[-1], 250).round().astype(int)-3)
        for _ in range(60):
            matrix = np.vstack((m[ids],-m[ids]))
            res = linprog(np.r_[np.zeros(i),1.],
                          A_ub=np.column_stack((matrix,-np.ones(len(matrix)))),
                          b_ub=np.r_[target[ids],-target[ids]],bounds=(None,None),
                          options={"primal_feasibility_tolerance":1e-10,
                                   "dual_feasibility_tolerance":1e-10})
            if not res.success:
                raise RuntimeError(res.message)
            err = np.abs(m @ res.x[:-1]-target)
            if err.max() <= res.fun + 1e-8:
                break
            ids = np.append(ids,np.argmax(err))
        else:
            raise RuntimeError("stage exchange did not converge")
        a[i,:i] = res.x[:i]
    a[-1] = b
    return a


def residual_rule(end):
    # Gaussian quadrature for t² / sigma(t) dt via orthogonalization.
    c,w = roots_legendre(128)
    t = (1+c)*end/2
    sigma = lambda u: np.sqrt(1-u*u)
    measure = w*t*t/sigma(t)*end/2
    q,_ = np.linalg.qr(np.sqrt(measure[:,None])*t[:,None]**np.arange(4))
    x,_ = np.linalg.eigh((q.T*t) @ q)
    # Integrate the polynomial interpolant of (m_i - t_i z)/t_i²
    # against t² / sigma³ for each partial interval.
    a = np.zeros((5,4))
    for i in range(1,5):
        t = np.r_[x,end][i]
        p = np.arange(2,2+i)[:,None]
        u = (1+c)*t/2
        rhs = (u[None,:]**p / sigma(u)**3) @ w * t*sigma(t)/2
        r = np.linalg.solve(x[None,:i]**p,rhs)
        a[i,:i] = r*sigma(x[:i])**2 + (r*x[:i]) @ a[:i,:i]
    return x,a


def integrate(v,z,x,a):
    vs=[]
    for i in range(5):
        y=z+sum(a[i,j]*vs[j] for j in range(i))
        if i==4:
            return y
        vs.append(v(y,x[i]))


def response(end,x,b):
    n = np.arange(3,40001)
    r = np.abs(end**n/np.sqrt(n)-np.sqrt(n)*(x[None,:]**(n[:,None]-1) @ b))
    return r.max(),n[np.argmax(r)]


def rows(row):
    end,x,b = rule(row)
    schedules={"minimax":(x,stages(x,b)), "residual":residual_rule(end)}
    for label in ("ordered","interpolate"):
        c,a = coefficients(4,label)
        schedules[label] = (end*c,end*a)
    for label,(c,a) in schedules.items():
        print(end,label,"tangent",response(end,c,a[-1]),flush=True)
    for data in ("digits","wdbc"):
        flow=previous.EmpiricalFlow(data)
        rng=np.random.default_rng(14804)
        z=rng.standard_normal((1536,flow.z.shape[1]))
        losses={label:[] for label in schedules}
        for block in np.array_split(z,12):
            target=previous.rk4(flow,block,end,32,"angle")
            for label,(c,a) in schedules.items():
                y=integrate(flow,block,c,a)
                losses[label].extend(np.mean((y-target)**2,axis=1))
        boot=rng.integers(len(z),size=(1200,len(z)))
        rms=lambda label:np.sqrt(np.mean(np.asarray(losses[label])[boot],axis=1))
        base=rms("interpolate")
        for label,(c,a) in schedules.items():
            err=np.sqrt(np.mean(losses[label]))
            delta=np.quantile(rms(label)-base,[.025,.975])
            print(data,end,label,round(err,6),flush=True)
            yield [data,end,label,len(z),*response(end,c,a[-1]),err,*delta]


def run():
    with (HERE/"schedules.csv").open() as file:
        schedules=list(csv.DictReader(file))
    with (HERE/"nonlinear.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["data","T","four_call_rule","draws","linear_norm",
                         "worst_degree","paired_rms","delta_lo","delta_hi"])
        for row in schedules[:-1]:
            writer.writerows(rows(row))
            f.flush()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
