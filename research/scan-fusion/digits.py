"""Same product kernel with one or two input pairings. Run with optdigits.tra."""
import argparse
import csv
import time
import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits


def kernel(a,b):
    dif = (a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T
    return np.exp(-1.5*np.maximum(0.,dif))


def features(fit, values, width):
    # Nyström feature map, uncentered. Same landmarks for top and bottom.
    vals, vecs = np.linalg.eigh(kernel(fit,fit))
    ids = np.argsort(-vals)[:width]
    return kernel(values,fit)@(vecs[:,ids]/np.sqrt(vals[ids])), vals[ids]


def order(s):
    prod = np.outer(s,s)
    i,j = np.unravel_index(np.argsort(-prod.ravel(),kind="stable"),prod.shape)
    return i,j


def symmetric_top(s,budget):
    i,j=order(s)
    p=s[i]*s[j]
    size=int(np.searchsorted(-p,-p[budget-1],side="right"))
    return i[:size],j[:size]


def routes(i,j,dim):
    mask = np.zeros((dim,dim),bool)
    mask[i,j] = True
    assert np.array_equal(mask,mask.T)
    lens = mask.sum(1)
    assert np.array_equal(mask,np.arange(dim)[None,:]<lens[:,None])
    lengths = np.unique(lens[lens>0])
    left = np.asarray([lens==l for l in lengths],float).T
    right = np.asarray([np.arange(dim)<l for l in lengths],float).T
    assert np.array_equal(left@right.T,mask)
    a,b=i[i<j],j[i<j]
    return left,right,a,b


def direct(x,y,z,w,i,j):
    return ((x[:,i]*y[:,j])*(z[:,i]*w[:,j])).sum(1)


def two(x,y,z,w,factors):
    left,right,i,j=factors
    h = (((x*y)@left)*((z*w)@right)).sum(1)
    v = ((x[:,i]*w[:,j]-x[:,j]*w[:,i])*(z[:,i]*y[:,j]-z[:,j]*y[:,i])).sum(1)
    return h,v


def micros(func,n):
    times=[]
    for _ in range(6):
        start = time.perf_counter()
        func()
        times.append((time.perf_counter()-start)*1e6/n)
    return float(np.median(times[1:]))


def main(path):
    train = np.loadtxt(path,delimiter=',')
    xt,yt=load_digits(return_X_y=True)
    X=np.vstack((train[:,:-1],xt))
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    n=len(train)
    labels=train[:,-1].astype(int)
    rng=np.random.default_rng(238)
    top,bottom=np.split(X,2,axis=1)
    pool=np.vstack([top[:n],bottom[:n]])
    fit=pool[rng.choice(len(pool),1024,replace=False)]
    f,s=features(fit,np.vstack((top,bottom)),128)
    a,b=np.split(f,2)
    joint,js=features(X[rng.choice(n,1024,replace=False)],X,768)
    target=kernel(X[n:],X[:n])
    testnorm=np.linalg.norm(target)
    def metrics(mat):
        return np.linalg.norm(target-mat)/testnorm, np.sum(labels[mat.argmax(1)]==yt)
    def prod(i,j):
        return (a[n:,i]*b[n:,j])@(a[:n,i]*b[:n,j]).T
    print('Exact correct',metrics(target)[1],'of',len(yt))
    q=rng.integers(n,len(X),2048)
    t=rng.integers(n,size=len(q))
    x,y,z,w=a[q],b[q],a[t],b[t]
    rows=[]
    rank_i,rank_j=order(s)
    for budget in (8,16,32,64,128,256,512,1024):
        i,j=symmetric_top(s,budget)
        L,R,k,l=factors=routes(i,j,len(s))
        cost=L.shape[1]+len(k)
        T=prod(i,j)
        H=((a[n:]*b[n:])@L)@((a[:n]*b[:n])@R).T
        H2,V2=two(x,y,z,w,factors)
        direct_scores=direct(x,y,z,w,i,j)
        err=max(abs(direct_scores-H2-V2))
        assert err < 1e-11 and np.max(abs(H[q-n,t]-H2))<1e-11
        energy=((H**2).sum()+((T-H)**2).sum())/(T**2).sum()
        hf,acc=metrics(T)
        one,oa=metrics(prod(rank_i[:cost],rank_j[:cost]))
        learned,la=metrics(joint[n:,:cost]@joint[:n,:cost].T)
        # Explicit local feature evaluation for distinct routes on aligned pairs.
        us=micros(lambda:two(x,y,z,w,factors),len(q))
        single=micros(lambda:direct(x,y,z,w,i,j),len(q))
        fast=micros(lambda:(x*z).sum(1)*(y*w).sum(1),len(q))
        row=dict(threshold=budget,single_rank=len(i),horizontal=L.shape[1],
            vertical=len(k),total=cost,max_discrepancy=err,energy=energy,
            two_error=hf,two_correct=acc,one_error=one,one_correct=oa,
            joint_error=learned,joint_correct=la,two_us=us,single_us=single,
            unrestricted_us=fast)
        rows.append(row)
        print(row,flush=True)
    with open("digits.csv","w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('train')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.train)
