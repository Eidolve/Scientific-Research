"""Hit retention after quantizing the ratio order on held-out target laws."""
from pathlib import Path
import argparse
import ctypes as ct
import numpy as np
from distill import teach, rejection
from language import Transformer, corpus
from experiment import save, trigram


def assess(lib, p, q, k, seed, bins):
    f = ct.CDLL(str(Path(lib).resolve())).verify_binned
    f.argtypes = [ct.c_int, ct.c_int]+[ct.c_void_p]*5+[ct.POINTER(ct.c_int)]
    f.restype = ct.c_int
    rng = np.random.default_rng(seed)
    n, v = p.shape
    flag = ct.c_int()
    draws = rng.random((n,k))
    uniforms = rng.random((n,k+2))
    b = np.empty_like(p)
    opt = 1-rejection(p,q,k)
    hits = keeps = 0
    for a, d, w, u, x in zip(p,q,b,uniforms,draws):
        ids = np.minimum(v-1,np.searchsorted(d.cumsum(),x,side='right')).astype('i')
        token = f(v,k,a.ctypes.data,d.ctypes.data,ids.ctypes.data,u.ctypes.data,w.ctypes.data,
                  ct.byref(flag))
        hits += int(token in ids)
        keeps += flag.value
    keep = np.minimum(p,b).sum(1)
    gap = opt-keep
    assert np.max(np.abs(b.sum(1)-1)) < 1e-11
    assert gap.min() > -1e-11 and gap.max() <= k/(4*bins)+1e-11
    return dict(seed=seed,k=k,bins=bins,contexts=n,optimum=opt.mean(),kept=keep.mean(),
                max_keep_gap=gap.max(),sampled_hits=hits/n,sampled_keeps=keeps/n)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('models')
    parser.add_argument('libdir', help='contains b16.so b64.so b256.so b1024.so')
    args=parser.parse_args()
    alphabet,train,_,test=corpus(args.text)
    v=len(alphabet)
    qt=trigram(train,v).reshape(-1,v)
    results=[]
    for seed in [10,11,12]:
        m=Transformer(v)
        with np.load(Path(args.models)/f'model{seed}.npz') as f:
            m.w=dict(f)
        p,idx,_=teach(test,m,4096,100)
        for k in [4,8]:
            for bins in [16,64,256,1024]:
                path=Path(args.libdir)/f'b{bins}.so'
                results.append(assess(path,p,qt[idx],k,seed,bins))
    save('grouped.csv',results)
