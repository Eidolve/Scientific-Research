"""Fit indexed proposal distributions for k iid slots using exact rejection loss."""
from pathlib import Path
import argparse
import time
import numpy as np
from language import Transformer, corpus, softmax
from experiment import trigram, save


def rejection(p, q, k, gradient=False):
    # All probabilities in this experiment are positive. Include the empty cut.
    order = np.argsort(p/q, axis=1, kind='stable')
    x = np.cumsum(np.take_along_axis(q, order, axis=1), axis=1)
    diff = x**k - np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
    diff[:, -1] = 0.0  # the full cut has exact value zero
    i = np.arange(len(p))
    j = np.argmax(diff, axis=1)
    loss = diff[i, j]
    if not gradient:
        return loss
    slope = k*x[i, j]**(k-1)*(loss > 0)
    g = np.empty_like(q)
    np.put_along_axis(g, order, slope[:, None]*(np.arange(q.shape[1]) <= j[:, None]), axis=1)
    return loss, g


def teach(data, model, n, seed):
    v = model.w['out'].shape[1]
    start = np.random.default_rng(seed).choice(len(data)-model.context, n, replace=False)
    window = data[start[:,None]+np.arange(model.context+1)]
    y = window[:, -1]
    group = window[:, -3]*v+window[:, -2]
    scores = np.concatenate([model.forward(batch[:, :-1]) for batch in np.array_split(window,n//32)])
    return softmax(scores.astype(float)), group, y


def group_sum(arr, idx, rows):
    out = np.zeros((rows, arr.shape[1]))
    np.add.at(out, idx, arr)
    return out


def fit(p, idx, base, k, epochs=80):
    # Time-averaged entropic mirror descent on mean rejection within each group.
    rows = len(base)
    freq = np.bincount(idx, minlength=rows)[:,None]
    q = base.copy()
    avg = np.zeros_like(q)
    for step in range(epochs):
        _, g = rejection(p,q[idx],k,True)
        grad = group_sum(g,idx,rows)/np.maximum(freq,1.)
        avg += q
        q = softmax(np.log(q) - 3*grad/(1+step)**.5)
    return avg/epochs


def evaluate(data, table, k):
    p, idx, y = data
    q = table[idx]
    r = p.copy()
    for _ in range(k):
        r = np.maximum(0., r-r.sum(1,keepdims=True)*q)
    return dict(hit=1-rejection(p,q,k).mean(), recursive=1-r.sum(1).mean(),
                hit1=np.minimum(p,q).sum(1).mean(), distinct=(1-(1-q)**k).sum(1).mean(),
                nll=-np.log(q[np.arange(len(y)),y]).mean())


def trial(text, models, seed, k=4):
    alphabet, train, val, test = corpus(text)
    v = len(alphabet)
    model = Transformer(v)
    with np.load(Path(models)/f'model{seed}.npz') as f:
        model.w = dict(f)
    tic = time.perf_counter()
    p, idx, _ = teach(train,model,24576,123)
    dev = teach(val,model,4096,101)
    held = teach(test,model,4096,100)
    print('Teacher seconds', time.perf_counter()-tic, flush=True)
    base = trigram(train,v).reshape(-1,v)
    rows = len(base)
    count = np.bincount(idx,minlength=rows)[:,None]
    mean = lambda a: group_sum(a,idx,rows)/np.maximum(count,1)
    root = mean(np.sqrt(p))**2
    proposals = dict(counts=base, forward=mean(p), reverse=softmax(mean(np.log(p))),
                     hellinger=root/np.maximum(root.sum(1,keepdims=True),1e-100))
    tic = time.perf_counter()
    proposals['cut'] = fit(p,idx,base,k)
    print('Cut training seconds', time.perf_counter()-tic, flush=True)
    output = []
    for name, est in proposals.items():
        settings = []
        for strength in ([0] if name=='counts' else [0,4,16,64]):
            mix = np.where(count>0, count/np.maximum(1,count+strength),0)
            blended = mix*est + (1-mix)*base
            for power in [.7,.85,1.,1.15,1.3,1.45]:
                table = softmax(np.log(blended)*power)
                valid_hit = 1-rejection(dev[0],table[dev[1]],k).mean()
                settings.append((valid_hit, strength, power))
                if strength==0 and power==1.:
                    output.append(dict(seed=seed,k=k,method=name,selection='raw',strength=0,
                                       power=power,valid_hit=valid_hit,**evaluate(held,table,k)))
        score,s,t = max(settings)
        mix = np.where(count>0, count/np.maximum(1,count+s),0)
        table = softmax(np.log(mix*est+(1-mix)*base)*t)
        output.append(dict(seed=seed,k=k,method=name,selection='tuned',strength=s,power=t,
                           valid_hit=score,**evaluate(held,table,k)))
        print(output[-1],flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('models')
    parser.add_argument('--seed',type=int)
    args = parser.parse_args()
    if args.seed is not None:
        save(f'distill{args.seed}.csv',trial(args.text,args.models,args.seed))
    else:
        save('distill.csv',[r for s in (10,11,12) for r in trial(args.text,args.models,s)])
