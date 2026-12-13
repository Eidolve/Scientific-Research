"""End-to-end next-character experiments. Run from this directory."""
from pathlib import Path
import argparse
import csv
import ctypes as ct
import time
import numpy as np
from language import Transformer, corpus, softmax

DLL = None


def setup(lib):
    global DLL
    DLL = ct.CDLL(str(Path(lib).resolve()))
    DLL.verify_row.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p]*5 + [ct.POINTER(ct.c_int)]
    DLL.verify_row.restype = ct.c_int


def native(p, q, ids, uniforms):
    # Avoid ctypes allocating pointer type wrappers at every step.
    assert p.shape == q.shape == (len(p),) and uniforms.shape == (len(ids)+2,)
    assert p.dtype == q.dtype == uniforms.dtype == np.float64 and ids.dtype == np.int32
    assert ids.ndim == 1 and all(a.flags.c_contiguous for a in (p,q,ids,uniforms))
    win = np.empty_like(p)
    flag = ct.c_int()
    token = DLL.verify_row(len(p), len(ids), p.ctypes.data, q.ctypes.data, ids.ctypes.data,
                           uniforms.ctypes.data, win.ctypes.data, ct.byref(flag))
    return token, flag.value, win


def trigram(train, n):
    """Counts interpolated with the shorter suffix, strength 5."""
    c = np.bincount((train[:-2]*n+train[1:-1])*n+train[2:], minlength=n**3)
    c = c.reshape(n,n,n).astype(float)
    shorter = np.bincount(train, minlength=n)/len(train)
    for counts in (c.sum(0), c):
        shorter = (counts + 5*shorter)/(counts.sum(-1, keepdims=True)+5)
    return shorter


def save(name, rows):
    with open(name, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def law_stats(model, qtable, test, seed, count=4096):
    starts = np.random.default_rng(100).choice(len(test)-model.context, count, replace=False)
    window = test[starts[:, None]+np.arange(model.context+1)]
    logits = np.concatenate([model.forward(batch[:, :-1])
                             for batch in np.array_split(window, count//32)]).astype(float)
    target = softmax(logits)
    q = qtable[window[:, -3], window[:, -2]]
    loss = -np.log(target[np.arange(count),window[:, -1]]).mean()
    draft_loss = -np.log(q[np.arange(count),window[:, -1]]).mean()
    rng = np.random.default_rng(seed)
    result = []
    for k in (1, 2, 4, 8):
        # Total mass still unaccepted after each round of recursive rejection.
        residual = target.copy()
        for _ in range(k):
            residual = np.maximum(0., residual-q*residual.sum(1, keepdims=True))
        rr = 1-residual.sum(1)
        top = np.argsort(-q, axis=-1, kind='stable')[:, :k]
        deterministic = np.take_along_axis(target, top, axis=1).sum(1)
        order = np.argsort(target/q, axis=1)
        pref = lambda arr: np.cumsum(np.take_along_axis(arr, order, axis=1), axis=1)
        best = 1-np.maximum(0, (pref(q)**k - pref(target)).max(1))
        ids = np.sum(rng.random((count,k,1)) > q.cumsum(1)[:, None, :], 2).astype('i')
        np.minimum(ids, q.shape[1]-1, out=ids)
        randoms = rng.random((count,k+2))
        tic = time.perf_counter()
        out = [native(p, d, a, b) for p, d, a, b in zip(target,q,ids,randoms)]
        elapsed = time.perf_counter()-tic
        winner = np.stack([t[2] for t in out])
        achieved = np.minimum(winner, target).sum(1)
        error = max(abs(winner.sum(1)-1).max(), abs(achieved-best).max())
        assert error < 1e-11 and np.all(achieved >= rr - 1e-11)
        row = dict(seed=seed, k=k, contexts=count, target_nats=loss, draft_nats=draft_loss,
                   deterministic_topk=deterministic.mean(), recursive=rr.mean(),
                   optimal=achieved.mean(), sampled_hits=np.mean([t[1] for t in out]),
                   max_mass_or_cut_error=error, native_call_us=elapsed*1e6/count)
        print(row, flush=True)
        result.append(row)
    return result


def draw(p, rng):
    return min(len(p)-1, int(np.searchsorted(np.cumsum(p),rng.random(),side='right')))


def generate(model, qt, prompt, mode, k, seed, length):
    """One batched target call per round. Score each distinct proposal once."""
    rng = np.random.default_rng(seed)
    seq = list(prompt)
    total = len(seq)+length
    calls = hits = evaluated = 0
    tic = time.perf_counter()
    while len(seq)<total:
        q = qt[seq[-2], seq[-1]]
        if mode == 'target':
            ids = np.array([],dtype='i')
        elif mode == 'distinct':
            ids = rng.choice(len(q), k, replace=False, p=q).astype('i')
        elif mode == 'top':
            ids = np.argsort(-q, kind='stable')[:k].astype('i')
        else:
            ids = np.minimum(len(q)-1, np.searchsorted(q.cumsum(), rng.random(k), side='right')).astype('i')
        distinct = list(dict.fromkeys(ids))
        prefix = seq[-model.context:]
        windows = np.array([prefix]+[prefix[1:]+[i] for i in distinct])
        probs = softmax(model.forward(windows).astype(float))
        calls += 1
        evaluated += len(probs)
        p = probs[0]
        if mode == 'optimal':
            tok, hit, _ = native(p, q, ids, rng.random(k+2))
            assert bool(hit) == (tok in distinct)
        elif mode in ('recursive','distinct'):
            proposal = q.copy() if mode == 'distinct' else q
            for tok in ids:
                if rng.random()*proposal[tok] < p[tok]:
                    break
                p = np.maximum(p-proposal,0.)
                p /= p.sum()
                if mode == 'distinct':
                    proposal[tok] = 0.
                    proposal /= proposal.sum()
            else:
                tok = draw(p, rng)
        else:
            tok = draw(p, rng)
        seq.append(tok)
        if tok in distinct and len(seq)<total:
            hits += 1
            seq.append(draw(probs[1+distinct.index(tok)],rng))
    seconds = time.perf_counter()-tic
    return dict(seed=seed, mode=mode, k=k, output_tokens=length, target_calls=calls,
                prefix_rows=evaluated, reused=hits, tokens_per_call=length/calls,
                elapsed_s=seconds, tokens_per_s=length/seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('models', help='directory containing model10.npz to model12.npz')
    parser.add_argument('--lib', default='./verify.so')
    args = parser.parse_args()
    setup(args.lib)
    alphabet, train, _, test = corpus(args.text)
    qt = trigram(train, len(alphabet))
    law, generated = [], []
    for seed in (10,11,12):
        model = Transformer(len(alphabet))
        with np.load(Path(args.models)/f'model{seed}.npz') as f:
            model.w = dict(f)
        law.extend(law_stats(model,qt,test,seed))
        save("acceptance.csv",law)
        modes = [('target',0)] + [(name,k) for k in (2,4,8)
                                  for name in ('top','recursive','optimal','distinct')]
        np.random.default_rng(seed).shuffle(modes)
        prompt = test[seed*100:seed*100+model.context]
        for name, k in modes:
            generated.append(generate(model,qt,prompt,name,k,seed,1024))
            print(name,k,generated[-1]['target_calls'],round(generated[-1]['tokens_per_s']))
        save("generation.csv",generated)


if __name__ == '__main__':
    main()
