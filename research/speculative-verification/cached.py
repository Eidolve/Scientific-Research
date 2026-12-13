"""Shared KV experiment with a 64-position sliding attention mask at every layer."""
from pathlib import Path
import argparse
import time
import numpy as np
from language import Transformer, corpus, rms, softmax
from experiment import native, draw, save, setup, trigram


class Stream:
    def __init__(self, model, branches):
        self.model = model
        self.slopes = -np.array([1., .25, .0625, .015625], dtype='f')
        self.length = 0
        self.cache = []
        self.masks = {}
        self.capacity = 2*model.context+branches
        shape = (4, self.capacity, model.w['out'].shape[0]//4)
        for _ in range(model.layers):
            self.cache.append((np.empty(shape, 'f'), np.empty(shape, 'f')))

    def mask(self, branches):
        n = self.length
        key = n, branches
        if key not in self.masks:
            pos = np.minimum(np.arange(n+branches), n+1)
            dist = pos[n:,None]-pos
            hide = (dist<0) | (dist>=self.model.context)
            hide[1:,n+1:] |= ~np.eye(branches-1,dtype=bool)
            self.masks[key] = np.where(hide, -np.inf, self.slopes[:,None,None]*dist).astype('f')
        return self.masks[key]

    def predict(self, tokens):
        n, b = self.length, len(tokens)
        w = self.model.w
        x = w['embed'][tokens]
        width = x.shape[-1]
        mask = self.mask(b)
        for i, (ks,vs) in enumerate(self.cache):
            z, _ = rms(x)
            q,k,v = (z@w[f'qkv{i}']).reshape(b,3,4,-1).transpose(1,2,0,3)
            ks[:,n:n+b] = k
            vs[:,n:n+b] = v
            a = softmax((q@ks[:,:n+b].transpose(0,2,1))*(width//4)**(-.5)+mask)
            x = x + (a@vs[:,:n+b]).swapaxes(0,1).reshape(b,width) @ w[f'att{i}']
            y, _ = rms(x)
            x = x + np.maximum(0.,y@w[f'up{i}']) @ w[f'down{i}']
        z, _ = rms(x)
        return softmax((z @ w['out']).astype(float))

    def commit(self, branch=0):
        n = self.length
        last = n+1+int(bool(branch))
        for kv in self.cache:
            for arr in kv:
                if branch > 1:
                    arr[:,n+1] = arr[:,n+branch]
                if last >= self.model.context:
                    arr[:,:self.model.context-1] = arr[:,last-self.model.context+1:last].copy()
        self.length = min(self.model.context-1, last)


def compare(model, tokens):
    a, b = Stream(model, 1), Stream(model, 4)
    err = 0.
    for j in range(0, 256, 2):
        x = a.predict([tokens[j]])[0]
        a.commit()
        y = a.predict([tokens[j+1]])[0]
        a.commit()
        group = b.predict([tokens[j], 2, 1, tokens[j+1], 0])
        b.commit(3)
        err = max(err, abs(group[0]-x).max(), abs(group[3]-y).max())
        if j+2 <= model.context:
            dense = softmax(model.forward(tokens[None,:j+2]).astype(float))[0]
            err = max(err, abs(dense-y).max())
    print('Max absolute probability difference vs one token at a time and dense prefill',err)
    assert err < 1e-5
    return err


def benchmark(model, qt, prompt, seed, mode, k, length, output=None):
    rng = np.random.default_rng(seed)
    stream = Stream(model,k)
    for t in prompt[:-1]:
        stream.predict([t])
        stream.commit()
    a, last = prompt[-2:]
    emitted = calls = rows = 0
    tic = time.perf_counter()
    while emitted < length:
        if not k:
            p = stream.predict([last])[0]
            stream.commit()
            a,last = last, draw(p, rng)
            if output is not None:
                output.append(last)
            emitted += 1
            calls += 1
            rows += 1
            continue
        q = qt[a,last]
        if mode == 'distinct':
            ids = rng.choice(len(q), k, replace=False, p=q).astype('i')
        elif mode == 'top':
            ids = np.argsort(-q,kind='stable')[:k].astype('i')
        else:
            ids = np.minimum(len(q)-1, np.searchsorted(q.cumsum(),rng.random(k),side='right')).astype('i')
        ids_unique = list(dict.fromkeys(ids))
        probs = stream.predict([last]+ids_unique)
        calls += 1
        rows += len(probs)
        p = probs[0]
        if mode == 'optimal':
            token, hit, _ = native(p,q,ids,rng.random(k+2))
            assert bool(hit) == (token in ids_unique)
        elif mode in ('recursive','distinct'):
            proposal = q.copy() if mode == 'distinct' else q
            for token in ids:
                if rng.random()*proposal[token] < p[token]:
                    break
                p = np.maximum(p-proposal, 0.)
                p /= p.sum()
                if mode == 'distinct':
                    proposal[token] = 0.
                    proposal /= proposal.sum()
            else:
                token = draw(p,rng)
        else:
            token = draw(p,rng)
        if output is not None:
            output.append(token)
        emitted += 1
        if token in ids_unique and emitted < length:
            branch = 1+ids_unique.index(token)
            stream.commit(branch)
            a,last = token, draw(probs[branch],rng)
            if output is not None:
                output.append(last)
            emitted += 1
        else:
            stream.commit()
            a,last = last,token
    elapsed = time.perf_counter()-tic
    return dict(seed=seed, mode=mode, k=k, output_tokens=emitted,
                target_calls=calls, prefix_rows=rows, tokens_per_call=emitted/calls,
                elapsed_s=elapsed,tokens_per_s=emitted/elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('models')
    parser.add_argument('--lib',default='./verify.so')
    parser.add_argument('--prompt', help='generate from a prompt using model10 and four iid drafts')
    parser.add_argument('--length',type=int,default=256)
    args = parser.parse_args()
    setup(args.lib)
    alphabet,train,_,test = corpus(args.text)
    qt = trigram(train,len(alphabet))
    if args.prompt is not None:
        seq = np.frombuffer(args.prompt.encode('utf8'), dtype=np.uint8)
        if len(seq)<2 or not np.isin(seq, alphabet).all():
            parser.error('use two or more characters from the training alphabet')
        model = Transformer(len(alphabet))
        with np.load(Path(args.models)/'model10.npz') as f:
            model.w = dict(f)
        output = []
        benchmark(model,qt,np.searchsorted(alphabet,seq),17,'optimal',4,args.length,output)
        print(args.prompt + alphabet[np.array(output, dtype=int)].tobytes().decode('ascii'))
        return
    data = []
    for seed in (10,11,12):
        model = Transformer(len(alphabet))
        with np.load(Path(args.models)/f'model{seed}.npz') as f:
            model.w = dict(f)
        err = compare(model,test)
        for rep in range(3):
            modes = [('target',0)]+[(name,k) for k in (2,4,8)
                                    for name in ('top','recursive','optimal','distinct')]
            rng_seed = seed+1000*rep
            np.random.default_rng(rng_seed).shuffle(modes)
            offset = seed*100+rep*10000
            prompt = test[offset:offset+model.context]
            for name, k in modes:
                row = benchmark(model,qt,prompt,rng_seed,name,k,2048)
                data.append(dict(model=seed,rep=rep,cache_max_diff=err,**row))
                print(seed,rep,name,k,round(row['tokens_per_s']),flush=True)
            save('cached.csv',data)


if __name__=='__main__':
    main()
