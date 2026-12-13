"""Causal old-cache experiments for the adjacent character Transformer."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speculative-verification"))
from language import Transformer, corpus, softmax, rms

P, T, R = 48, 16, 12
GRID = (2, 4, 8, 12, 16, 24, 32, 48)
METHODS = ("recent", "sink", "mass", "pooled")
SLOPES = np.array([1, .25, .0625, .015625], dtype="f")


def sequences(data):
    return data[:len(data)//65*65].reshape(-1, 65)


def layer(model, i, x):
    w = model.w
    packed = rms(x)[0] @ w[f"qkv{i}"]
    q,k,v = [a.reshape(len(x), len(x[0]), 4, -1).swapaxes(1,2)
             for a in np.split(packed, 3, -1)]
    return q/np.sqrt(np.float32(k.shape[-1])), k, v


def finish(model, i, x, y):
    w = model.w
    x = x + y.swapaxes(1,2).reshape(x.shape) @ w[f"att{i}"]
    return x + np.maximum(0, rms(x)[0] @ w[f"up{i}"]) @ w[f"down{i}"]


class Replay:
    def __init__(self, model, seq):
        self.model, self.seq = model, seq
        x = model.w['embed'][seq[:, :P]]
        self.old = {}
        for i in range(2):
            q,k,v = layer(model, i, x)
            for j, slope in enumerate(SLOPES):
                bias = np.broadcast_to(slope*np.arange(1-P,1,dtype='f'), (len(x),P))
                self.old[i*4+j] = k[:,j],v[:,j],bias,q[:,j]
            y = softmax(q@k.swapaxes(-2,-1)+model.mask[:,:P,:P])@v
            x = finish(model,i,x,y)
        self.cache = {}
        self.full = self.run({})

    def order(self, h, method):
        key = h, method
        if key in self.cache:
            return self.cache[key]
        k,v,b,q = self.old[h]
        n = len(v)
        ix = np.arange(n)[:,None]
        if method in ('mass', 'pooled'):
            if method == 'pooled' and h < 4:
                # Every occurrence contributes its positional exponential to
                # its character's most recent representative. Stable logaddexp
                # is unnecessary here since there are only 48 positions.
                ids = self.seq[:, :P]
                total = np.zeros((n,len(self.model.w["embed"])), dtype="f")
                np.add.at(total, (ix,ids), np.exp(b))
                last = np.zeros_like(total, dtype=int)
                np.maximum.at(last, (ix,ids), np.arange(P))
                keep = last[ix, ids] == np.arange(P)
                b = np.where(keep, np.log(total[ix,ids]), -np.inf)
            score = softmax(q@k.swapaxes(-2,-1)+b[:,None,:]).sum(1)
            pos = np.argsort(-score, axis=1, kind='stable')
        else:
            positions = np.arange(P)[::-1]
            if method == 'sink':
                positions = np.r_[0,1,positions[:-2]]
            pos = np.broadcast_to(positions, b.shape)
        self.cache[key] = k[ix,pos],v[ix,pos],b[ix,pos]
        return self.cache[key]

    def run(self, plan):
        x = self.model.w["embed"][self.seq[:,P:-1]]
        for i in range(2):
            q,k,v = layer(self.model, i, x)
            y = np.empty_like(q)
            new = q@k.swapaxes(-2,-1)+self.model.mask[:,P:,P:]
            for j, slope in enumerate(SLOPES):
                h = 4*i+j
                if h in plan:
                    name,count = plan[h]
                    a,b,c = [z[:,:count] for z in self.order(h,name)]
                else:
                    a,b,c,_ = self.old[h]
                old = q[:,j]@a.swapaxes(-2,-1)+c[:,None,:]
                old -= slope*np.arange(1,T+1,dtype='f')[None,:,None]
                y[:,j] = softmax(np.concatenate([old,new[:,j]],2)) @ np.concatenate([b,v[:,j]],1)
            x = finish(self.model,i,x,y)
        return softmax((rms(x)[0]@self.model.w['out']).astype(float))

    def metrics(self, plan):
        probs = self.run(plan)
        labels = self.seq[:, P+1:]
        nll = -np.log(np.take_along_axis(probs,labels[:,:,None],2)[:,:,0])
        kl = np.sum(self.full*(np.log(self.full)-np.log(probs)),2)
        agree = self.full.argmax(2) == probs.argmax(2)
        return np.stack([nll.mean(1),kl.mean(1),agree.mean(1)],1)


def schedule(loss, methods):
    paths = {0:(0., {})}
    for h in range(8):
        nxt = {}
        for used,(value,plan) in paths.items():
            for name in methods:
                for k in GRID:
                    total = used+k
                    if total > 8*R:
                        continue
                    cost = value+loss[h,name,k]
                    if total not in nxt or cost < nxt[total][0]:
                        nxt[total] = cost, {**plan,h:(name,k)}
        paths = nxt
    return paths[8*R][1]


def calibrate(model, valid):
    block = Replay(model,sequences(valid)[:128])
    losses = {}
    for h in range(8):
        for name in ("recent","mass","pooled"):
            for k in GRID:
                if h >= 4 and name=="pooled":
                    losses[h,name,k] = losses[h,"mass",k]
                else:
                    losses[h,name,k] = block.metrics({h:(name,k)})[:,1].mean()
    plans = {name:{i:(name,R) for i in range(8)} for name in METHODS}
    for name in ("recent","mass","pooled"):
        plans["allocated_"+name] = schedule(losses,[name])
    plans["joint"] = schedule(losses,["recent","mass","pooled"])
    return plans


def paired_blocks(runs):
    # Corpus resampling only. All seeds see the same windows.
    mean = {k:np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    rng = np.random.default_rng(1702)
    groups = len(mean["full"])//13
    samples = rng.integers(0, groups, size=(10000, groups))
    for method in ("full", "mass", "allocated_mass", "allocated_recent"):
        diff = (mean["joint"]-mean[method])[:13*groups]
        blocks = diff.reshape(groups,13,3).mean(1)
        interval = np.quantile(blocks[samples].mean(1), [.025,.975], axis=0)
        print("Joint minus", method, "NLL, KL, agreement", diff.mean(0),
              "paired range", interval, file=sys.stderr)


def run(corpus_path, model_dir, seeds=(10,11,12)):
    alphabet, _, valid, test = corpus(corpus_path)
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["seed","method","windows","nll","kl","agreement","head_schedule"])
    runs = []
    for seed in seeds:
        model = Transformer(len(alphabet), seed=seed)
        model.w = dict(np.load(Path(model_dir)/f"model{seed}.npz"))
        plans = {"full":{}, **calibrate(model, valid)}
        rows = sequences(test)
        results = {m:[] for m in plans}
        for ix in range(0,len(rows),64):
            block = Replay(model,rows[ix:ix+64])
            for name,plan in plans.items():
                results[name].append(block.metrics(plan))
        for name,plan in plans.items():
            metrics = np.concatenate(results[name]).mean(0)
            desc = " ".join(f"{method[0]}{cnt}" for method,cnt in plan.values())
            out.writerow([seed,name,len(rows),*metrics,desc])
        runs.append({k:np.concatenate(v) for k,v in results.items()})
        sys.stdout.flush()
    paired_blocks(runs)


if __name__ == "__main__":
    run(*sys.argv[1:])
