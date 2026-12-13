"""Paired conditional means on identical proposals, plus optional generation."""
import argparse
from time import perf_counter
import numpy as np
from paths import Level, Tree, corpus, trigram, save, propose, verify, load, MODES
from cached import benchmark as sequential


def paired(level, model, seed, table, test, k, length, samples):
    rng = np.random.default_rng(8394)
    positions = rng.choice(len(test)-64, samples, replace=False)
    estimates = np.empty((samples, len(MODES), length))
    tree = Tree(model, k*length)
    rows = []
    for sample, idx in enumerate(positions):
        prefix = test[idx:idx+64]
        tree.start(prefix[:-1])
        proposal = propose(table, prefix, rng.random((k, length)))
        marks = rng.random((length,k))
        probs = tree.score(proposal[1], proposal[2])
        rows.append(len(probs))
        for j, mode in enumerate(MODES):
            estimates[sample, j] = verify(level, mode, table, prefix, proposal, probs, marks)
    totals = estimates.sum(-1)+1.
    for j, mode in enumerate(MODES):
        diff = totals[:, -1]-totals[:, j]
        result = dict(seed=seed, k=k, depth=length, samples=samples, method=mode,
                      rows=length+1 if mode=="single" else np.mean(rows),
                      chars=totals[:, j].mean(), delta=diff.mean(),
                      paired_se=diff.std(ddof=1)/samples**.5,
                      **{f"depth_{t+1}": value for t, value in enumerate(estimates[:,j].mean(0))})
        print(seed, k, mode, round(result['chars'], 5), flush=True)
        yield result


def generate(level, model, seed, table, prefix, k, length, mode, size, rep):
    rng = np.random.default_rng(seed+991*rep)
    tree = Tree(model, k*length)
    tree.start(prefix[:-1])
    seq = list(prefix)
    calls = rows = 0
    start = perf_counter()
    while len(seq)-len(prefix) < size:
        proposal = propose(table, seq, rng.random((k, length)))
        probs = tree.score(proposal[1], proposal[2])
        _, block, chain = verify(level, mode, table, seq, proposal, probs,
                                 rng.random((length,k)), rng)
        tree.retain(chain)
        seq.extend(block)
        calls += 1
        rows += len(probs)
    elapsed = perf_counter()-start
    out = len(seq)-len(prefix)
    result = dict(seed=seed, rep=rep, k=k, depth=length, method=mode,
                  calls=calls, rows=rows, emitted=out, chars_per_call=out/calls,
                  seconds=elapsed, chars_per_second=out/elapsed)
    print(seed, rep, mode, round(out/calls, 4), round(out/elapsed, 1), flush=True)
    return result


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("text")
    args.add_argument("--lib", default="./step.so")
    args.add_argument("--samples", type=int, default=1024)
    args.add_argument("--generate", type=int, default=0)
    args.add_argument("--target", type=int, default=0)
    args = args.parse_args()
    level = Level(args.lib)
    alphabet, train, _, test = corpus(args.text)
    table = trigram(train, len(alphabet))
    data = []
    for seed in (10,11,12):
        model = load(seed, len(alphabet))
        if args.target:
            for rep in range(3):
                start = 100*seed + rep*10000
                row = sequential(model,table,test[start:start+64],seed+991*rep,
                                 "target",0,args.target)
                data.append(dict(model=seed,rep=rep,**row))
            save("target.csv",data)
        elif args.generate:
            for rep in range(3):
                start = 100*seed + rep*10000
                for mode in np.random.default_rng(seed+rep).permutation(["gbv","count-conditioned","posterior"]):
                    data.append(generate(level, model, seed, table, test[start:start+64],
                                         4, 6, mode, args.generate, rep))
            save("generation.csv", data)
        else:
            for k in (2,4,8):
                data.extend(paired(level, model, seed, table, test, k, 6, args.samples))
            save("paired.csv",data)
        print("Maximum mass discrepancy", level.error, flush=True)
