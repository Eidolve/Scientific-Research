import ctypes as ct
from time import perf_counter
import numpy as np
from paths import Tree, Level, propose, verify, corpus, trigram, save, load
from cached import benchmark as sequential


def configure(path):
    dll = ct.CDLL(path)
    P=ct.c_void_p
    I=ct.c_int
    dll.create.argtypes = [I]*4
    dll.create.restype = P
    dll.destroy.argtypes = [P]
    dll.destroy.restype = None
    dll.build.argtypes = [P,I,I,P,P,P,P]
    dll.verify.argtypes = [P,P,P,P,P,I]
    return dll


def generate(dll, model, seed, table, prefix, k, length, mode, size, rep, reference=None):
    """For the fixed 64-character prompts and the four ALiBi slopes used here."""
    assert len(prefix)==model.context and length+1 < model.context
    assert table.flags.c_contiguous and table.dtype == np.float64
    rng = np.random.default_rng(seed+991*rep)
    tree = Tree(model, k*length)
    tree.start(prefix[:-1])
    n = model.context-1
    nodes = 1+k*length
    mask = np.empty(4*nodes*(n+nodes), 'f')
    tokens = np.empty(nodes,'i')
    chain = np.empty(length+1,'i')
    output = np.empty_like(chain)
    seq = np.empty(size+len(prefix)+length+1,'i')
    seq[:len(prefix)] = prefix
    count = len(prefix)
    if reference is not None:
        check = Tree(model, k*length)
        check.start(prefix[:-1])
    trial = dll.create(k,length,len(table),model.context)
    base = table.ctypes.data
    mid = tokens.ctypes.data,mask.ctypes.data
    out = chain.ctypes.data,output.ctypes.data
    num = ("gbv","count-conditioned","posterior").index(mode)
    calls = rows = 0
    start = perf_counter()
    while count-len(prefix) < size:
        r = rng.random(2*k*length+length+2)
        b = dll.build(trial,int(seq[count-2]),int(seq[count-1]),base,r.ctypes.data,*mid)
        tree.current = mask[:4*b*(n+b)].reshape(4,b,n+b)
        probs = tree.predict(tokens[:b])
        used = dll.verify(trial,probs.ctypes.data,r.ctypes.data+8*k*length,*out,num)
        if reference is not None:
            # Reuse the same uniforms for every categorical decision.
            from types import SimpleNamespace
            paths = propose(table,seq[:count],r[:k*length].reshape(k,length))
            probs_ref = check.score(paths[1],paths[2])
            assert paths[1] == list(tokens[:b])
            assert np.max(abs(probs_ref-probs)) < 1e-5
            random = iter(r[2*k*length:])
            _, block, nodes_used = verify(reference,mode,table,seq[:count],paths,probs_ref,
                                          r[k*length:2*k*length].reshape(length,k),
                                          SimpleNamespace(random=lambda:next(random)))
            assert nodes_used == list(chain[:used]) and block == list(output[:used])
            check.retain(nodes_used)
        for kv in tree.cache:
            for arr in kv:
                arr[:,:n-used] = arr[:,used:n].copy()
                arr[:,n-used:n] = arr[:,n+chain[:used]]
        seq[count:count+used] = output[:used]
        count += used
        calls += 1
        rows += b
    elapsed = perf_counter()-start
    dll.destroy(trial)
    out = count-len(prefix)
    result = dict(seed=seed,rep=rep,k=k,depth=length,method=mode,
                  calls=calls,rows=rows,emitted=out,chars_per_call=out/calls,
                  seconds=elapsed,chars_per_second=out/elapsed)
    print(seed,rep,mode,round(out/calls,4),round(out/elapsed,1),flush=True)
    return result


if __name__ == "__main__":
    import sys
    dll = configure(sys.argv[2])
    alphabet, train, _, test = corpus(sys.argv[1])
    table = np.ascontiguousarray(trigram(train, len(alphabet)))
    if sys.argv[3]=="replay":
        level = Level(sys.argv[2])
        for mode in ("gbv","count-conditioned","posterior"):
            generate(dll,load(10,len(alphabet)),10,table,test[:64],4,6,mode,2048,0,level)
        print("All retained prefixes, corrections and vocabulary distributions agree.")
        sys.exit(0)
    data = []
    for seed in (10,11,12):
        model = load(seed, len(alphabet))
        for rep in range(3):
            start = 100*seed + rep*10000
            for mode in np.random.default_rng(seed+rep).permutation(["target","gbv","count-conditioned","posterior"]):
                if mode=="target":
                    row=sequential(model,table,test[start:start+64],seed+991*rep,"target",0,int(sys.argv[3]))
                    data.append(dict(seed=seed,rep=rep,k=0,depth=0,method=mode,calls=row['target_calls'],
                                     rows=row['prefix_rows'],emitted=row['output_tokens'],chars_per_call=1.,
                                     seconds=row['elapsed_s'],chars_per_second=row['tokens_per_s']))
                    print(seed,rep,mode,1,round(row['tokens_per_s'],1),flush=True)
                    continue
                data.append(generate(dll, model, seed, table, test[start:start+64],4,6,
                                     mode,int(sys.argv[3]),rep))
        save(sys.argv[4] if len(sys.argv)>4 else "fused.csv",data)
