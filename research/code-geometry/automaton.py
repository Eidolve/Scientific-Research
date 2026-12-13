"""Compile a finite-state character predictor from context gains by minimum cut."""

from pathlib import Path
import argparse
from io import BytesIO
from student import save
import csv
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'speculative-verification'))
from language import Transformer, corpus, rms, softmax

SCALE = 128
LIMIT = 8


def logits(model, tokens):
    """The sibling two-layer model, retaining logits at all positions."""
    w = model.w
    x = w["embed"][tokens]
    batch, length, width = x.shape

    def heads(z):
        return z.reshape(batch, length, 4, -1).swapaxes(1, 2)

    for i in range(model.layers):
        q, k, v = map(heads, np.split(rms(x)[0] @ w[f"qkv{i}"], 3, axis=-1))
        scores = q @ k.swapaxes(-1, -2) * (width // 4) ** (-.5)
        weights = softmax(scores + model.mask[:, :length, :length])
        features = (weights @ v).swapaxes(1, 2).reshape(batch, length, width)
        x = x + features @ w[f"att{i}"]
        x = x + np.maximum(0, rms(x)[0] @ w[f"up{i}"]) @ w[f"down{i}"]
    return rms(x)[0] @ w["out"]


def teacher(model, series):
    """Score positions 32 onward from 32 to 63 preceding tokens, resetting each split."""
    n = len(series)
    padded = np.pad(series, (0, 64))
    blocks = []
    for starts in np.array_split(np.arange(0, n - 32, 32), (n - 33) // 2048 + 1):
        batch = padded[starts[:, None] + np.arange(64)]
        all_logits = logits(model, batch)
        blocks.append(softmax(all_logits[:, 31:63]).reshape(-1, all_logits.shape[-1]))
    return np.concatenate(blocks)[:n - 32].astype(np.float64)


def encode(series, length):
    """Base-128 context immediately before each next character."""
    key = np.zeros(len(series) - length, dtype=np.int64)
    for shift in range(length):
        key = 128 * key + series[shift:len(series) - length + shift] + 1
    return key


def fit(train, vocab, count_min=10):
    keys = [np.array([0], dtype=np.int64)]
    counts = [np.bincount(train, minlength=vocab)[None, :]]
    for length in range(1, LIMIT + 1):
        ids, inverse, num = np.unique(encode(train, length), return_inverse=True, return_counts=True)
        valid = num >= count_min
        keys.append(ids[valid])
        keep = valid[inverse]
        index = np.cumsum(valid)[inverse[keep]] - 1
        cells = index * vocab + train[length:][keep]
        counts.append(np.bincount(cells, minlength=int(valid.sum()) * vocab).reshape(-1, vocab))
    ids = np.concatenate(keys)
    lengths = np.repeat(np.arange(LIMIT + 1), list(map(len, keys)))
    prefix = np.searchsorted(ids, ids // 128)
    suffix = np.searchsorted(ids, ids % (128 ** np.maximum(lengths - 1, 0)))
    freq = np.vstack(counts).astype(np.float64)
    mass = freq.sum(axis=1)
    return ids, prefix, suffix, lengths, mass, freq


def emissions(freq, lengths, suffix):
    vocab = freq.shape[1]
    mass = freq.sum(axis=1)
    prob = np.empty_like(freq)
    prob[0] = (freq[0] + .5) / (mass[0] + vocab * .5)
    for level in range(1, LIMIT + 1):
        ind = np.flatnonzero(lengths == level)
        prob[ind] = (freq[ind] + 5 * prob[suffix[ind]]) / (mass[ind, None] + 5)
    return np.log2(prob)


def context_map(ids, series):
    rows = [np.zeros(len(series) - 32, dtype=np.int64)]
    for length in range(1, LIMIT + 1):
        keys = encode(series, length)[32-length:]
        idx = np.searchsorted(ids, keys).clip(max=len(ids) - 1)
        rows.append(np.where(ids[idx] == keys, idx, 0))
    return np.array(rows)


def gains(rows, target, logp, suffix):
    values = np.zeros(len(logp))
    for index in rows[1:]:
        delta = logp[index] - logp[suffix[index]]
        if target.ndim == 2:
            bonus = np.einsum('ij,ij->i', target, delta)
        else:
            bonus = delta[np.arange(len(index)), target]
        values += np.bincount(index, weights=bonus, minlength=len(logp))
    return values


def select(values, price, prefix, suffix):
    """Maximum-weight closure. The root has no cost and is always present."""
    n = len(values)
    utility = np.rint(SCALE * values).astype(np.int64) - round(price * SCALE)
    utility[0] = 0
    positive, negative = np.flatnonzero(utility > 0), np.flatnonzero(utility < 0)
    high = 1 + utility[positive].sum()
    arcs = np.arange(1, n)
    start = np.r_[np.full(len(positive), n), negative, arcs, arcs]
    end = np.r_[positive, np.full(len(negative), n + 1), prefix[1:], suffix[1:]]
    cap = np.r_[utility[positive], -utility[negative], np.full(2*(n-1), high)]
    if int(cap.max()) * 2 >= 2**31:
        raise OverflowError("Reduce the score scaling for this corpus.")
    graph = csr_matrix((cap, (start, end)), shape=(n+2, n+2))
    flow = maximum_flow(graph, n, n+1)
    residual = graph - flow.flow
    residual.eliminate_zeros()
    chosen = breadth_first_order(residual, n, return_predecessors=False)
    keep = np.zeros(n, dtype=bool)
    keep[chosen[chosen < n]] = True
    keep[0] = True
    assert utility[keep].sum() == high - 1 - flow.flow_value
    return keep


def compile_tables(keep, ids, prefix, suffix, logp):
    """One state index, one transition lookup and one emission row per step."""
    active = np.flatnonzero(keep)
    assert keep[prefix[active]].all() and keep[suffix[active]].all()
    index = np.cumsum(keep) - 1
    vocab = logp.shape[1]
    dtype = np.min_scalar_type(len(active)-1)
    children = np.zeros((len(active), vocab), dtype=dtype)
    children[index[prefix[active[1:]]], ids[active[1:]] % 128 - 1] = index[active[1:]]
    for i, parent in enumerate(index[suffix[active[1:]]], start=1):
        empty = children[i] == 0
        children[i, empty] = children[parent, empty]
    return children, logp[active].copy()


def replay(tables, series):
    transitions, emission = tables
    state = 0
    states = np.empty(len(series), dtype=np.int64)
    for t, char in enumerate(series):
        states[t] = state
        state = transitions[state, char]
    return -emission[states[32:], series[32:]].mean()


def compact(alphabet, ids, freq):
    buffer = BytesIO()
    np.savez_compressed(buffer, alphabet=alphabet, ids=ids, counts=freq.astype(np.uint32))
    return buffer.getvalue()


def greedy_order(values, prefix, suffix):
    """Rank individual context gains and add each context's full dependency set."""
    order = np.full(len(values), -1, dtype=np.int64)
    end = 0

    def insert(index):
        nonlocal end
        if order[index] < 0:
            if index:
                insert(prefix[index])
                insert(suffix[index])
            order[index] = end
            end += 1

    for idx in np.argsort(-values, kind="stable"):
        insert(idx)
    return order


def run(path, output, export):
    alphabet, train, valid, test = corpus(path)
    assert len(alphabet) < 128
    ids, pre, suf, length, mass, counts = fit(train, len(alphabet))
    logp = emissions(counts, length, suf)
    print("Vocabulary, training, valid, test and contexts", len(alphabet), len(train),
          len(valid), len(test), len(ids), flush=True)
    val_map = context_map(ids, valid)
    test_map = context_map(ids, test)
    freq_order = np.lexsort((ids, length, -mass))
    rank = np.argsort(freq_order)
    model = Transformer(len(alphabet))
    source = Path(__file__).resolve().parents[1] / 'speculative-verification' / 'models'
    with open(output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "selection", "price", "states", "state_bits",
                         "table_bytes", "archive_bytes", "valid_bpc", "test_bpc", "test_teacher_kl_bits"])
        for seed in (10, 11, 12):
            with np.load(source / f"model{seed}.npz") as weights:
                model.w = dict(weights)
            vp, tp = teacher(model, valid), teacher(model, test)
            teacher_gain = gains(val_map, vp, logp, suf)
            observed_gain = gains(val_map, valid[32:], logp, suf)
            test_gain = gains(test_map, test[32:], logp, suf)
            test_soft = gains(test_map, tp, logp, suf)
            greedy = {mode: greedy_order(val, pre, suf) for mode, val in
                      [("teacher", teacher_gain), ("observed", observed_gain)]}
            root_val = -logp[0, valid[32:]].sum()
            root_test = -logp[0, test[32:]].sum()
            root_kl = np.sum(tp * (np.log2(tp) - logp[0]))
            print("Teacher", seed, "test bpc",
                  -np.mean(np.log2(tp[np.arange(len(tp)), test[32:]])), flush=True)

            def score(keep, tag, price):
                tables = compile_tables(keep, ids, pre, suf, logp)
                bpc = replay(tables, test)
                expected = (root_test - test_gain[keep].sum()) / len(tp)
                assert abs(expected - bpc) < 1e-10
                count = int(keep.sum())
                valid_loss = (root_val - observed_gain[keep].sum()) / len(vp)
                kl = (root_kl - test_soft[keep].sum()) / len(tp)
                archive = compact(alphabet, ids[keep], counts[keep])
                writer.writerow([seed, tag, price, count, (count-1).bit_length(),
                                 sum(t.nbytes for t in tables), len(archive), valid_loss, bpc, kl])
                if export is not None and seed == 10 and tag == "observed" and price == .5:
                    save(export, alphabet, ids[keep], counts[keep])

            for price in (512, 128, 32, 8, 2, .5):
                for mode, values in [("teacher", teacher_gain), ("observed", observed_gain)]:
                    selected = select(values, price, pre, suf)
                    count = selected.sum()
                    score(selected, mode, price)
                    score(rank < count, "frequency_" + mode, price)
                    score(greedy[mode] < count, "greedy_" + mode, price)
            score(np.ones_like(ids, dtype=bool), "full", 0)
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("--output", default="text.csv")
    parser.add_argument("--export")
    args = parser.parse_args()
    run(args.corpus, args.output, args.export)
