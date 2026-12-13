"""Communication for a shared bootstrap draw across disjoint prediction shards."""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def entropy(values):
    p = np.unique(values, return_counts=True)[1] / len(values)
    return -np.sum(p * np.log2(p))


def tree_codec(pred):
    """Compile a complete binary tree of prediction tasks. Row w is one ensemble member."""
    members, n = pred.shape
    codes = np.empty((n, members), dtype=np.int32)
    books, counts = [None]*n, [0]*n
    for v in reversed(range(n)):
        children = range(2*v+1, min(n, 2*v+3))
        keys = np.column_stack([pred[:, v]] + [codes[c] for c in children])
        book, index = np.unique(keys, axis=0, return_inverse=True)
        books[v], codes[v], counts[v] = book, index.reshape(-1), len(book)

    # Both top-level subtrees identify the member. Every non-root subtree
    # has an identifying top-level sibling outside it.
    if counts[1:3] != [members, members]:
        raise ValueError("this sufficient condition for the converse did not hold")
    widths = [(n_classes-1).bit_length() for n_classes in counts]
    bits = sum(widths[1:])
    # Account separately for the optional serialized decoding tables.
    # Four bits for a digit and the fixed-width child codes, without headers.
    book_bits = setup_cost = id_setup_cost = 0
    messages = [None]*n
    messages[0] = codes[0]
    for v in range(n):
        children = range(2*v+1, min(n, 2*v+3))
        size = counts[v] * (4 + sum(widths[c] for c in children))
        book_bits += size
        depth = (v+1).bit_length()-1
        setup_cost += depth * size
        id_setup_cost += depth * members * 4
        # Decode each possible draw using only the incoming message and local table.
        state = books[v][messages[v]]
        if not np.array_equal(state[:, 0], pred[:, v]):
            raise ArithmeticError("prediction mismatch")
        for j, child in enumerate(children, 1):
            messages[child] = state[:, j]
    return dict(tree_bits=bits,
                repeated_draw_rate=sum(map(entropy, codes[1:])),
                table_bits=book_bits, setup_from_root=setup_cost, id_setup_from_root=id_setup_cost,
                uniform_id_bits=(n-1)*(members-1).bit_length(),
                full_id_edges=counts[1:].count(members),
                zero_bit_edges=widths[1:].count(0),
                raw_digit_bits=4*sum((v+1).bit_length()-1 for v in range(n)))


def entries():
    X, y = load_digits(return_X_y=True)
    for seed in range(5):
        Xtr, Xtest, ytr, ytest = train_test_split(
            X, y, test_size=1024, random_state=seed, stratify=y)
        model = RandomForestClassifier(n_estimators=128, n_jobs=1, random_state=seed)
        model.fit(Xtr, ytr)
        pred = np.array([tree.predict(Xtest) for tree in model.estimators_], dtype=np.int32)
        table = dict(seed=seed, ensemble_accuracy=model.score(Xtest, ytest),
                     member_accuracy=np.mean(pred == ytest[None, :]))
        for batch in (1, 2, 4, 8, 16, 32, 64):
            chunks = np.split(pred, pred.shape[1]//batch, axis=1)
            counts = [len(np.unique(block, axis=0)) for block in chunks]
            table[f"identifying_{batch}"] = counts.count(len(pred))
            table[f"min_classes_{batch}"] = min(counts)
        table.update(tree_codec(pred))
        yield table


if __name__ == "__main__":
    rows = list(entries())
    with Path("predictions.csv").open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for row in rows:
        savings = 1-row["tree_bits"]/row["uniform_id_bits"]
        print(f"split {row['seed']}  {row['tree_bits']} bits  {savings:.2%} saved  "
              f"{row['repeated_draw_rate']:.2f} bits/draw in the block limit")
