"""Decode the released optdigits subset and classify UCI 8x8 block-count images."""
import base64
import json
from pathlib import Path
import zlib

import numpy as np


DATA = Path(__file__).with_name("digits.json")


def encode(raw, selected):
    data = {}
    for m, indices in selected.items():
        rows = np.asarray(raw[indices], dtype=np.uint8)
        data[str(m)] = base64.b64encode(zlib.compress(rows.tobytes(), 9)).decode()
    DATA.write_text(json.dumps(data, indent=2) + "\n")


def normalize(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)


def kernel(x, y):
    return np.exp(-1.5 * (np.sum(x*x, axis=1)[:, None] +
                          np.sum(y*y, axis=1)[None, :] - 2*x@y.T))


def classifier(size=100):
    """Return predictor. Its input is a batch of 64 counts in [0, 16] per image."""
    payload = base64.b64decode(json.loads(DATA.read_text())[str(size)])
    rows = np.frombuffer(zlib.decompress(payload), np.uint8).reshape(size, 65)
    x = normalize(rows[:, :64])
    weights = np.linalg.solve(kernel(x, x) + .1*np.eye(size), np.eye(10)[rows[:, -1]] - .1)

    def predict(images):
        return (kernel(normalize(images), x) @ weights).argmax(axis=1)

    return predict


if __name__ == "__main__":
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    for size in (10, 30, 100):
        payload = base64.b64decode(json.loads(DATA.read_text())[str(size)])
        correct = np.sum(classifier(size)(x) == y)
        print(f"{size} rows, {len(payload)} compressed bytes, {correct} of {len(y)} correct")
