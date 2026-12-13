"""Single-index, sparse finite-state character model. Inference needs only Python."""

from bisect import bisect_left
from math import log2
from pathlib import Path
from struct import pack, unpack_from
import argparse


def save(path, alphabet, ids, counts):
    """Contexts in increasing base-128 order give contiguous child ranges."""
    n = len(ids)
    index = {int(key): i for i, key in enumerate(ids)}
    suffix, degree, labels = [0], [0] * n, bytearray([0])
    for key in map(int, ids[1:]):
        degree[index[key // 128]] += 1
        labels.append(key % 128 - 1)
        power = 1 << (7 * ((key.bit_length() - 1) // 7))
        suffix.append(index[key % power])
    offsets = [1]
    for d in degree:
        offsets.append(offsets[-1] + d)
    rows, stream = [0], bytearray()
    for counts_row in counts:
        for token, value in enumerate(counts_row):
            if value:
                stream.append(token)
                value = int(value)
                while value >= 128:
                    stream.append(128 + value % 128)
                    value >>= 7
                stream.append(value)
        rows.append(len(stream))
    with open(path, "wb") as fp:
        fp.write(pack("<HB", n, len(alphabet)))
        fp.write(bytes(alphabet))
        fp.write(pack(f"<{n}H", *suffix))
        fp.write(pack(f"<{n+1}H", *offsets))
        fp.write(labels)
        fp.write(pack(f"<{n+1}I", *rows))
        fp.write(stream)


class Student:
    def __init__(self, path):
        self.buf = Path(path).read_bytes()
        self.size, v = unpack_from("<HB", self.buf)
        self.alphabet = self.buf[3:3+v]
        self.parents = 3 + v
        self.offsets = self.parents + 2 * self.size
        self.labels = self.offsets + 2 * (self.size + 1)
        self.rows = self.labels + self.size
        self.stream = self.rows + 4 * (self.size + 1)

    def suffix(self, state):
        return unpack_from("<H", self.buf, self.parents + 2*state)[0]

    def advance(self, state, token):
        while True:
            left, right = unpack_from("<HH", self.buf, self.offsets + 2*state)
            pos = bisect_left(self.buf, token, self.labels + left, self.labels + right)
            if pos < self.labels + right and self.buf[pos] == token:
                return pos - self.labels
            if not state:
                return 0
            state = self.suffix(state)

    def counts(self, state):
        left, right = unpack_from("<II", self.buf, self.rows + 4*state)
        i = self.stream + left
        while i < self.stream + right:
            token = self.buf[i]
            i += 1
            count, shift = 0, 0
            while True:
                part = self.buf[i]
                i += 1
                count |= (part & 127) << shift
                if part < 128:
                    break
                shift += 7
            yield token, count

    def predict(self, state):
        # A temporary output vector. No context survives except the state index.
        prob = [0.] * len(self.alphabet)
        scale = 1.
        while True:
            row = dict(self.counts(state))
            if not state:
                scale /= sum(row.values()) + .5 * len(prob)
                for i in range(len(prob)):
                    prob[i] += scale * (row.get(i, 0) + .5)
                return prob
            scale /= sum(row.values()) + 5
            for i, count in row.items():
                prob[i] += scale * count
            scale *= 5
            state = self.suffix(state)

    def score(self, text, skip=32):
        state = 0
        total = 0.
        for i, byte in enumerate(text):
            token = self.alphabet.index(byte)
            if i >= skip:
                total -= log2(self.predict(state)[token])
            state = self.advance(state, token)
        return total / (len(text)-skip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=Path(__file__).with_name("student.bin"))
    parser.add_argument("--test", help="Path to the full Tiny Shakespeare text")
    parser.add_argument("--prompt", default="ROMEO:")
    args = parser.parse_args()
    net = Student(args.model)
    if args.test:
        raw = Path(args.test).read_bytes()
        print("Test bits/character", net.score(raw[int(.95 * len(raw)):]))
    else:
        state = 0
        for ch in args.prompt.encode("ascii"):
            state = net.advance(state, net.alphabet.index(ch))
        probs = net.predict(state)
        for i in sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:5]:
            print(repr(chr(net.alphabet[i])), probs[i])
