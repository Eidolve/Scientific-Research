"""Small causal character Transformer for the verification experiment."""
from pathlib import Path
import argparse
import time
import numpy as np


def corpus(path):
    raw = np.fromfile(path, dtype=np.uint8)
    alphabet, ids = np.unique(raw, return_inverse=True)
    train, valid, test = np.split(ids, [int(.9*len(ids)), int(.95*len(ids))])
    return alphabet, train, valid, test


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def rms(x):
    inv = (np.mean(x*x, axis=-1, keepdims=True) + 1.e-5)**(-.5)
    return x*inv, inv


def rms_grad(d, z, inv):
    return (d - z*np.mean(z*d, axis=-1, keepdims=True))*inv


def linear_grad(x, d):
    return x.reshape(-1, x.shape[-1]).T @ d.reshape(-1, d.shape[-1])


class Transformer:
    """Two pre-normalized layers, four ALiBi heads, untied output."""
    def __init__(self, vocab, seed=10, width=80, layers=2, context=64):
        self.context, self.layers = context, layers
        rng = np.random.default_rng(seed)

        def normal(n, m, scale=1.):
            return rng.normal(0., scale/n**.5, (n, m)).astype('f')

        self.w = {'embed': normal(vocab, width, vocab**.5),
                  'out': normal(width, vocab, .5)}
        for i in range(layers):
            self.w.update({f'qkv{i}': normal(width, 3*width, .75),
                           f'att{i}': normal(width, width, .5),
                           f'up{i}': normal(width, 2*width),
                           f'down{i}': normal(2*width, width, .5)})
        pos = np.arange(context)
        delta = pos[None, :] - pos[:, None]
        slopes = np.array([1., .25, .0625, .015625], 'f')
        self.mask = np.where(delta > 0, -np.inf, slopes[:, None, None]*delta).astype('f')

    def forward(self, tokens, labels=None):
        batch, length = tokens.shape
        w = self.w
        x = w['embed'][tokens]
        width = x.shape[-1]
        scale = (width//4)**(-.5)
        saved = []

        def heads(z):
            return z.reshape(batch, length, 4, -1).swapaxes(1, 2)

        def flat(z):
            return z.swapaxes(1, 2).reshape(batch, length, width)

        for i in range(self.layers):
            z, zi = rms(x)
            q, k, v = map(heads, np.split(z@w[f'qkv{i}'], 3, axis=-1))
            a = softmax((q@k.swapaxes(-2, -1))*scale + self.mask[:, :length, :length])
            h = flat(a@v)
            x = x + h @ w[f'att{i}']
            y, yi = rms(x)
            t = np.maximum(0., y@w[f'up{i}'])
            x = x + t @ w[f'down{i}']
            if labels is not None:
                saved.append((z, zi, q, k, v, a, h, y, yi, t))
        z, zi = rms(x)
        if labels is None:
            return z[:, -1] @ w['out']
        prob = softmax(z @ w['out'])
        loc = np.arange(batch)[:, None], np.arange(length), labels
        loss = -np.mean(np.log(prob[loc]))
        prob[loc] -= 1
        d = prob/(batch*length)
        grad = {'out': linear_grad(z, d)}
        dx = rms_grad(d @ w['out'].T, z, zi)
        for i in reversed(range(self.layers)):
            z, zi, q, k, v, a, h, y, yi, t = saved.pop()
            grad[f'down{i}'] = linear_grad(t, dx)
            dt = (dx @ w[f'down{i}'].T)*(t > 0)
            grad[f'up{i}'] = linear_grad(y, dt)
            dx = dx + rms_grad(dt @ w[f'up{i}'].T, y, yi)
            grad[f'att{i}'] = linear_grad(h, dx)
            dh = heads(dx @ w[f'att{i}'].T)
            da = dh @ v.swapaxes(-2, -1)
            ds = scale*a*(da-(da*a).sum(axis=-1, keepdims=True))
            dqkv = np.concatenate((flat(ds@k), flat(ds.swapaxes(-2, -1)@q),
                                   flat(a.swapaxes(-2, -1)@dh)), axis=-1)
            grad[f'qkv{i}'] = linear_grad(z, dqkv)
            dx = dx + rms_grad(dqkv @ w[f'qkv{i}'].T, z, zi)
        grad['embed'] = np.zeros_like(w['embed'])
        np.add.at(grad['embed'], tokens, dx)
        return loss, grad


def train_model(path, output, steps, seed):
    alphabet, train, valid, _ = corpus(path)
    model = Transformer(len(alphabet), seed)
    print('parameters', sum(w.size for w in model.w.values()))
    rng = np.random.default_rng(seed)
    m, v = [{key: np.zeros_like(w) for key, w in model.w.items()} for _ in range(2)]
    start = time.perf_counter()
    for step in range(1, steps+1):
        idx = rng.integers(0, len(train)-model.context, (12, 1)) + np.arange(model.context+1)
        seq = train[idx]
        loss, grad = model.forward(seq[:, :-1], seq[:, 1:])
        lr = .004 * min(1., step/100) * (.55 + .45*np.cos(np.pi*step/steps))
        for name, w in model.w.items():
            g = grad[name]
            m[name] *= .9
            m[name] += .1*g
            v[name] *= .98
            v[name] += .02*g*g
            w -= lr*(m[name]/(1-.9**step)/(np.sqrt(v[name]/(1-.98**step)) + 1.e-8) + .01*w)
        if step % 500 == 0 or step in (10, steps):
            ids = np.arange(128)[:,None]*401 + np.arange(model.context+1)
            p = softmax(model.forward(valid[ids[:, :-1]]))
            valid_loss = -np.log(p[np.arange(len(ids)), valid[ids[:, -1]]]).mean()
            print(step, 'train', float(loss), 'valid', float(valid_loss),
                  'seconds', round(time.perf_counter()-start, 2), flush=True)
    np.savez(output, **model.w)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=10)
    args = parser.parse_args()
    train_model(args.corpus, args.output, args.steps, args.seed)
