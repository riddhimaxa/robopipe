"""Behaviour cloning with an MLP written from scratch in NumPy (manual backprop + Adam)."""
import numpy as np

from .dataset import A, Q, TGT
from .sim import EPISODE_STEPS


def make_xy(df):
    """Features: joint angles, target position, episode phase. Label: action - q (joint delta)."""
    q = df[Q].to_numpy(float)
    a = df[A].to_numpy(float)
    tgt = df[TGT].to_numpy(float)
    phase = (df["frame_index"].to_numpy(float) / EPISODE_STEPS)[:, None]
    return np.hstack([q, tgt, phase]), a - q


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2.0 / i), (i, o)) for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o) for o in sizes[1:]]

    def forward(self, x):
        acts = [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return acts

    def backward(self, acts, grad_out):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        g = grad_out
        for k in reversed(range(len(self.W))):
            gW[k] = acts[k].T @ g
            gb[k] = g.sum(0)
            if k > 0:
                g = (g @ self.W[k].T) * (acts[k] > 0)
        return gW, gb


class Policy:
    def __init__(self, seed, hidden=128, epochs=60, batch=256, lr=1e-3):
        self.seed, self.hidden, self.epochs, self.batch, self.lr = seed, hidden, epochs, batch, lr

    def fit(self, X, Y):
        rng = np.random.default_rng(self.seed)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        Xn, Yn = (X - self.xm) / self.xs, (Y - self.ym) / self.ys
        self.net = MLP([X.shape[1], self.hidden, self.hidden, Y.shape[1]], rng)
        params = self.net.W + self.net.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        n = len(Xn)
        self.loss_history = []
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            total = 0.0
            for i in range(0, n, self.batch):
                idx = perm[i : i + self.batch]
                acts = self.net.forward(Xn[idx])
                diff = acts[-1] - Yn[idx]
                total += float((diff**2).sum())
                gW, gb = self.net.backward(acts, 2 * diff / len(idx))
                t += 1
                for p, g, mi, vi in zip(params, gW + gb, m, v):
                    mi[:] = 0.9 * mi + 0.1 * g
                    vi[:] = 0.999 * vi + 0.001 * g * g
                    p -= self.lr * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)
            self.loss_history.append(total / (n * Y.shape[1]))
        return self

    def act(self, q, target, phase):
        x = np.concatenate([q, target, [phase]])[None]
        out = self.net.forward((x - self.xm) / self.xs)[-1][0] * self.ys + self.ym
        return q + out
