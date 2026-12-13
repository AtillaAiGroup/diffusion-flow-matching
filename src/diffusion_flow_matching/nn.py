"""A tiny MLP with manual backpropagation and Adam — no dependencies.

The network is deliberately small and readable: dense layers, ``tanh``
hidden activations, and exact analytic gradients (gradient-checked in the
test suite).  It is the shared function approximator for the diffusion
epsilon-predictor, the score model and the rectified-flow velocity field.
"""
from __future__ import annotations

import math
import random
from operator import mul


def _matvec(rows, x):
    return [sum(map(mul, row, x)) for row in rows]


class MLP:
    """Multi-layer perceptron ``sizes[0] -> ... -> sizes[-1]`` (tanh hidden)."""

    def __init__(self, sizes, seed=0):
        if len(sizes) < 2:
            raise ValueError("need at least input and output sizes")
        self.sizes = list(sizes)
        rng = random.Random(seed)
        self.W = []  # W[l][i][j]: layer l, neuron i, input j
        self.b = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            scale = math.sqrt(2.0 / (fan_in + fan_out))  # Xavier-ish for tanh
            self.W.append([[rng.gauss(0.0, scale) for _ in range(fan_in)]
                           for _ in range(fan_out)])
            self.b.append([0.0] * fan_out)
        # Adam state
        self._mW = [[[0.0] * len(r) for r in layer] for layer in self.W]
        self._vW = [[[0.0] * len(r) for r in layer] for layer in self.W]
        self._mb = [[0.0] * len(v) for v in self.b]
        self._vb = [[0.0] * len(v) for v in self.b]
        self._step = 0
        self.ema_decay = 0.995
        self.reset_ema()

    def reset_ema(self):
        self._emaW = [[list(r) for r in layer] for layer in self.W]
        self._emab = [list(v) for v in self.b]

    def apply_ema(self):
        """Replace weights with their exponential moving average (sampling)."""
        self.W = [[list(r) for r in layer] for layer in self._emaW]
        self.b = [list(v) for v in self._emab]
        self.reset_ema()

    @property
    def n_params(self):
        return sum(len(r) for layer in self.W for r in layer) + sum(len(v) for v in self.b)

    def forward(self, x):
        """Return (output, cache) where cache holds per-layer activations."""
        acts = [list(x)]
        a = list(x)
        last = len(self.W) - 1
        for l, (rows, bias) in enumerate(zip(self.W, self.b)):
            z = [s + bias[i] for i, s in enumerate(_matvec(rows, a))]
            a = z if l == last else [math.tanh(v) for v in z]
            acts.append(a)
        return a, acts

    def predict(self, x):
        return self.forward(x)[0]

    def gradients(self, x, target, return_loss=False):
        """Gradients of 0.5*||f(x)-target||^2 w.r.t. every parameter."""
        out, acts = self.forward(x)
        loss_val = 0.5 * sum((o - t) ** 2 for o, t in zip(out, target))
        delta = [o - t for o, t in zip(out, target)]
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for l in range(len(self.W) - 1, -1, -1):
            prev = acts[l]
            gW[l] = [[d * p for p in prev] for d in delta]
            gb[l] = list(delta)
            if l > 0:
                rows = self.W[l]
                back = [sum(rows[i][j] * delta[i] for i in range(len(delta)))
                        for j in range(len(prev))]
                delta = [back[j] * (1.0 - prev[j] * prev[j]) for j in range(len(prev))]
        if return_loss:
            return gW, gb, loss_val
        return gW, gb

    def loss(self, x, target):
        out = self.predict(x)
        return 0.5 * sum((o - t) ** 2 for o, t in zip(out, target))

    def train_batch(self, xs, targets, lr=2e-3):
        """One Adam step on the mean MSE over the batch; returns mean loss."""
        n = len(xs)
        if n == 0:
            raise ValueError("empty batch")
        accW = [[[0.0] * len(r) for r in layer] for layer in self.W]
        accb = [[0.0] * len(v) for v in self.b]
        total = 0.0
        for x, t in zip(xs, targets):
            gW, gb, loss_val = self.gradients(x, t, return_loss=True)
            total += loss_val
            for l in range(len(self.W)):
                for i, row in enumerate(gW[l]):
                    acc_row = accW[l][i]
                    for j, g in enumerate(row):
                        acc_row[j] += g / n
                for i, g in enumerate(gb[l]):
                    accb[l][i] += g / n
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - b1 ** self._step
        c2 = 1.0 - b2 ** self._step
        for l in range(len(self.W)):
            for i, row in enumerate(self.W[l]):
                m_row, v_row, g_row = self._mW[l][i], self._vW[l][i], accW[l][i]
                for j in range(len(row)):
                    g = g_row[j]
                    m_row[j] = b1 * m_row[j] + (1 - b1) * g
                    v_row[j] = b2 * v_row[j] + (1 - b2) * g * g
                    row[j] -= lr * (m_row[j] / c1) / (math.sqrt(v_row[j] / c2) + eps)
            for i in range(len(self.b[l])):
                g = accb[l][i]
                self._mb[l][i] = b1 * self._mb[l][i] + (1 - b1) * g
                self._vb[l][i] = b2 * self._vb[l][i] + (1 - b2) * g * g
                self.b[l][i] -= lr * (self._mb[l][i] / c1) / (
                    math.sqrt(self._vb[l][i] / c2) + eps)
        d = self.ema_decay
        for l in range(len(self.W)):
            for i, row in enumerate(self.W[l]):
                erow = self._emaW[l][i]
                for j in range(len(row)):
                    erow[j] = d * erow[j] + (1 - d) * row[j]
            for i in range(len(self.b[l])):
                self._emab[l][i] = d * self._emab[l][i] + (1 - d) * self.b[l][i]
        return total / n


def time_embedding(t, dim=16):
    """Sinusoidal embedding of a scalar time ``t`` in [0, 1]."""
    if dim % 2:
        raise ValueError("dim must be even")
    out = []
    for i in range(dim // 2):
        freq = math.exp(-math.log(10000.0) * i / max(1, dim // 2 - 1)) * 20.0
        out.append(math.sin(freq * t))
        out.append(math.cos(freq * t))
    return out
