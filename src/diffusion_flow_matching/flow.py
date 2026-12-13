"""Flow matching and rectified flow, from scratch.

Rectified flow (Liu et al., 2023) / flow matching (Lipman et al., 2023):
interpolate ``x_t = (1 - t) z + t x_1`` with ``z ~ N(0, I)`` and regress
the constant velocity ``x_1 - z``.  Sampling integrates the learned ODE
``dx/dt = v_theta(x, t)`` with Euler (or Heun) steps.  ``reflow`` runs
one rectification round: generate (z, x_1) pairs from the current model
and retrain on them, which straightens trajectories and makes few-step
sampling more accurate.  Classifier-free guidance works exactly as in
the diffusion model via label dropout.
"""
from __future__ import annotations

import math
import random

from .diffusion import EpsilonModel


class RectifiedFlow:
    """Velocity-field model with the same conditional architecture."""

    def __init__(self, dim, n_classes=2, hidden=48, seed=0, label_dropout=0.1):
        self.dim = dim
        self.model = EpsilonModel(dim, n_classes, hidden=hidden, seed=seed)
        self.label_dropout = label_dropout
        self.rng = random.Random(seed + 7)
        self.history = []

    def velocity(self, x, t, label=None, guidance=1.0):
        return self.model.predict_eps_cfg(x, t, label, guidance)

    def train(self, points, labels, steps=800, batch=32, lr=2e-3,
              pairs=None, log_every=0):
        """Train on data points, or on explicit (z, x1, label) reflow pairs."""
        rng, model = self.rng, self.model
        model.net.reset_ema()
        n = len(pairs) if pairs is not None else len(points)
        for step in range(steps):
            xs, targets = [], []
            for _ in range(batch):
                i = rng.randrange(n)
                t = rng.random()
                if pairs is not None:
                    z, x1, label = pairs[i]
                else:
                    x1, label = points[i], labels[i]
                    z = [rng.gauss(0, 1) for _ in range(self.dim)]
                if rng.random() < self.label_dropout:
                    label = model.null
                x_t = [(1 - t) * zj + t * xj for zj, xj in zip(z, x1)]
                xs.append(model._features(x_t, t, label))
                targets.append([xj - zj for zj, xj in zip(z, x1)])
            frac = step / max(1, steps - 1)
            step_lr = lr * min(1.0, (step + 1) / 20.0) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * frac)))
            loss = model.net.train_batch(xs, targets, lr=step_lr)
            self.history.append(loss)
            if log_every and (step % log_every == 0 or step == steps - 1):
                print(f"step {step:5d}  velocity-MSE {loss:.4f}")
        model.net.apply_ema()
        return self.history

    def sample(self, n, steps=20, labels=None, guidance=1.0, seed=0,
               method="euler", return_pairs=False):
        """Integrate the ODE from t=0 (noise) to t=1 (data)."""
        if method not in ("euler", "heun"):
            raise ValueError("method must be 'euler' or 'heun'")
        rng = random.Random(seed)
        xs = [[rng.gauss(0, 1) for _ in range(self.dim)] for _ in range(n)]
        starts = [list(x) for x in xs]
        labels = labels if labels is not None else [None] * n
        dt = 1.0 / steps
        for k in range(steps):
            t = k * dt
            for i in range(n):
                v = self.velocity(xs[i], t, labels[i], guidance)
                if method == "heun" and k < steps - 1:
                    x_pred = [x + dt * vj for x, vj in zip(xs[i], v)]
                    v2 = self.velocity(x_pred, t + dt, labels[i], guidance)
                    xs[i] = [x + dt * 0.5 * (a + b) for x, a, b in zip(xs[i], v, v2)]
                else:
                    xs[i] = [x + dt * vj for x, vj in zip(xs[i], v)]
        if return_pairs:
            return xs, list(zip(starts, xs, [l if l is not None else 0 for l in labels]))
        return xs

    def straightness(self, n=128, steps=20, seed=0):
        """Mean |x1 - z - v(z,0)| / |x1 - z|: 0 = perfectly straight paths."""
        xs, pairs = self.sample(n, steps=steps, seed=seed, return_pairs=True)
        total = 0.0
        for z, x1, _ in pairs:
            v0 = self.velocity(z, 0.0)
            num = math.sqrt(sum((x1j - zj - vj) ** 2 for zj, x1j, vj in zip(z, x1, v0)))
            den = math.sqrt(sum((x1j - zj) ** 2 for zj, x1j in zip(z, x1))) or 1.0
            total += num / den
        return total / n

    def reflow(self, n_pairs=2048, steps=600, batch=32, lr=2e-3, seed=0,
               sample_steps=50, labels=None):
        """One rectification round; returns straightness before/after."""
        before = self.straightness(seed=seed)
        if labels is None:
            labels = [i % self.model.n_classes for i in range(n_pairs)]
        _, pairs = self.sample(n_pairs, steps=sample_steps, seed=seed + 1,
                                labels=labels, return_pairs=True)
        self.train(None, None, steps=steps, batch=batch, lr=lr, pairs=pairs)
        after = self.straightness(seed=seed)
        return {"straightness_before": before, "straightness_after": after}
