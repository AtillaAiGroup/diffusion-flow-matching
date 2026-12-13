"""DDPM / DDIM / score-matching / classifier-free guidance, from scratch.

One epsilon-prediction network ``eps_theta(x_t, t, c)`` supports:

* **DDPM** ancestral sampling (Ho et al., 2020),
* **DDIM** deterministic / eta-interpolated sampling (Song et al., 2020),
* **score matching**: ``score = -eps / sqrt(1 - abar_t)`` is the gradient
  of ``log p_t(x)``; annealed Langevin dynamics samples with it directly
  (Song & Ermon, 2019),
* **classifier-free guidance** (Ho & Salimans, 2022): labels are dropped
  to a null token during training, and sampling extrapolates
  ``eps = eps_uncond + w * (eps_cond - eps_uncond)``.
"""
from __future__ import annotations

import math
import random

from .nn import MLP, time_embedding
from .schedules import Schedule

TIME_DIM = 16


class EpsilonModel:
    """Conditional epsilon predictor with a null label for CFG."""

    def __init__(self, dim, n_classes=2, hidden=48, seed=0):
        self.dim = dim
        self.n_classes = n_classes
        self.null = n_classes  # extra one-hot slot
        in_dim = dim + TIME_DIM + n_classes + 1
        self.net = MLP([in_dim, hidden, hidden, dim], seed=seed)

    def _features(self, x, t_frac, label):
        one_hot = [0.0] * (self.n_classes + 1)
        one_hot[label] = 1.0
        return list(x) + time_embedding(t_frac, TIME_DIM) + one_hot

    def predict_eps(self, x, t_frac, label):
        return self.net.predict(self._features(x, t_frac, label))

    def predict_eps_cfg(self, x, t_frac, label, guidance=1.0):
        """guidance w: 0 = unconditional, 1 = plain conditional, >1 = CFG."""
        if label is None:
            return self.predict_eps(x, t_frac, self.null)
        if guidance == 1.0:
            return self.predict_eps(x, t_frac, label)
        cond = self.predict_eps(x, t_frac, label)
        uncond = self.predict_eps(x, t_frac, self.null)
        return [u + guidance * (c - u) for c, u in zip(cond, uncond)]

    def score(self, x, t, schedule, label=None, guidance=1.0):
        """nabla_x log p_t(x) implied by the epsilon prediction."""
        eps = self.predict_eps_cfg(x, t / (schedule.T - 1), label, guidance)
        denom = schedule.sqrt_1m_abar[t]
        return [-e / denom for e in eps]


class Diffusion:
    """DDPM training + DDPM/DDIM/Langevin sampling around an EpsilonModel."""

    def __init__(self, dim, n_classes=2, T=200, schedule="cosine",
                 hidden=48, seed=0, label_dropout=0.1):
        self.dim = dim
        self.schedule = Schedule(T=T, kind=schedule)
        self.model = EpsilonModel(dim, n_classes, hidden=hidden, seed=seed)
        self.label_dropout = label_dropout
        self.rng = random.Random(seed + 1)
        self.history = []

    # ---------------------------------------------------------------- train
    def train(self, points, labels, steps=800, batch=32, lr=2e-3, log_every=0):
        rng, sch, model = self.rng, self.schedule, self.model
        model.net.reset_ema()
        n = len(points)
        for step in range(steps):
            xs, targets = [], []
            for _ in range(batch):
                i = rng.randrange(n)
                t = rng.randrange(sch.T)
                eps = [rng.gauss(0, 1) for _ in range(self.dim)]
                x_t = sch.q_sample(points[i], t, eps)
                label = labels[i]
                if rng.random() < self.label_dropout:
                    label = model.null
                xs.append(model._features(x_t, t / (sch.T - 1), label))
                targets.append(eps)
            # lr warmup + cosine decay
            frac = step / max(1, steps - 1)
            step_lr = lr * min(1.0, (step + 1) / 20.0) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * frac)))
            loss = model.net.train_batch(xs, targets, lr=step_lr)
            self.history.append(loss)
            if log_every and (step % log_every == 0 or step == steps - 1):
                print(f"step {step:5d}  eps-MSE {loss:.4f}")
        model.net.apply_ema()
        return self.history

    def denoising_loss(self, points, labels, trials=256, seed=123):
        """Held-out epsilon-MSE estimate (lower is better; ~1 = no signal)."""
        rng, sch, model = random.Random(seed), self.schedule, self.model
        total = 0.0
        for _ in range(trials):
            i = rng.randrange(len(points))
            t = rng.randrange(sch.T)
            eps = [rng.gauss(0, 1) for _ in range(self.dim)]
            x_t = sch.q_sample(points[i], t, eps)
            pred = model.predict_eps(x_t, t / (sch.T - 1), labels[i])
            total += sum((p - e) ** 2 for p, e in zip(pred, eps)) / self.dim
        return total / trials

    # --------------------------------------------------------------- sample
    def _init_noise(self, n, seed):
        rng = random.Random(seed)
        return [[rng.gauss(0, 1) for _ in range(self.dim)] for _ in range(n)], rng

    def sample_ddpm(self, n, labels=None, guidance=1.0, seed=0):
        """Ancestral DDPM sampling over all T steps."""
        sch, model = self.schedule, self.model
        xs, rng = self._init_noise(n, seed)
        labels = labels if labels is not None else [None] * n
        for t in range(sch.T - 1, -1, -1):
            beta, alpha, abar = sch.betas[t], sch.alphas[t], sch.abar[t]
            coef = beta / sch.sqrt_1m_abar[t]
            sigma = math.sqrt(beta) if t > 0 else 0.0
            for i in range(n):
                eps = model.predict_eps_cfg(xs[i], t / (sch.T - 1), labels[i], guidance)
                mean = [(x - coef * e) / math.sqrt(alpha) for x, e in zip(xs[i], eps)]
                xs[i] = [m + sigma * rng.gauss(0, 1) for m in mean]
        return xs

    def sample_ddim(self, n, steps=20, eta=0.0, labels=None, guidance=1.0, seed=0,
                    clip=3.0):
        """DDIM sampling on a subsequence of timesteps (eta=0 deterministic)."""
        sch, model = self.schedule, self.model
        if steps < 1 or steps > sch.T:
            raise ValueError("steps must be in [1, T]")
        ts = [round(i * (sch.T - 1) / max(1, steps - 1)) for i in range(steps)]
        ts = sorted(set(ts), reverse=True)
        xs, rng = self._init_noise(n, seed)
        labels = labels if labels is not None else [None] * n
        for k, t in enumerate(ts):
            t_prev = ts[k + 1] if k + 1 < len(ts) else -1
            abar = sch.abar[t]
            abar_prev = sch.abar[t_prev] if t_prev >= 0 else 1.0
            sigma = 0.0
            if eta > 0 and t_prev >= 0:
                sigma = eta * math.sqrt((1 - abar_prev) / (1 - abar)) * \
                    math.sqrt(max(0.0, 1 - abar / abar_prev))
            dir_coef = math.sqrt(max(0.0, 1 - abar_prev - sigma ** 2))
            for i in range(n):
                eps = model.predict_eps_cfg(xs[i], t / (sch.T - 1), labels[i], guidance)
                x0 = [max(-clip, min(clip, (x - sch.sqrt_1m_abar[t] * e) / sch.sqrt_abar[t]))
                      for x, e in zip(xs[i], eps)]
                xs[i] = [math.sqrt(abar_prev) * x0j + dir_coef * e
                         + sigma * rng.gauss(0, 1)
                         for x0j, e in zip(x0, eps)]
        return xs

    def sample_langevin(self, n, steps_per_level=10, levels=30, labels=None,
                        guidance=1.0, seed=0, step_scale=0.08):
        """Annealed Langevin dynamics driven by the learned score."""
        sch, model = self.schedule, self.model
        ts = [round(i * (sch.T - 1) / max(1, levels - 1)) for i in range(levels)]
        ts = sorted(set(ts), reverse=True)
        xs, rng = self._init_noise(n, seed)
        labels = labels if labels is not None else [None] * n
        for t in ts:
            sigma = sch.sqrt_1m_abar[t]
            # Step proportional to sigma^2: score magnitude scales as
            # 1/sigma, so a fixed step diverges at low noise levels.
            step = step_scale * sigma * sigma
            for _ in range(steps_per_level):
                for i in range(n):
                    s = model.score(xs[i], t, sch, labels[i], guidance)
                    xs[i] = [x + 0.5 * step * sj + math.sqrt(step) * rng.gauss(0, 1)
                             for x, sj in zip(xs[i], s)]
        return xs
