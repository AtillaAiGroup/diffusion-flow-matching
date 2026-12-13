"""Noise schedules for DDPM-style diffusion (linear and cosine)."""
from __future__ import annotations

import math


class Schedule:
    """Precomputed beta/alpha arrays for a T-step forward process.

    q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)
    """

    def __init__(self, T=200, kind="cosine"):
        if T < 2:
            raise ValueError("T must be >= 2")
        self.T = T
        self.kind = kind
        if kind == "linear":
            lo, hi = 1e-4 * (1000 / T), 0.02 * (1000 / T)
            hi = min(hi, 0.1)
            self.betas = [lo + (hi - lo) * i / (T - 1) for i in range(T)]
        elif kind == "cosine":
            # Nichol & Dhariwal (2021) cosine schedule via abar directly.
            s = 0.008
            def abar_fn(t):
                return math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
            a0 = abar_fn(0)
            self.betas = []
            prev = 1.0
            for i in range(T):
                abar = abar_fn(i + 1) / a0
                # Cap beta: at small T the cosine tail otherwise gives
                # alpha_t ~ 0, which makes ancestral sampling explode
                # under an imperfect epsilon model.
                beta = min(0.1, max(1e-5, 1.0 - abar / prev))
                self.betas.append(beta)
                prev = abar
        else:
            raise ValueError(f"unknown schedule {kind!r}")
        self.alphas = [1.0 - b for b in self.betas]
        self.abar = []
        acc = 1.0
        for a in self.alphas:
            acc *= a
            self.abar.append(acc)
        self.sqrt_abar = [math.sqrt(a) for a in self.abar]
        self.sqrt_1m_abar = [math.sqrt(max(0.0, 1.0 - a)) for a in self.abar]

    def q_sample(self, x0, t, eps):
        """Sample x_t given x_0, timestep t (0-based) and noise eps."""
        sa, sb = self.sqrt_abar[t], self.sqrt_1m_abar[t]
        return [sa * x + sb * e for x, e in zip(x0, eps)]

    def snr(self, t):
        return self.abar[t] / max(1e-12, 1.0 - self.abar[t])
