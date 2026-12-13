"""Sample-quality metrics for generative models (no FID theatre).

For 2-D toy data the honest, computable quantities are distribution
distances against held-out real samples: RBF-kernel MMD, sliced
Wasserstein-1, energy distance, mean/covariance error, plus mode
coverage for the eight-Gaussians benchmark.
"""
from __future__ import annotations

import math
import random


def _dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def mean_cov(points):
    n, d = len(points), len(points[0])
    mean = [sum(p[j] for p in points) / n for j in range(d)]
    cov = [[sum((p[i] - mean[i]) * (p[j] - mean[j]) for p in points) / n
            for j in range(d)] for i in range(d)]
    return mean, cov


def mmd_rbf(a, b, bandwidth=None, max_n=400, seed=0):
    """Biased RBF-kernel MMD^2 estimate (median-heuristic bandwidth)."""
    rng = random.Random(seed)
    a = rng.sample(a, min(max_n, len(a)))
    b = rng.sample(b, min(max_n, len(b)))
    if bandwidth is None:
        dists = sorted(math.sqrt(_dist2(a[i], b[i])) for i in range(min(len(a), len(b))))
        bandwidth = dists[len(dists) // 2] or 1.0
    gamma = 1.0 / (2.0 * bandwidth ** 2)

    def k_mean(xs, ys):
        return sum(math.exp(-gamma * _dist2(x, y)) for x in xs for y in ys) / (len(xs) * len(ys))

    return k_mean(a, a) + k_mean(b, b) - 2.0 * k_mean(a, b)


def sliced_wasserstein(a, b, n_proj=64, seed=0):
    """Sliced Wasserstein-1: mean 1-D W1 over random projections."""
    rng = random.Random(seed)
    d = len(a[0])
    total = 0.0
    n = min(len(a), len(b))
    a = rng.sample(a, n)
    b = rng.sample(b, n)
    for _ in range(n_proj):
        u = [rng.gauss(0, 1) for _ in range(d)]
        norm = math.sqrt(sum(v * v for v in u)) or 1.0
        u = [v / norm for v in u]
        pa = sorted(sum(x * uj for x, uj in zip(p, u)) for p in a)
        pb = sorted(sum(x * uj for x, uj in zip(p, u)) for p in b)
        total += sum(abs(x - y) for x, y in zip(pa, pb)) / n
    return total / n_proj


def energy_distance(a, b, max_n=300, seed=0):
    rng = random.Random(seed)
    a = rng.sample(a, min(max_n, len(a)))
    b = rng.sample(b, min(max_n, len(b)))

    def mean_dist(xs, ys):
        return sum(math.sqrt(_dist2(x, y)) for x in xs for y in ys) / (len(xs) * len(ys))

    return 2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)


def mode_coverage(samples, centers, radius=0.45):
    """Fraction of modes with at least one sample within ``radius``."""
    hit = 0
    counts = []
    for c in centers:
        k = sum(1 for s in samples if _dist2(s, c) <= radius ** 2)
        counts.append(k)
        hit += 1 if k > 0 else 0
    return hit / len(centers), counts


def evaluate(samples, reference):
    """Bundle of distribution distances (all lower-is-better)."""
    ms, cs = mean_cov(samples)
    mr, cr = mean_cov(reference)
    d = len(ms)
    return {
        "mmd_rbf": mmd_rbf(samples, reference),
        "sliced_w1": sliced_wasserstein(samples, reference),
        "energy": energy_distance(samples, reference),
        "mean_err": math.sqrt(sum((x - y) ** 2 for x, y in zip(ms, mr))),
        "cov_err": math.sqrt(sum((cs[i][j] - cr[i][j]) ** 2
                                 for i in range(d) for j in range(d))),
    }
