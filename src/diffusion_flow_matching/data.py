"""Toy 2-D distributions and a tiny image-like 8x8 grid dataset.

Every generator returns ``(points, labels)`` where points are lists of
floats.  These are the classic generative-modelling toys (two moons,
eight Gaussians, Swiss roll, rings, checkerboard) plus 8x8 binary
pattern "images" (bars / cross / ring / X) flattened to 64 dims, so the
same diffusion / flow machinery can be exercised beyond 2-D.
"""
from __future__ import annotations

import math
import random

DISTRIBUTIONS = ("two_moons", "eight_gaussians", "swiss_roll", "rings", "checkerboard")


def _two_moons(n, rng, noise=0.08):
    pts, labels = [], []
    for i in range(n):
        cls = i % 2
        theta = rng.random() * math.pi
        if cls == 0:
            x, y = math.cos(theta), math.sin(theta) - 0.25
        else:
            x, y = 1.0 - math.cos(theta), 0.25 - math.sin(theta)
        pts.append([x - 0.5 + rng.gauss(0, noise), y + rng.gauss(0, noise)])
        labels.append(cls)
    return pts, labels


def _eight_gaussians(n, rng, noise=0.09):
    centers = [(1.4 * math.cos(k * math.pi / 4), 1.4 * math.sin(k * math.pi / 4))
               for k in range(8)]
    pts, labels = [], []
    for i in range(n):
        cls = i % 8
        cx, cy = centers[cls]
        pts.append([cx + rng.gauss(0, noise), cy + rng.gauss(0, noise)])
        labels.append(cls)
    return pts, labels


def _swiss_roll(n, rng, noise=0.05):
    pts, labels = [], []
    for i in range(n):
        t = 0.6 + 2.6 * rng.random()
        r = 0.32 * t
        pts.append([r * math.cos(2.2 * t) + rng.gauss(0, noise),
                    r * math.sin(2.2 * t) + rng.gauss(0, noise)])
        labels.append(0 if t < 1.9 else 1)
    return pts, labels


def _rings(n, rng, noise=0.05):
    pts, labels = [], []
    for i in range(n):
        cls = i % 3
        radius = 0.45 + 0.45 * cls
        theta = rng.random() * 2 * math.pi
        pts.append([radius * math.cos(theta) + rng.gauss(0, noise),
                    radius * math.sin(theta) + rng.gauss(0, noise)])
        labels.append(cls)
    return pts, labels


def _checkerboard(n, rng, noise=0.02):
    pts, labels = [], []
    while len(pts) < n:
        x = rng.uniform(-1.6, 1.6)
        y = rng.uniform(-1.6, 1.6)
        cell = (int((x + 1.6) / 0.8) + int((y + 1.6) / 0.8)) % 2
        if cell == 0:
            pts.append([x + rng.gauss(0, noise), y + rng.gauss(0, noise)])
            labels.append(0 if x < 0 else 1)
    return pts, labels


_GENERATORS = {
    "two_moons": _two_moons,
    "eight_gaussians": _eight_gaussians,
    "swiss_roll": _swiss_roll,
    "rings": _rings,
    "checkerboard": _checkerboard,
}


def sample_distribution(name, n, seed=0):
    if name not in _GENERATORS:
        raise ValueError(f"unknown distribution {name!r}; choose from {DISTRIBUTIONS}")
    return _GENERATORS[name](n, random.Random(seed))


def n_classes(name):
    return {"two_moons": 2, "eight_gaussians": 8, "swiss_roll": 2,
            "rings": 3, "checkerboard": 2}[name]


# ---------------------------------------------------------------- 8x8 grid
GRID = 8
GRID_CLASSES = ("h_bars", "v_bars", "cross", "ring", "x_shape")


def _grid_template(cls):
    g = [[-1.0] * GRID for _ in range(GRID)]
    for r in range(GRID):
        for c in range(GRID):
            on = False
            if cls == 0:
                on = r in (1, 2, 5, 6)
            elif cls == 1:
                on = c in (1, 2, 5, 6)
            elif cls == 2:
                on = r in (3, 4) or c in (3, 4)
            elif cls == 3:
                d = math.hypot(r - 3.5, c - 3.5)
                on = 2.4 < d < 3.6
            elif cls == 4:
                on = abs(r - c) <= 1 or abs(r + c - 7) <= 1
            g[r][c] = 1.0 if on else -1.0
    return [v for row in g for v in row]


def sample_grid(n, seed=0, noise=0.25):
    """8x8 pattern images in [-1, 1]^64 with a class label each."""
    rng = random.Random(seed)
    templates = [_grid_template(c) for c in range(len(GRID_CLASSES))]
    pts, labels = [], []
    for i in range(n):
        cls = i % len(GRID_CLASSES)
        shift_r = rng.choice((-1, 0, 0, 1))
        shift_c = rng.choice((-1, 0, 0, 1))
        base = templates[cls]
        img = []
        for r in range(GRID):
            for c in range(GRID):
                sr = min(GRID - 1, max(0, r - shift_r))
                sc = min(GRID - 1, max(0, c - shift_c))
                v = base[sr * GRID + sc] + rng.gauss(0, noise)
                img.append(max(-1.3, min(1.3, v)))
        pts.append(img)
        labels.append(cls)
    return pts, labels


def grid_to_ascii(vec):
    chars = " .:-=+*#%@"
    lines = []
    for r in range(GRID):
        row = ""
        for c in range(GRID):
            v = vec[r * GRID + c]
            idx = int((max(-1.0, min(1.0, v)) + 1.0) / 2.0 * (len(chars) - 1))
            row += chars[idx] * 2
        lines.append(row)
    return "\n".join(lines)
