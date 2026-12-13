"""Command-line interface: demo | benchmark | grid."""
from __future__ import annotations

import argparse
import json
import math
import time

from .data import DISTRIBUTIONS, GRID_CLASSES, grid_to_ascii, n_classes, sample_distribution, sample_grid
from .diffusion import Diffusion
from .flow import RectifiedFlow
from .metrics import evaluate, mode_coverage
from .dashboard import scatter_svg


def _fmt(metrics):
    return "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def cmd_demo(args):
    pts, labels = sample_distribution(args.dist, 4096, seed=0)
    ref, _ = sample_distribution(args.dist, 1024, seed=99)
    nc = n_classes(args.dist)
    steps = 300 if args.fast else 1200
    print(f"training diffusion on {args.dist} ({steps} steps) ...")
    diff = Diffusion(2, nc, T=args.T, hidden=args.hidden, seed=0)
    diff.train(pts, labels, steps=steps, batch=32, log_every=steps // 4)
    print(f"held-out eps-MSE {diff.denoising_loss(ref, [0] * len(ref)):.4f}")
    panels = [("real", ref[:512], "#444444")]
    for name, samples in [
        ("DDIM-20", diff.sample_ddim(512, steps=20, seed=1)),
        ("DDPM", diff.sample_ddpm(256, seed=1)),
        ("Langevin (score)", diff.sample_langevin(256, seed=1)),
    ]:
        print(f"{name:18s} {_fmt(evaluate(samples, ref))}")
        panels.append((name, samples, "#e8760a"))
    print(f"training rectified flow ({steps} steps) ...")
    flow = RectifiedFlow(2, nc, hidden=args.hidden, seed=0)
    flow.train(pts, labels, steps=steps, batch=32, log_every=steps // 4)
    for k in (1, 5, 20):
        samples = flow.sample(512, steps=k, seed=1)
        print(f"{'flow-' + str(k):18s} {_fmt(evaluate(samples, ref))}")
        if k == 20:
            panels.append(("rectified flow-20", samples, "#0a6ee8"))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(scatter_svg(panels, title=f"diffusion-flow-matching: {args.dist}"))
        print(f"wrote {args.out}")


def cmd_benchmark(args):
    """Full measured comparison; prints a Markdown table + JSON."""
    results = {}
    for dist in (["two_moons", "eight_gaussians"] if not args.all else list(DISTRIBUTIONS)):
        pts, labels = sample_distribution(dist, 4096, seed=0)
        ref, _ = sample_distribution(dist, 1024, seed=99)
        nc = n_classes(dist)
        steps = 300 if args.fast else 800
        t0 = time.time()
        diff = Diffusion(2, nc, T=200, hidden=48, seed=0)
        diff.train(pts, labels, steps=steps, batch=32)
        flow = RectifiedFlow(2, nc, hidden=48, seed=0)
        flow.train(pts, labels, steps=steps, batch=32)
        bal = [i % nc for i in range(512)]  # balanced conditional sampling
        samplers = {
            "DDPM-200": lambda: diff.sample_ddpm(512, labels=bal, seed=1),
            "DDIM-50": lambda: diff.sample_ddim(512, steps=50, labels=bal, seed=1),
            "DDIM-20": lambda: diff.sample_ddim(512, steps=20, labels=bal, seed=1),
            "DDIM-5": lambda: diff.sample_ddim(512, steps=5, labels=bal, seed=1),
            "Langevin": lambda: diff.sample_langevin(512, labels=bal, seed=1),
            "Flow-20": lambda: flow.sample(512, steps=20, labels=bal, seed=1),
            "Flow-5": lambda: flow.sample(512, steps=5, labels=bal, seed=1),
            "Flow-1": lambda: flow.sample(512, steps=1, labels=bal, seed=1),
        }
        results[dist] = {}
        print(f"\n### {dist}  (train {time.time() - t0:.0f}s, steps={steps})")
        print("| sampler | MMD | sliced-W1 | energy | mean err | cov err |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, fn in samplers.items():
            m = evaluate(fn(), ref)
            results[dist][name] = m
            print(f"| {name} | {m['mmd_rbf']:.4f} | {m['sliced_w1']:.4f} | "
                  f"{m['energy']:.4f} | {m['mean_err']:.4f} | {m['cov_err']:.4f} |")
        if dist == "eight_gaussians":
            centers = [(1.4 * math.cos(k * math.pi / 4), 1.4 * math.sin(k * math.pi / 4))
                       for k in range(8)]
            for name, fn in samplers.items():
                cov, counts = mode_coverage(fn(), centers)
                results[dist][name]["mode_coverage"] = cov
                print(f"mode coverage {name}: {cov:.2f} counts={counts}")
        # CFG effect on class-conditional sampling
        if nc == 2:
            for w in (0.0, 1.0, 1.5, 2.0, 3.0):
                s = diff.sample_ddim(256, steps=20, labels=[0] * 256,
                                     guidance=w, seed=2)
                ref0, _ = sample_distribution(dist, 2048, seed=7)
                _, lab0 = sample_distribution(dist, 2048, seed=7)
                ref_cls = [p for p, l in zip(ref0, lab0) if l == 0]
                m = evaluate(s, ref_cls)
                print(f"CFG w={w} class0 {_fmt(m)}")
                results[dist][f"CFG-{w}"] = m
        print(f"flow straightness {flow.straightness():.4f}")
        results[dist]["straightness"] = flow.straightness()
    if args.json:
        print(json.dumps(results, indent=2))


def cmd_grid(args):
    pts, labels = sample_grid(4096, seed=0)
    steps = 200 if args.fast else 800
    print(f"training diffusion on 8x8 grid patterns ({steps} steps) ...")
    diff = Diffusion(64, len(GRID_CLASSES), T=200, hidden=64, seed=0)
    diff.train(pts, labels, steps=steps, batch=32, log_every=steps // 4)
    for cls, name in enumerate(GRID_CLASSES):
        samples = diff.sample_ddim(4, steps=30, labels=[cls] * 4,
                                   guidance=args.guidance, seed=cls)
        print(f"\n== {name} (CFG w={args.guidance}) ==")
        print(grid_to_ascii(samples[0]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="diffusion-flow-matching")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo")
    p.add_argument("--dist", default="two_moons", choices=DISTRIBUTIONS)
    p.add_argument("--T", type=int, default=1.0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--out", default="samples.svg")
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("benchmark")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_benchmark)
    p = sub.add_parser("grid")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--guidance", type=float, default=1.0)
    p.set_defaults(fn=cmd_grid)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
