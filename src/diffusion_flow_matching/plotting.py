"""Pastel lab-notebook plotting (matplotlib optional).

The house style for this repository is a *lilac / mint / peach pastel
lab notebook*: warm cream paper (``#FFF8EC``), deep plum ink, dashed
lilac gridlines and soft filled markers.  It is deliberately distinct
from a default matplotlib figure so charts are recognisable at a
glance in the README and notebook.

Matplotlib is an **optional** dependency (``pip install
"diffusion-flow-matching[plots]"``).  Importing this module never
imports matplotlib; each plotting function imports it lazily and
raises an informative :class:`ImportError` when it is missing, so the
zero-dependency core keeps working without it.  The dependency-free
SVG fallback lives in :mod:`.dashboard`.

Every ``plot_*`` function follows the same contract:

* ``out=None`` returns the matplotlib ``Figure`` (notebook use);
* ``out="chart"`` or ``out="chart."``-style stems / directories write
  **both** ``chart.png`` and ``chart.svg`` and return the paths;
* ``out="chart.png"`` / ``out="chart.svg"`` writes only that format.

Parent directories are created as needed and figures are closed
after saving.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import (Any, Dict, List, Mapping, Optional, Sequence, Tuple,
                    Union)

PAPER = "#FFF8EC"   # warm cream figure background
INK = "#2E2A3B"     # deep plum text / axes
GRID = "#D8CFE8"    # dashed lilac gridlines
#: Lilac, mint, peach, sky, rose, butter -- the pastel lab palette.
PASTEL_PALETTE: Tuple[str, ...] = (
    "#8E7CC3",  # lilac (deep enough to read on cream)
    "#3FA98A",  # mint
    "#E8836B",  # peach
    "#5B8DC9",  # sky
    "#D96C9E",  # rose
    "#C9A227",  # butter
    "#7A6FA0",  # muted violet-grey (reference / baseline)
)
REFERENCE_COLOR = PASTEL_PALETTE[-1]

OutPath = Union[str, Path, None]
Points = Sequence[Sequence[float]]


def _require_matplotlib() -> Any:
    """Import matplotlib (Agg-safe) or raise an informative error."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on env
        if isinstance(exc, ModuleNotFoundError) and \
                (exc.name or "").split(".")[0] != "matplotlib":
            # matplotlib is installed but its own import chain is
            # broken (e.g. a missing stdlib module); say so instead
            # of misleadingly claiming matplotlib itself is absent.
            raise ImportError(
                f"matplotlib is present but failed to import: {exc} "
                "(the core library and dashboard.scatter_svg need no "
                "dependencies)") from exc
        raise ImportError(
            "plotting requires matplotlib, which is optional: "
            'pip install "diffusion-flow-matching[plots]" '
            "(the core library and dashboard.scatter_svg need no "
            "dependencies)") from exc
    return plt


def apply_pastel_style(plt: Any) -> None:
    """Apply the pastel lab-notebook rcParams to a pyplot module."""
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "axes.grid": True,
        "font.size": 9.5,
        "legend.frameon": True,
        "legend.facecolor": PAPER,
        "legend.edgecolor": GRID,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
    })


def save_figure(fig: Any, out: Union[str, Path], dpi: int = 200) -> List[Path]:
    """Save ``fig`` as PNG and/or SVG according to ``out``; close it.

    A ``.png``/``.svg`` suffix selects that single format; any other
    path is treated as a stem and both ``<stem>.png`` and
    ``<stem>.svg`` are written.  Returns the written paths.
    """
    path = Path(out)
    suffix = path.suffix.lower()
    if suffix in (".png", ".svg"):
        targets = [path]
    elif suffix == "":
        targets = [path.with_suffix(".png"), path.with_suffix(".svg")]
    else:
        raise ValueError(f"unsupported plot format {suffix!r}; use .png/.svg "
                         "or a stem for both")
    written: List[Path] = []
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, facecolor=PAPER, bbox_inches="tight")
        written.append(target)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return written


def _finish(fig: Any, out: OutPath) -> Any:
    """Return the figure, or save it (PNG+SVG) and return the paths."""
    if out is None:
        return fig
    return save_figure(fig, out)


def _panels_list(
        panels: Union[Mapping[str, Points], Sequence[Tuple[str, Points]]]
) -> List[Tuple[str, Points]]:
    items = list(panels.items()) if isinstance(panels, Mapping) else list(panels)
    if not items:
        raise ValueError("panels must be non-empty")
    for name, pts in items:
        if not pts or any(len(p) < 2 for p in pts):
            raise ValueError(f"panel {name!r} needs 2-D points")
    return items


def plot_sample_panels(
    panels: Union[Mapping[str, Points], Sequence[Tuple[str, Points]]],
    out: OutPath = None,
    title: str = "Generated samples",
    lim: Optional[float] = None,
    cols: int = 3,
) -> Any:
    """Scatter panels of 2-D samples, one pastel colour per panel."""
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    items = _panels_list(panels)
    if lim is None:
        # 99th percentile, so a few outlier samples do not shrink the
        # panels; points beyond lim are clipped by the axes.
        magnitudes = sorted(abs(v) for _, pts in items
                            for p in pts for v in p[:2])
        p99 = magnitudes[min(len(magnitudes) - 1,
                             int(0.99 * len(magnitudes)))]
        lim = max(1.6, min(3.5, p99 * 1.15))
    cols = max(1, min(cols, len(items)))
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows),
                             squeeze=False)
    for idx, (name, pts) in enumerate(items):
        ax = axes[idx // cols][idx % cols]
        color = PASTEL_PALETTE[idx % len(PASTEL_PALETTE)]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=9,
                   c=color, alpha=0.55, edgecolors="none")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.tick_params(labelsize=8)
    for idx in range(len(items), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    return _finish(fig, out)


def _smooth(values: Sequence[float], window: int) -> List[float]:
    if window <= 1 or len(values) < 2:
        return list(values)
    out: List[float] = []
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
        out.append(running / min(i + 1, window))
    return out


def plot_training_curves(
    histories: Mapping[str, Sequence[float]],
    out: OutPath = None,
    title: str = "Training loss",
    ylabel: str = "loss",
    smooth_window: int = 20,
) -> Any:
    """Loss histories with a faint raw trace and a smoothed pastel line."""
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not histories or any(len(h) == 0 for h in histories.values()):
        raise ValueError("histories must be non-empty sequences")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for idx, (name, hist) in enumerate(histories.items()):
        color = PASTEL_PALETTE[idx % len(PASTEL_PALETTE)]
        xs = list(range(len(hist)))
        ax.plot(xs, hist, color=color, alpha=0.25, linewidth=0.9)
        ax.plot(xs, _smooth(hist, smooth_window), color=color, label=name)
    ax.set_xlabel("optimiser step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return _finish(fig, out)


def plot_solver_order(
    rows: Sequence[Mapping[str, Any]],
    out: OutPath = None,
    title: str = "Flow ODE solver order (endpoint error vs NFE)",
) -> Any:
    """Log-log endpoint RMSE vs NFE per solver, from diagnostics rows.

    ``rows`` are dicts as returned by
    :func:`.diagnostics.solver_order_comparison`.  When rows carry
    ``sliced_w1`` a second panel shows sample quality vs NFE, making
    the equal-NFE comparison (e.g. Heun-10 vs Euler-20) explicit.
    """
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not rows:
        raise ValueError("rows must be non-empty")
    methods: List[str] = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(str(row["method"]))
    has_w1 = all("sliced_w1" in row for row in rows)
    fig, axes = plt.subplots(1, 2 if has_w1 else 1,
                             figsize=(10.5 if has_w1 else 6.4, 4.2),
                             squeeze=False)
    markers = {"euler": "o", "heun": "s", "rk4": "^"}
    for idx, method in enumerate(methods):
        sel = sorted((r for r in rows if r["method"] == method),
                     key=lambda r: r["nfe"])
        color = PASTEL_PALETTE[idx % len(PASTEL_PALETTE)]
        axes[0][0].plot([r["nfe"] for r in sel],
                        [max(r["endpoint_rmse"], 1e-12) for r in sel],
                        marker=markers.get(method, "o"), color=color,
                        label=method)
        if has_w1:
            axes[0][1].plot([r["nfe"] for r in sel],
                            [r["sliced_w1"] for r in sel],
                            marker=markers.get(method, "o"), color=color,
                            label=method)
    axes[0][0].set_xscale("log")
    axes[0][0].set_yscale("log")
    axes[0][0].set_xlabel("function evaluations (NFE)")
    axes[0][0].set_ylabel("endpoint RMSE vs fine RK4")
    axes[0][0].set_title("integration error")
    axes[0][0].legend()
    if has_w1:
        axes[0][1].set_xscale("log")
        axes[0][1].set_xlabel("function evaluations (NFE)")
        axes[0][1].set_ylabel("sliced Wasserstein-1 (lower better)")
        axes[0][1].set_title("sample quality")
        axes[0][1].legend()
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    return _finish(fig, out)


def plot_guidance_sweep(
    rows: Sequence[Mapping[str, Any]],
    out: OutPath = None,
    title: str = "Classifier-free guidance sweep",
) -> Any:
    """Guidance weight vs distances (left) and precision/recall (right).

    ``rows`` are dicts as returned by
    :func:`.diagnostics.guidance_sweep`.
    """
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not rows:
        raise ValueError("rows must be non-empty")
    sel = sorted(rows, key=lambda r: r["guidance"])
    weights = [r["guidance"] for r in sel]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for idx, key in enumerate(("sliced_w1", "frechet_feature")):
        if all(key in r for r in sel):
            axes[0].plot(weights, [r[key] for r in sel], marker="o",
                         color=PASTEL_PALETTE[idx], label=key)
    axes[0].axvline(1.0, color=GRID, linestyle=":")
    axes[0].set_xlabel("guidance weight w  (0=uncond, 1=cond)")
    axes[0].set_ylabel("distance to held-out class samples")
    axes[0].set_title("fidelity distances (lower better)")
    axes[0].legend()
    for idx, key in enumerate(("precision", "recall")):
        if all(key in r for r in sel):
            axes[1].plot(weights, [r[key] for r in sel], marker="s",
                         color=PASTEL_PALETTE[idx + 2], label=key)
    axes[1].axvline(1.0, color=GRID, linestyle=":")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("guidance weight w")
    axes[1].set_ylabel("manifold score")
    axes[1].set_title("precision / recall (higher better)")
    axes[1].legend()
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    return _finish(fig, out)


def plot_metric_bars(
    metrics_by_sampler: Mapping[str, Mapping[str, float]],
    metric: str = "sliced_w1",
    out: OutPath = None,
    title: Optional[str] = None,
) -> Any:
    """Horizontal pastel bars comparing samplers on one metric."""
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not metrics_by_sampler:
        raise ValueError("metrics_by_sampler must be non-empty")
    names = list(metrics_by_sampler)
    values = []
    for name in names:
        if metric not in metrics_by_sampler[name]:
            raise ValueError(f"sampler {name!r} has no metric {metric!r}")
        values.append(metrics_by_sampler[name][metric])
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(names) + 1.6))
    colors = [PASTEL_PALETTE[i % len(PASTEL_PALETTE)] for i in range(len(names))]
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1],
                   edgecolor=INK, linewidth=0.5, alpha=0.85)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {value:.4f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel(f"{metric} (lower is better)")
    ax.set_title(title or f"Sampler comparison: {metric}")
    ax.set_xlim(0, max(values) * 1.18 if max(values) > 0 else 1.0)
    fig.tight_layout()
    return _finish(fig, out)


def plot_schedules(
    schedules: Mapping[str, Any],
    out: OutPath = None,
    title: str = "Noise schedules",
) -> Any:
    """``abar_t`` and log-SNR curves for one or more schedules.

    ``schedules`` maps a label to a :class:`.schedules.Schedule`
    (duck-typed: needs ``abar`` and ``T``).
    """
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not schedules:
        raise ValueError("schedules must be non-empty")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for idx, (name, sch) in enumerate(schedules.items()):
        color = PASTEL_PALETTE[idx % len(PASTEL_PALETTE)]
        ts = list(range(sch.T))
        axes[0].plot(ts, sch.abar, color=color, label=name)
        snr = [math.log(max(a, 1e-12) / max(1.0 - a, 1e-12)) for a in sch.abar]
        axes[1].plot(ts, snr, color=color, label=name)
    axes[0].set_xlabel("timestep t")
    axes[0].set_ylabel(r"$\bar\alpha_t$ (signal retained)")
    axes[0].set_title("cumulative signal")
    axes[0].legend()
    axes[1].set_xlabel("timestep t")
    axes[1].set_ylabel(r"$\log \mathrm{SNR}_t$")
    axes[1].set_title("log signal-to-noise ratio")
    axes[1].legend()
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    return _finish(fig, out)


def plot_trajectories(
    trajectories: Sequence[Points],
    out: OutPath = None,
    reference: Optional[Points] = None,
    title: str = "Flow trajectories (noise to data)",
) -> Any:
    """ODE trajectories in 2-D: start (circle) to end (star)."""
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not trajectories or any(len(traj) < 2 for traj in trajectories):
        raise ValueError("trajectories must contain paths of >= 2 points")
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    if reference:
        ax.scatter([p[0] for p in reference], [p[1] for p in reference],
                   s=8, c=REFERENCE_COLOR, alpha=0.30, edgecolors="none",
                   label="held-out data")
    for idx, traj in enumerate(trajectories):
        color = PASTEL_PALETTE[idx % (len(PASTEL_PALETTE) - 1)]
        ax.plot([p[0] for p in traj], [p[1] for p in traj], color=color,
                alpha=0.75, linewidth=1.3)
        ax.scatter([traj[0][0]], [traj[0][1]], s=42, c=color,
                   marker="o", edgecolors=INK, linewidths=0.5, zorder=5)
        ax.scatter([traj[-1][0]], [traj[-1][1]], s=90, c=color,
                   marker="*", edgecolors=INK, linewidths=0.5, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    if reference:
        ax.legend()
    fig.tight_layout()
    return _finish(fig, out)


def plot_likelihood_histogram(
    values: Sequence[float],
    out: OutPath = None,
    title: str = "Held-out flow log-likelihood",
    xlabel: str = r"$\log p_1(x)$ (nats)",
) -> Any:
    """Histogram of per-point log-likelihoods with the mean marked."""
    plt = _require_matplotlib()
    apply_pastel_style(plt)
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("values must be non-empty and finite")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(list(values), bins=min(24, max(6, len(values) // 4)),
            color=PASTEL_PALETTE[0], edgecolor=INK, linewidth=0.5, alpha=0.80)
    mean = sum(values) / len(values)
    ax.axvline(mean, color=PASTEL_PALETTE[2], linestyle="--",
               label=f"mean = {mean:.3f} nats")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("held-out points")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return _finish(fig, out)
