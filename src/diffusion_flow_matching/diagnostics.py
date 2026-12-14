"""Advanced generative-model diagnostics, computed honestly on toy data.

Everything here is a real, checkable quantity -- no borrowed image
benchmarks:

* :func:`frechet_feature_distance` -- a *FID-like* Frechet distance
  between Gaussians fitted in a deterministic synthetic feature space
  (:func:`synthetic_features`).  It is **not** Inception FID and must
  never be reported as FID; on 2-D data there is no Inception network.
* :func:`precision_recall` -- manifold precision/recall
  (Kynkaeaenniemi et al., NeurIPS 2019) plus density/coverage
  (Naeem et al., ICML 2020), from k-nearest-neighbour balls.
* :func:`solver_order_comparison` -- endpoint error of Euler / Heun /
  RK4 flow sampling against a high-resolution RK4 reference from the
  *same* initial noise, with fitted convergence orders.
* :func:`guidance_sweep` -- distribution distances, manifold metrics
  and diversity as a function of the classifier-free guidance weight.
* :func:`ode_log_likelihood` -- exact-change-of-variables likelihood
  of a flow ODE (Chen et al., NeurIPS 2018; FFJORD, Grathwohl et al.,
  ICLR 2019) with the divergence computed exactly by finite-difference
  Jacobian trace, or estimated with Hutchinson probes.

All functions are pure stdlib and typed; costs are quadratic in the
sample count where nearest neighbours are involved, so sample sizes
are capped by ``max_n`` subsampling where noted.
"""
from __future__ import annotations

import math
import random
from typing import (TYPE_CHECKING, Callable, Dict, List, Optional, Sequence,
                    Tuple)

from .metrics import evaluate, mean_cov
from .solvers import SOLVERS, SolverName, integrate, solver_nfe

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .flow import RectifiedFlow

Point = Sequence[float]
Points = Sequence[Point]
Velocity = Callable[[Sequence[float], float], Sequence[float]]


def _validate(points: Points, name: str) -> int:
    """Return the dimension, raising ``ValueError`` on malformed input."""
    if not points:
        raise ValueError(f"{name} must contain at least one point")
    dim = len(points[0])
    if dim == 0 or any(len(p) != dim for p in points):
        raise ValueError(f"{name} points must all share a non-zero dimension")
    if any(not math.isfinite(v) for p in points for v in p):
        raise ValueError(f"{name} contains non-finite values")
    return dim


def _dist(a: Point, b: Point) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ------------------------------------------------------- synthetic features
def synthetic_features(points: Points) -> List[List[float]]:
    """Deterministic feature map used by the FID-like distance.

    For 2-D points the features are
    ``[x, y, x^2, y^2, xy, sin(x), cos(y), exp(-||x||^2/2)]`` -- enough
    to see location, scale, correlation and simple non-Gaussian shape.
    For general dimension ``d`` they are ``[x_i, x_i^2, sin(x_i)]`` per
    coordinate plus the radial term.  The map is fixed and analytic;
    nothing is learned and no image network is involved.
    """
    dim = _validate(points, "points")
    out: List[List[float]] = []
    for p in points:
        r2 = sum(v * v for v in p)
        if dim == 2:
            x, y = p
            out.append([x, y, x * x, y * y, x * y,
                        math.sin(x), math.cos(y), math.exp(-0.5 * r2)])
        else:
            feats: List[float] = []
            for v in p:
                feats.extend([v, v * v, math.sin(v)])
            feats.append(math.exp(-0.5 * r2))
            out.append(feats)
    return out


def _jacobi_eigh(matrix: Sequence[Sequence[float]],
                 sweeps: int = 100, tol: float = 1e-12
                 ) -> Tuple[List[float], List[List[float]]]:
    """Eigendecomposition of a small symmetric matrix (cyclic Jacobi).

    Returns ``(eigenvalues, eigenvectors)`` where ``eigenvectors[i]``
    is the unit eigenvector for ``eigenvalues[i]``.
    """
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p]) \
                    if a[p][p] != a[q][q] else math.pi / 4.0
                # Rotate so that a[p][q] is annihilated; sign convention
                # verified against the analytic tests in test_diagnostics.
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    eigenvalues = [a[i][i] for i in range(n)]
    eigenvectors = [[v[row][i] for row in range(n)] for i in range(n)]
    return eigenvalues, eigenvectors


def _psd_sqrt(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Symmetric positive-semidefinite square root via eigendecomposition."""
    values, vectors = _jacobi_eigh(matrix)
    n = len(matrix)
    out = [[0.0] * n for _ in range(n)]
    for value, vec in zip(values, vectors):
        root = math.sqrt(max(0.0, value))
        for i in range(n):
            for j in range(n):
                out[i][j] += root * vec[i] * vec[j]
    return out


def _matmul(a: Sequence[Sequence[float]],
            b: Sequence[Sequence[float]]) -> List[List[float]]:
    n, m, p = len(a), len(b[0]), len(b)
    return [[sum(a[i][k] * b[k][j] for k in range(p)) for j in range(m)]
            for i in range(n)]


def frechet_feature_distance(
    generated: Points,
    reference: Points,
    feature_fn: Optional[Callable[[Points], List[List[float]]]] = None,
    ridge: float = 1e-6,
) -> float:
    """FID-like Frechet distance in a synthetic feature space.

    Fits a Gaussian to each set of features and returns
    ``||mu_g - mu_r||^2 + tr(C_g + C_r - 2 (C_g C_r)^{1/2})``,
    computed exactly for small feature dimension via a Jacobi
    eigendecomposition (no matrix-square-root iteration, no SciPy).

    This is the same *formula* as FID (Heusel et al., NeurIPS 2017)
    but with :func:`synthetic_features` instead of Inception
    activations.  Report it as "Frechet feature distance", never FID.

    Args:
        generated: Generated samples.
        reference: Held-out reference samples.
        feature_fn: Feature map; defaults to :func:`synthetic_features`.
            Pass ``lambda pts: [list(p) for p in pts]`` for the raw-space
            Frechet distance.
        ridge: Diagonal jitter added to both covariances for stability.
    """
    _validate(generated, "generated")
    _validate(reference, "reference")
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    fn = feature_fn or synthetic_features
    feats_g, feats_r = fn(generated), fn(reference)
    mu_g, cov_g = mean_cov(feats_g)
    mu_r, cov_r = mean_cov(feats_r)
    d = len(mu_g)
    for i in range(d):
        cov_g[i][i] += ridge
        cov_r[i][i] += ridge
    mean_term = sum((a - b) ** 2 for a, b in zip(mu_g, mu_r))
    sqrt_g = _psd_sqrt(cov_g)
    middle = _matmul(_matmul(sqrt_g, cov_r), sqrt_g)
    middle = [[0.5 * (middle[i][j] + middle[j][i]) for j in range(d)]
              for i in range(d)]
    eig_middle, _ = _jacobi_eigh(middle)
    trace_sqrt = sum(math.sqrt(max(0.0, v)) for v in eig_middle)
    trace_term = (sum(cov_g[i][i] for i in range(d))
                  + sum(cov_r[i][i] for i in range(d)) - 2.0 * trace_sqrt)
    return max(0.0, mean_term + trace_term)


# ------------------------------------------------- manifold precision/recall
def _subsample(points: Points, max_n: int, seed: int) -> List[List[float]]:
    pts = [list(p) for p in points]
    if len(pts) > max_n:
        pts = random.Random(seed).sample(pts, max_n)
    return pts


def _knn_radii(points: List[List[float]], k: int) -> List[float]:
    """Distance from each point to its k-th nearest neighbour (excl. self)."""
    radii = []
    for i, p in enumerate(points):
        dists = sorted(_dist(p, q) for j, q in enumerate(points) if j != i)
        radii.append(dists[k - 1])
    return radii


def precision_recall(
    generated: Points,
    reference: Points,
    k: int = 3,
    max_n: int = 512,
    seed: int = 0,
) -> Dict[str, float]:
    """Manifold precision/recall and density/coverage.

    Each reference point defines a ball whose radius is its distance
    to its ``k``-th nearest reference neighbour (and symmetrically
    for generated points).  Then, following Kynkaeaenniemi et al.
    (2019) and Naeem et al. (2020):

    * ``precision`` -- fraction of generated points inside some
      reference ball (fidelity);
    * ``recall`` -- fraction of reference points inside some
      generated ball (diversity / mode coverage);
    * ``density`` -- mean number of reference balls containing a
      generated point, normalised by ``k`` (can exceed 1);
    * ``coverage`` -- fraction of reference balls containing at least
      one generated point.

    Sets larger than ``max_n`` are subsampled with ``seed`` because
    the computation is quadratic.
    """
    _validate(generated, "generated")
    _validate(reference, "reference")
    if k < 1:
        raise ValueError("k must be >= 1")
    gen = _subsample(generated, max_n, seed)
    ref = _subsample(reference, max_n, seed + 1)
    if k >= min(len(gen), len(ref)):
        raise ValueError("k must be smaller than both sample sizes")
    radii_ref = _knn_radii(ref, k)
    radii_gen = _knn_radii(gen, k)
    # cross[i][j] = distance from generated i to reference j
    cross = [[_dist(g, r) for r in ref] for g in gen]
    precision_hits = 0
    density_total = 0
    for i in range(len(gen)):
        hits = sum(1 for j in range(len(ref)) if cross[i][j] <= radii_ref[j])
        density_total += hits
        precision_hits += 1 if hits > 0 else 0
    recall_hits = sum(
        1 for j in range(len(ref))
        if any(cross[i][j] <= radii_gen[i] for i in range(len(gen))))
    coverage_hits = sum(
        1 for j in range(len(ref))
        if any(cross[i][j] <= radii_ref[j] for i in range(len(gen))))
    return {
        "precision": precision_hits / len(gen),
        "recall": recall_hits / len(ref),
        "density": density_total / (k * len(gen)),
        "coverage": coverage_hits / len(ref),
    }


# ------------------------------------------------------------ solver order
def solver_order_comparison(
    flow: "RectifiedFlow",
    reference: Optional[Points] = None,
    steps_list: Sequence[int] = (1, 2, 5, 10, 20),
    methods: Sequence[SolverName] = SOLVERS,
    n: int = 256,
    labels: Optional[Sequence[Optional[int]]] = None,
    guidance: float = 1.0,
    seed: int = 1,
    reference_steps: int = 200,
) -> List[Dict[str, float]]:
    """Endpoint error of each ODE solver against a fine RK4 reference.

    Every solver starts from the *same* initial noise; the reference
    endpoint is RK4 with ``reference_steps`` steps from that noise, so
    the reported ``endpoint_rmse`` isolates integration error from
    model error.  ``sliced_w1`` against held-out ``reference`` data is
    included when ``reference`` is given (that mixes both errors, as a
    user of the sampler would experience them).

    Each row has ``method``, ``steps``, ``nfe``, ``endpoint_rmse``,
    ``endpoint_max`` and optionally ``sliced_w1``.
    """
    if n < 1 or reference_steps < 1:
        raise ValueError("n and reference_steps must be >= 1")
    rng = random.Random(seed)
    initial = [[rng.gauss(0.0, 1.0) for _ in range(flow.dim)]
               for _ in range(n)]
    labels_list: List[Optional[int]] = (
        list(labels) if labels is not None else [None] * n)
    if len(labels_list) != n:
        raise ValueError("labels must have length n")
    exact = flow.sample(n, steps=reference_steps, labels=labels_list,
                        guidance=guidance, method="rk4", initial=initial)
    rows: List[Dict[str, float]] = []
    for method in methods:
        for steps in steps_list:
            samples = flow.sample(n, steps=steps, labels=labels_list,
                                  guidance=guidance, method=method,
                                  initial=initial)
            sq = [sum((a - b) ** 2 for a, b in zip(s, e))
                  for s, e in zip(samples, exact)]
            row: Dict[str, float] = {
                "method": method,  # type: ignore[dict-item]
                "steps": float(steps),
                "nfe": float(solver_nfe(method, steps)),
                "endpoint_rmse": math.sqrt(sum(sq) / n),
                "endpoint_max": math.sqrt(max(sq)),
            }
            if reference is not None:
                from .metrics import sliced_wasserstein
                row["sliced_w1"] = sliced_wasserstein(samples, reference)
            rows.append(row)
    return rows


def estimate_convergence_order(rows: Sequence[Dict[str, float]],
                               method: SolverName,
                               error_key: str = "endpoint_rmse") -> float:
    """Fitted convergence order: slope of log(error) vs log(steps).

    Returns ``p`` in ``error ~ steps^{-p}`` from a least-squares fit
    over the rows for ``method`` with positive error.  For a smooth
    velocity field the fitted ``p`` should approach the classical
    order (Euler 1, Heun 2, RK4 4) before model/round-off floors.
    """
    pts = [(math.log(r["steps"]), math.log(r[error_key]))
           for r in rows if r["method"] == method and r[error_key] > 0]
    if len({x for x, _ in pts}) < 2:
        raise ValueError(f"need >= 2 distinct step counts for {method!r}")
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    denom = sum((x - mx) ** 2 for x, _ in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / denom
    return -slope


# ------------------------------------------------------------ guidance sweep
def guidance_sweep(
    sample_fn: Callable[[float], List[List[float]]],
    reference: Points,
    weights: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
    k: int = 3,
) -> List[Dict[str, float]]:
    """Diagnostics as a function of classifier-free guidance weight.

    ``sample_fn(w)`` must return generated samples at guidance weight
    ``w`` (the caller fixes the seed/labels, so rows are comparable).
    Each row reports the weight, the :func:`.metrics.evaluate`
    distances, the FID-like :func:`frechet_feature_distance`,
    manifold precision/recall, and ``mean_radius`` -- the mean
    distance of samples from their own centroid, a simple diversity
    proxy that typically shrinks as guidance over-concentrates samples.
    """
    _validate(reference, "reference")
    rows: List[Dict[str, float]] = []
    for w in weights:
        samples = sample_fn(float(w))
        _validate(samples, "samples")
        metrics = evaluate(samples, reference)
        manifold = precision_recall(samples, reference, k=k)
        centroid, _ = mean_cov(samples)
        row: Dict[str, float] = {"guidance": float(w), "n": float(len(samples))}
        row.update(metrics)
        row["frechet_feature"] = frechet_feature_distance(samples, reference)
        row["precision"] = manifold["precision"]
        row["recall"] = manifold["recall"]
        row["mean_radius"] = (sum(_dist(s, centroid) for s in samples)
                              / len(samples))
        rows.append(row)
    return rows


# ------------------------------------------------------------- ODE likelihood
def divergence(
    velocity: Velocity,
    x: Sequence[float],
    t: float,
    probes: Optional[Sequence[Sequence[float]]] = None,
    fd_eps: float = 1e-4,
) -> float:
    """Divergence ``tr(dv/dx)`` of a velocity field at ``(x, t)``.

    With ``probes=None`` the trace is exact up to central-finite-
    difference error (``2 * dim`` extra evaluations).  With Rademacher
    ``probes`` it is the Hutchinson estimator
    ``mean_eps eps^T (dv/dx) eps`` evaluated by central differences
    along each probe -- unbiased for the trace, with variance that
    shrinks as ``1 / len(probes)``.
    """
    dim = len(x)
    if fd_eps <= 0:
        raise ValueError("fd_eps must be > 0")
    if probes is None:
        total = 0.0
        for j in range(dim):
            xp = list(x)
            xm = list(x)
            xp[j] += fd_eps
            xm[j] -= fd_eps
            vp, vm = velocity(xp, t), velocity(xm, t)
            total += (vp[j] - vm[j]) / (2.0 * fd_eps)
        return total
    if not probes:
        raise ValueError("probes must be non-empty when given")
    total = 0.0
    for eps in probes:
        if len(eps) != dim:
            raise ValueError("probe dimension must match x")
        xp = [xj + fd_eps * e for xj, e in zip(x, eps)]
        xm = [xj - fd_eps * e for xj, e in zip(x, eps)]
        vp, vm = velocity(xp, t), velocity(xm, t)
        total += sum(e * (a - b) for e, a, b in zip(eps, vp, vm)) / (2.0 * fd_eps)
    return total / len(probes)


def ode_log_likelihood(
    velocity: Velocity,
    points: Points,
    steps: int = 50,
    method: SolverName = "rk4",
    n_probes: int = 1,
    seed: int = 0,
    exact_trace: bool = False,
    fd_eps: float = 1e-4,
) -> List[float]:
    """Log-density ``log p_1(x)`` of points under a flow ODE.

    Integrates the augmented system ``(x, I)`` backwards from
    ``t = 1`` to ``t = 0`` with ``dx/dt = v(x, t)`` and
    ``dI/dt = div v(x, t)``, then applies the instantaneous change of
    variables formula with a standard-normal base:
    ``log p_1(x_1) = log N(x_0; 0, I) + I(0)`` where ``I`` was
    accumulated along the backward trajectory (equivalently
    ``log p_1 = log p_0 - int_0^1 div v dt``).

    The divergence is exact (finite-difference Jacobian trace) when
    ``exact_trace`` is true; otherwise each point gets ``n_probes``
    fixed Rademacher Hutchinson probes, held constant along its
    trajectory as in FFJORD.  Accuracy is limited by the solver step
    count and by how well ``velocity`` was trained -- this measures
    the model's own density, not the data density.
    """
    dim = _validate(points, "points")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not exact_trace and n_probes < 1:
        raise ValueError("n_probes must be >= 1")
    rng = random.Random(seed)
    out: List[float] = []
    for point in points:
        probes = None if exact_trace else [
            [1.0 if rng.random() < 0.5 else -1.0 for _ in range(dim)]
            for _ in range(n_probes)]

        def derivative(t: float, state: Sequence[float],
                       _probes=probes) -> List[float]:
            x = state[:dim]
            v = velocity(x, t)
            div = divergence(velocity, x, t, probes=_probes, fd_eps=fd_eps)
            return list(v) + [div]

        final = integrate(derivative, list(point) + [0.0],
                          t0=1.0, t1=0.0, steps=steps, method=method)
        x0, integral = final[:dim], final[dim]
        log_base = -0.5 * (dim * math.log(2.0 * math.pi)
                           + sum(v * v for v in x0))
        out.append(log_base + integral)
    return out


def mean_nats_per_dim(log_likelihoods: Sequence[float], dim: int) -> float:
    """Mean negative log-likelihood in nats per dimension (lower better)."""
    if not log_likelihoods or dim < 1:
        raise ValueError("need non-empty log_likelihoods and dim >= 1")
    return -sum(log_likelihoods) / (len(log_likelihoods) * dim)
