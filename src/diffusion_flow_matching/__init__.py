"""diffusion-flow-matching: DDPM, DDIM, score matching, rectified flow
and classifier-free guidance from scratch in pure-stdlib Python."""

from .data import DISTRIBUTIONS, GRID_CLASSES, sample_distribution, sample_grid
from .diffusion import Diffusion, EpsilonModel
from .flow import RectifiedFlow
from .metrics import evaluate, mmd_rbf, mode_coverage, sliced_wasserstein
from .nn import MLP, time_embedding
from .schedules import Schedule

__version__ = "0.1.0"
__all__ = [
    "DISTRIBUTIONS", "GRID_CLASSES", "Diffusion", "EpsilonModel", "MLP",
    "RectifiedFlow", "Schedule", "evaluate", "mmd_rbf", "mode_coverage",
    "sample_distribution", "sample_grid", "sliced_wasserstein",
    "time_embedding",
]
