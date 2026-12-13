# Diffusion & Flow Matching

![Measured results](docs/assets/results.svg)

![Architecture](docs/assets/architecture.svg)


[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtillaAiGroup/diffusion-flow-matching/blob/main/notebooks/diffusion_flow_colab.ipynb)
[![CI](https://github.com/AtillaAiGroup/diffusion-flow-matching/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/diffusion-flow-matching/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

**DDPM, DDIM, score matching, classifier-free guidance, and rectified flow
— implemented from scratch in pure-stdlib Python.** No PyTorch, no NumPy,
no autodiff: a hand-written MLP with manual backpropagation, Adam, and
EMA weights drives every model in this repository.

By [AtillAI](https://atillai.ir) · [Colab notebook](notebooks/diffusion_flow_colab.ipynb) · [Methods](docs/methods.md)

## Overview

One conditional epsilon/velocity network $\theta(x, t, c)$ — input
$[x,\ \text{sinusoidal}(t),\ \text{one-hot}(c)]$, two tanh hidden layers —
supports five generative formulations:

| Component | Formulation | Reference |
|---|---|---|
| DDPM | $\epsilon$-prediction, linear/cosine schedules, ancestral sampling | Ho et al., NeurIPS 2020; Nichol & Dhariwal, ICML 2021 |
| DDIM | deterministic ($\eta=0$) / stochastic updates on a timestep subsequence, $\hat x_0$ clipping | Song et al., ICLR 2021 |
| Score matching | $\nabla_x\log p_t(x) = -\epsilon_\theta/\sqrt{1-\bar\alpha_t}$, annealed Langevin dynamics | Song & Ermon, NeurIPS 2019 |
| Classifier-free guidance | 10% label dropout to a null token; $\hat\epsilon = \epsilon_\varnothing + w(\epsilon_c-\epsilon_\varnothing)$ | Ho & Salimans, 2022 |
| Rectified flow | $x_t=(1-t)z+tx_1$, velocity regression, Euler/Heun ODE sampling, one **reflow** round | Lipman et al., ICLR 2023; Liu et al., ICLR 2023 |

Data: five 2-D distributions (two moons, eight Gaussians, Swiss roll,
rings, checkerboard) and an 8×8 binary-pattern image-like dataset
(64-dim, 5 classes) so the same machinery runs beyond 2-D.

## Results

Measured with this code, seed 0: 4,096 training points, 800 Adam steps
(batch 32, lr 2e-3 warmup+cosine), hidden width 48, $T=200$ cosine
schedule, EMA decay 0.995. Metrics against 1,024 held-out points,
512 generated samples with balanced class labels. Lower is better.
Reproduce with `python -m diffusion_flow_matching benchmark`.

**Two moons**

| Sampler | NFE | MMD² | sliced-W1 | energy | mean err | cov err |
|---|---:|---:|---:|---:|---:|---:|
| DDPM | 200 | 0.0022 | 0.0935 | 0.0156 | 0.0284 | 0.0299 |
| DDIM | 50 | 0.0025 | 0.0910 | 0.0169 | 0.0334 | 0.0858 |
| DDIM | 20 | 0.0018 | 0.0960 | 0.0169 | 0.0271 | 0.0926 |
| DDIM | 5 | 0.0160 | 0.1846 | 0.0483 | 0.0536 | 0.5324 |
| Langevin (score) | 300 | 0.0040 | 0.1202 | 0.0174 | 0.0314 | 0.1477 |
| Rectified flow | 20 | 0.0053 | 0.1000 | 0.0173 | 0.0167 | 0.0730 |
| Rectified flow | 5 | 0.0087 | 0.1096 | 0.0218 | 0.0197 | 0.1421 |
| Rectified flow | 1 | 0.0308 | 0.2128 | 0.0863 | 0.0502 | 0.3953 |
| **Reflowed flow** | 5 | **0.0066** | **0.1034** | — | — | — |
| **Reflowed flow** | 1 | **0.0166** | **0.1389** | — | — | — |

One reflow round (1,024 generated pairs, 300 steps) cuts trajectory
straightness error 0.781 → 0.508 and 1-step sliced-W1 0.213 → 0.139.

**Eight Gaussians** (mode coverage = 1.00 for every sampler)

| Sampler | NFE | MMD² | sliced-W1 | energy | cov err |
|---|---:|---:|---:|---:|---:|
| DDPM | 200 | 0.0002 | 0.1202 | 0.0225 | 0.0510 |
| DDIM | 20 | 0.0012 | 0.1199 | 0.0241 | 0.1137 |
| DDIM | 5 | 0.0008 | 0.0928 | 0.0160 | 0.1844 |
| Langevin (score) | 300 | 0.0019 | 0.1783 | 0.0441 | 0.0979 |
| Rectified flow | 20 | 0.0001 | 0.0957 | 0.0145 | 0.0169 |
| Rectified flow | 5 | **0.0001** | **0.0802** | **0.0113** | 0.0271 |
| Rectified flow | 1 | 0.0108 | 0.2211 | 0.0740 | 0.7348 |

**Classifier-free guidance** (two moons, DDIM-20, class 0, distance to
held-out class-0 points): $w=0$ (unconditional) sliced-W1 0.417 →
$w=1$ (conditional) 0.170 → $w=1.5$ 0.250 → $w=3$ 0.428. Guidance
steers, but at this model scale extrapolation beyond $w=1$ degrades
sample quality — reported as measured, not as hoped.

Training loss: diffusion $\epsilon$-MSE 1.04 → 0.36 (two moons),
1.04 → 0.23 (eight Gaussians); flow velocity-MSE 1.60 → 0.89 and
2.12 → 0.47 respectively.

## Installation

```bash
git clone https://github.com/AtillaAiGroup/diffusion-flow-matching
cd diffusion-flow-matching
pip install -e .          # zero dependencies, Python >= 3.10
```

Or run without installing: `PYTHONPATH=src python -m diffusion_flow_matching demo --fast`

## Usage

```bash
python -m diffusion_flow_matching demo --dist two_moons        # train + sample + SVG panels
python -m diffusion_flow_matching demo --dist rings --fast
python -m diffusion_flow_matching benchmark                    # measured table above
python -m diffusion_flow_matching benchmark --all --json
python -m diffusion_flow_matching grid                         # 8x8 patterns, ASCII samples
```

```python
from diffusion_flow_matching import Diffusion, RectifiedFlow, sample_distribution, evaluate

pts, labels = sample_distribution("two_moons", 4096, seed=0)
ref, _ = sample_distribution("two_moons", 1024, seed=99)
bal = [i % 2 for i in range(512)]

diff = Diffusion(2, n_classes=2, T=200, hidden=48, seed=0)
diff.train(pts, labels, steps=800, batch=32)
print(evaluate(diff.sample_ddim(512, steps=20, labels=bal, seed=1), ref))
print(evaluate(diff.sample_langevin(512, labels=bal, seed=1), ref))   # score-based

flow = RectifiedFlow(2, n_classes=2, hidden=48, seed=0)
flow.train(pts, labels, steps=800, batch=32)
print(flow.reflow())                       # straighten trajectories
print(evaluate(flow.sample(512, steps=5, labels=bal, seed=1), ref))
```

## Notebook

[`notebooks/diffusion_flow_colab.ipynb`](notebooks/diffusion_flow_colab.ipynb)
is self-contained (the exact package source inline) and runs top-to-bottom
on a free Colab CPU in a few minutes: training, all samplers, CFG sweep,
reflow, eight-Gaussians mode coverage, 8×8 grid generation, plots.

## Repository layout

```
src/diffusion_flow_matching/
  nn.py          MLP, manual backprop, Adam, EMA, time embedding
  schedules.py   linear / cosine beta schedules, q(x_t|x_0)
  diffusion.py   DDPM training, DDPM/DDIM/Langevin sampling, CFG, score
  flow.py        rectified flow, Euler/Heun sampling, straightness, reflow
  data.py        2-D distributions, 8x8 grid patterns
  metrics.py     MMD, sliced Wasserstein, energy distance, mode coverage
  dashboard.py   dependency-free SVG sample panels
  cli.py         demo | benchmark | grid
notebooks/       Colab notebook (self-contained)
tests/           gradient check, schedule, sampler and metric tests
docs/methods.md  derivations and references
```

## Scope and limitations

- Toy-scale by design: 2-D distributions and 8×8 patterns, MLP backbone.
  This is a reference implementation of the formulations, not an
  image-generation system; no FID or image-quality claim is made.
- Metrics are distribution distances against held-out samples of the
  same toy distribution.
- Pure-Python training is minutes-scale at this size; the point is that
  every gradient is visible and checkable (the test suite finite-difference
  checks backprop).

## Citation

```bibtex
@software{diffusion_flow_matching,
  title  = {Diffusion & Flow Matching from Scratch},
  author = {AtillAI},
  year   = {2026},
  url    = {https://github.com/AtillaAiGroup/diffusion-flow-matching}
}
```

## References

Ho, Jain & Abbeel (2020) · Song, Meng & Ermon (2020) · Song & Ermon (2019) ·
Ho & Salimans (2022) · Lipman et al. (2023) · Liu, Gong & Liu (2023) ·
Nichol & Dhariwal (2021). Full citations in [docs/methods.md](docs/methods.md).

## License

MIT — see [LICENSE](LICENSE). Built by [AtillAI](https://atillai.ir).

---

## خلاصه فارسی

پیاده‌سازی کامل **DDPM، DDIM، اسکور مچینگ، راهنمایی بدون کلاسیفایر (CFG)
و رکتفاید فلو** از صفر، فقط با کتابخانه استاندارد پایتون — بدون PyTorch و
بدون NumPy. شبکه MLP با بک‌پروپ دستی، Adam و EMA آموزش می‌بیند؛ روی
توزیع‌های دوبعدی (دو ماه، هشت گاوسی و…) و الگوهای تصویری ۸×۸ ارزیابی
شده و همه اعداد جدول بالا با همین کد اندازه‌گیری شده‌اند. نوت‌بوک کولب
خودکفا است و از بالا تا پایین اجرا می‌شود.

```bash
pip install -e .
python -m diffusion_flow_matching demo --dist two_moons
python -m diffusion_flow_matching benchmark
```
