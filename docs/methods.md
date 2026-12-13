# Methods

Notation: data $x_0 \sim p_\text{data}$, noise $\epsilon \sim \mathcal N(0,I)$,
label $c$ (with a null token $\varnothing$ used for classifier-free guidance).

## DDPM

Forward process with schedule $\beta_t$ (linear or cosine, Nichol &
Dhariwal 2021), $\alpha_t = 1-\beta_t$, $\bar\alpha_t=\prod_{s\le t}\alpha_s$:

$$q(x_t|x_0)=\mathcal N(\sqrt{\bar\alpha_t}\,x_0,\,(1-\bar\alpha_t)I)$$

Training minimises the simplified objective (Ho et al. 2020)

$$\mathcal L=\mathbb E_{x_0,t,\epsilon}\big\|\epsilon-\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\,t,\,c)\big\|^2$$

with $c$ replaced by $\varnothing$ with probability 0.1. Ancestral sampling
uses $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta\big)$
and variance $\beta_t$.

## DDIM

Deterministic ($\eta=0$) or partially stochastic updates on a subsequence
of timesteps (Song et al. 2020), via the predicted clean point
$\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta)/\sqrt{\bar\alpha_t}$.

## Score matching

$\nabla_x \log p_t(x) = -\epsilon_\theta(x,t)/\sqrt{1-\bar\alpha_t}$, so the
epsilon network *is* a denoising score model. `sample_langevin` runs
annealed Langevin dynamics (Song & Ermon 2019) over decreasing noise levels.

## Classifier-free guidance

$\hat\epsilon = \epsilon_\theta(x,t,\varnothing) + w\,(\epsilon_\theta(x,t,c)-\epsilon_\theta(x,t,\varnothing))$
(Ho & Salimans 2022). $w=0$ is unconditional, $w=1$ plain conditional,
$w>1$ extrapolates toward the class.

## Rectified flow / flow matching

$x_t=(1-t)z+t x_1$, $z\sim\mathcal N(0,I)$; regress velocity
$v_\theta(x_t,t,c)\approx x_1-z$ (Lipman et al. 2023; Liu et al. 2023).
Sampling integrates $dx/dt=v_\theta$ (Euler or Heun). One **reflow** round
retrains on the model's own $(z,x_1)$ couplings, straightening trajectories;
`straightness()` reports $\mathbb E\|x_1-z-v_\theta(z,0)\|/\|x_1-z\|$.

## Architecture and optimisation

One conditional MLP for every model: input $[x,\ \text{sinusoidal}(t),\
\text{one-hot}(c)]$, two tanh hidden layers (default width 48), linear
output. Manual backpropagation (gradient-checked), Adam, lr warmup +
cosine decay, batch 32. No autodiff framework, no NumPy.

## Metrics

Against held-out real samples: RBF-kernel MMD² (median heuristic),
sliced Wasserstein-1 (64 projections), energy distance, mean/covariance
error, and mode coverage on eight Gaussians. All lower-is-better except
coverage. These are distribution distances on toy data — not FID, and no
claim about image-scale generation is made.

## References

- Ho, Jain, Abbeel (2020). Denoising Diffusion Probabilistic Models. NeurIPS.
- Song, Meng, Ermon (2020). Denoising Diffusion Implicit Models. ICLR 2021.
- Song, Ermon (2019). Generative Modeling by Estimating Gradients of the
  Data Distribution. NeurIPS.
- Ho, Salimans (2022). Classifier-Free Diffusion Guidance. NeurIPS workshop.
- Lipman et al. (2023). Flow Matching for Generative Modeling. ICLR.
- Liu, Gong, Liu (2023). Flow Straight and Fast: Rectified Flow. ICLR.
- Nichol, Dhariwal (2021). Improved Denoising Diffusion Probabilistic
  Models. ICML.
