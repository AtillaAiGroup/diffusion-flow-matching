"""Minimal end-to-end example: train diffusion + flow on two moons."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from diffusion_flow_matching import Diffusion, RectifiedFlow, evaluate, sample_distribution

pts, labels = sample_distribution("two_moons", 4096, seed=0)
ref, _ = sample_distribution("two_moons", 1024, seed=99)

diff = Diffusion(2, 2, T=200, hidden=48, seed=0)
diff.train(pts, labels, steps=700, batch=32, log_every=175)
print("DDIM-20 ", {k: round(v, 4) for k, v in
                   evaluate(diff.sample_ddim(512, steps=20, seed=1), ref).items()})

flow = RectifiedFlow(2, 2, hidden=48, seed=0)
flow.train(pts, labels, steps=700, batch=32, log_every=175)
print("flow-5  ", {k: round(v, 4) for k, v in
                   evaluate(flow.sample(512, steps=5, seed=1), ref).items()})
