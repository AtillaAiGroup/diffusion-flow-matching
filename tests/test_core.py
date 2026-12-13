import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from diffusion_flow_matching import (Diffusion, MLP, RectifiedFlow, Schedule,
                                     evaluate, sample_distribution, sample_grid)
from diffusion_flow_matching.metrics import mmd_rbf, mode_coverage, sliced_wasserstein


class TestNN(unittest.TestCase):
    def test_gradient_check(self):
        net = MLP([4, 6, 3], seed=1)
        x = [0.3, -0.7, 1.1, 0.2]
        target = [0.5, -0.2, 0.9]
        gW, gb = net.gradients(x, target)
        eps = 1e-6
        for l in range(len(net.W)):
            for i in range(len(net.W[l])):
                for j in range(len(net.W[l][i])):
                    orig = net.W[l][i][j]
                    net.W[l][i][j] = orig + eps
                    lp = net.loss(x, target)
                    net.W[l][i][j] = orig - eps
                    lm = net.loss(x, target)
                    net.W[l][i][j] = orig
                    self.assertAlmostEqual(gW[l][i][j], (lp - lm) / (2 * eps), places=5)

    def test_training_reduces_loss(self):
        rng = random.Random(0)
        xs = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(64)]
        ys = [[math.sin(x[0] + x[1])] for x in xs]
        net = MLP([2, 24, 24, 1], seed=0)
        first = net.train_batch(xs, ys, lr=3e-3)
        for _ in range(60):
            last = net.train_batch(xs, ys, lr=3e-3)
        self.assertLess(last, first * 0.5)


class TestSchedule(unittest.TestCase):
    def test_cosine_abar_monotone(self):
        for kind in ("cosine", "linear"):
            sch = Schedule(T=100, kind=kind)
            self.assertTrue(all(sch.abar[i] > sch.abar[i + 1] for i in range(99)))
            self.assertGreater(sch.abar[0], 0.9)
            self.assertLess(sch.abar[-1], 0.05)

    def test_q_sample_endpoints(self):
        sch = Schedule(T=200, kind="cosine")
        x0, eps = [1.0, -1.0], [0.5, 0.5]
        early = sch.q_sample(x0, 0, eps)
        late = sch.q_sample(x0, 199, eps)
        self.assertAlmostEqual(early[0], 1.0, delta=0.15)
        self.assertAlmostEqual(late[0], 0.5, delta=0.15)


class TestGenerative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pts, cls.labels = sample_distribution("two_moons", 2048, seed=0)
        cls.ref, _ = sample_distribution("two_moons", 512, seed=99)
        cls.diff = Diffusion(2, 2, T=100, hidden=32, seed=0)
        cls.diff.train(cls.pts, cls.labels, steps=500, batch=32)
        cls.flow = RectifiedFlow(2, 2, hidden=32, seed=0)
        cls.flow.train(cls.pts, cls.labels, steps=500, batch=32)

    def test_loss_decreases(self):
        h = self.diff.history
        self.assertLess(sum(h[-20:]) / 20, sum(h[:20]) / 20)
        hf = self.flow.history
        self.assertLess(sum(hf[-20:]) / 20, sum(hf[:20]) / 20)

    def test_ddim_beats_pure_noise(self):
        rng = random.Random(0)
        noise = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(256)]
        samples = self.diff.sample_ddim(256, steps=20, labels=[i % 2 for i in range(256)], seed=1)
        self.assertLess(sliced_wasserstein(samples, self.ref),
                        sliced_wasserstein(noise, self.ref))
        self.assertTrue(all(math.isfinite(v) for p in samples for v in p))

    def test_ddpm_and_langevin_finite(self):
        for samples in (self.diff.sample_ddpm(64, seed=1),
                        self.diff.sample_langevin(64, seed=1)):
            self.assertEqual(len(samples), 64)
            self.assertTrue(all(abs(v) < 10 for p in samples for v in p))

    def test_cfg_runs_and_shifts(self):
        plain = self.diff.sample_ddim(128, steps=20, labels=[0] * 128,
                                      guidance=0.0, seed=3)
        guided = self.diff.sample_ddim(128, steps=20, labels=[0] * 128,
                                       guidance=3.0, seed=3)
        self.assertNotEqual(plain, guided)

    def test_flow_few_steps(self):
        for steps in (1, 5, 20):
            samples = self.flow.sample(128, steps=steps, seed=1)
            self.assertTrue(all(math.isfinite(v) for p in samples for v in p))
        s20 = self.flow.sample(256, steps=20, labels=[i % 2 for i in range(256)], seed=1)
        self.assertLess(evaluate(s20, self.ref)["sliced_w1"], 0.35)

    def test_score_identity(self):
        # score = -eps / sqrt(1-abar) by construction
        sch = self.diff.schedule
        x = [0.4, -0.3]
        eps = self.diff.model.predict_eps(x, 50 / 99, 0)
        score = self.diff.model.score(x, 50, sch, label=0)
        for s, e in zip(score, eps):
            self.assertAlmostEqual(s, -e / sch.sqrt_1m_abar[50], places=9)


class TestMetricsAndData(unittest.TestCase):
    def test_mmd_self_near_zero(self):
        pts, _ = sample_distribution("rings", 200, seed=0)
        self.assertAlmostEqual(mmd_rbf(pts, pts), 0.0, places=9)

    def test_mode_coverage(self):
        centers = [(1.4 * math.cos(k * math.pi / 4), 1.4 * math.sin(k * math.pi / 4))
                   for k in range(8)]
        cov, counts = mode_coverage([list(c) for c in centers], centers)
        self.assertEqual(cov, 1.0)
        cov2, _ = mode_coverage([list(centers[0])], centers)
        self.assertEqual(cov2, 0.125)

    def test_grid_shapes(self):
        pts, labels = sample_grid(50, seed=0)
        self.assertEqual(len(pts[0]), 64)
        self.assertTrue(set(labels) <= set(range(5)))

    def test_notebook_valid(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "notebooks", "diffusion_flow_colab.ipynb")
        with open(path, encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        sources = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("colab.research.google.com", sources)
        self.assertIn("diffusion-flow-matching", sources)


if __name__ == "__main__":
    unittest.main()
