"""Attaques PGD / FGSM et critère ρ : budgets respectés, attaques efficaces, identités du papier.
Sur CPU, sans données ni entraînement : quelques secondes."""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import model  # noqa: E402
from attacks import _project_l2, check_constraints, fgsm, pgd  # noqa: E402
from multinorm import density  # noqa: E402


def small_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 32), nn.ReLU(), nn.Linear(32, 10)).eval()


def batch(n=16):
    g = torch.Generator().manual_seed(1)
    return torch.rand(n, 3, 8, 8, generator=g), torch.randint(0, 10, (n,), generator=g)


class AttackTests(unittest.TestCase):
    def test_pgd_respects_budget_and_pixel_range(self):
        net, (x, y) = small_net(), batch()
        for norm, eps in (("linf", 8 / 255), ("l2", 0.5)):
            for random_start in (True, False):
                with self.subTest(norm=norm, random_start=random_start):
                    x_adv = pgd(net, x, y, eps, alpha=2.5 * eps / 10, steps=10, norm=norm, random_start=random_start)
                    c = check_constraints(x, x_adv, eps, norm)
                    self.assertTrue(c["budget_ok"] and c["range_ok"], c)

    def test_pgd_increases_the_loss(self):
        net, (x, y) = small_net(), batch(64)
        clean = F.cross_entropy(net(x), y)
        for norm, eps in (("linf", 8 / 255), ("l2", 0.5)):
            with self.subTest(norm=norm):
                x_adv = pgd(net, x, y, eps, alpha=2.5 * eps / 10, steps=10, norm=norm)
                self.assertGreater(F.cross_entropy(net(x_adv), y).item(), clean.item())

    def test_targeted_pgd_decreases_target_loss(self):
        net, (x, _) = small_net(), batch(64)
        target = torch.full((64,), 3)
        before = F.cross_entropy(net(x), target)
        x_adv = pgd(net, x, None, 0.1, alpha=0.02, steps=10, target=target)
        self.assertLess(F.cross_entropy(net(x_adv), target).item(), before.item())

    def test_fgsm_is_one_signed_step(self):
        net, (x, y) = small_net(), batch()
        eps = 4 / 255
        xg = x.clone().requires_grad_(True)
        g, = torch.autograd.grad(F.cross_entropy(net(xg), y, reduction="sum"), xg)
        expected = (x + eps * g.sign()).clamp(0, 1)
        torch.testing.assert_close(fgsm(net, x, y, eps), expected)

    def test_l2_projection_only_shrinks_long_perturbations(self):
        d = torch.zeros(2, 1, 2, 2)
        d[0, 0, 0, 0], d[1, 0, 0, 0] = 0.3, 3.0
        p = _project_l2(d, 1.0)
        torch.testing.assert_close(p[0], d[0])                           # déjà dans la boule : inchangé
        self.assertAlmostEqual(p[1].norm().item(), 1.0, places=6)         # ramené sur la sphère

    def test_rho_bounds(self):
        # 1 <= ‖g‖₁ / ‖g‖₂ <= √d, avec égalité pour un gradient concentré sur un pixel ou uniforme
        d = 3 * 8 * 8
        one_hot = torch.zeros(1, 3, 8, 8)
        one_hot[0, 0, 0, 0] = 5.0
        self.assertAlmostEqual(density(one_hot).item(), 1.0, places=5)
        self.assertAlmostEqual(density(torch.ones(1, 3, 8, 8)).item(), d ** 0.5, places=4)
        r = density(torch.randn(100, 3, 8, 8))
        self.assertTrue(((r >= 1) & (r <= d ** 0.5 + 1e-4)).all())


@unittest.skipUnless((ROOT / model.Net.model_file).exists(), "checkpoint absent")
class SubmittedCheckpointTests(unittest.TestCase):
    def test_submitted_checkpoint_loads_and_outputs_log_probabilities(self):
        net = model.Net().load_for_testing(str(ROOT))
        self.assertEqual(net.config["arch"], "preact18")
        with torch.no_grad():
            out = net(torch.rand(4, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (4, 10))
        torch.testing.assert_close(out.exp().sum(1), torch.ones(4))


if __name__ == "__main__":
    unittest.main()
