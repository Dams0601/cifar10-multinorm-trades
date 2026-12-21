"""Attaque TRADES à norme choisie image par image (rho, rand, rho_thr) : une seule attaque sur le batch entier
doit donner exactement les mêmes images adversariales que l'ancien découpage en deux sous-batchs (une attaque
L∞ sur les images du masque False, une attaque L2 sur celles du masque True), et respecter les deux budgets.
Sur CPU, sans données ni entraînement : quelques secondes."""
import argparse
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import model  # noqa: E402
import trades  # noqa: E402


def args(variant="rand", p=0.25):
    return argparse.Namespace(variant=variant, p=p, eps=8 / 255, alpha=4 / 255, eps_l2=0.5, alpha_l2=0.25, steps=3)


def image_noise(t):
    """Remplace torch.randn_like : un « bruit » fixé par le contenu de chaque image. Une image part ainsi du
    même point, qu'elle soit attaquée seule dans un sous-batch ou au milieu du batch entier."""
    return torch.sin(1000.0 * t)


class MixedNormAttackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = model.Net(width=8).eval()
        self.x = torch.rand(16, 3, 32, 32)
        self.y = torch.randint(0, 10, (16,))
        with torch.no_grad():
            self.p_nat = F.softmax(self.net.logits(self.x), dim=1)
        self.m = torch.zeros(16, dtype=torch.bool)
        self.m[[1, 4, 5, 11]] = True                      # 4 images sur 16 en L2, comme rand avec p = 0,25

    def test_same_as_split_into_two_sub_batches(self):
        a = args()
        with mock.patch.object(trades.torch, "randn_like", image_noise):
            fused = trades.kl_attack(self.net, self.x, self.p_nat, a, self.m)
            split = self.x.clone()                        # l'ancienne implémentation : deux attaques successives
            split[~self.m] = trades.kl_attack(self.net, self.x[~self.m], self.p_nat[~self.m], a, False)
            split[self.m] = trades.kl_attack(self.net, self.x[self.m], self.p_nat[self.m], a, True)
        torch.testing.assert_close(fused, split, rtol=0, atol=1e-6)

    def test_budgets_and_pixel_range(self):
        a = args()
        xa = trades.kl_attack(self.net, self.x, self.p_nat, a, self.m)
        d = (xa - self.x).flatten(1)
        self.assertLessEqual(d[~self.m].abs().max().item(), a.eps + 1e-6)          # L∞ ≤ 8/255
        self.assertLessEqual(d[self.m].norm(dim=1).max().item(), a.eps_l2 + 1e-5)  # L2 ≤ 0,5
        self.assertGreater(d[self.m].abs().max().item(), a.eps)    # les images L2 sortent bien de la boîte L∞
        self.assertGreaterEqual(xa.min().item(), 0.0)
        self.assertLessEqual(xa.max().item(), 1.0)

    def test_attack_increases_kl(self):
        a = args()
        xa = trades.kl_attack(self.net, self.x, self.p_nat, a, self.m)
        x0 = (self.x + 0.001 * torch.randn_like(self.x)).clamp(0, 1)
        with torch.no_grad():
            kl = lambda z: trades.kl_per_image(F.log_softmax(self.net.logits(z), 1), self.p_nat).mean().item()  # noqa: E731
            self.assertGreater(kl(xa), 10 * kl(x0))

    def test_trades_adv_masks(self):
        for variant, p in (("rand", 0.25), ("rho", 0.25), ("rho", 0.5), ("rho_thr", 0.25)):
            with self.subTest(variant=variant, p=p):
                net = model.Net(width=8).train()
                xs, info = trades.trades_adv(net, self.x, self.y, args(variant, p))
                self.assertEqual(len(xs), 1)
                self.assertEqual(xs[0].shape, self.x.shape)
                if variant != "rho_thr":
                    self.assertAlmostEqual(info["frac_l2"], round(p * 16) / 16)
                self.assertTrue(net.training, "trades_adv doit remettre le modèle en mode train")

    def test_l2_box_caps_only_l2_images(self):
        """--l2-box : les images L2 respectent ‖δ‖₂ ≤ ε₂ ET ‖δ‖∞ ≤ box ; les images L∞ ne changent pas."""
        a, capped = args(), args()
        capped.l2_box = 8 / 255
        with mock.patch.object(trades.torch, "randn_like", image_noise):
            free = trades.kl_attack(self.net, self.x, self.p_nat, a, self.m)
            box = trades.kl_attack(self.net, self.x, self.p_nat, capped, self.m)
        d = (box - self.x).flatten(1)
        self.assertLessEqual(d[self.m].abs().max().item(), 8 / 255 + 1e-6)
        self.assertLessEqual(d[self.m].norm(dim=1).max().item(), a.eps_l2 + 1e-5)
        self.assertGreater((free - self.x).flatten(1)[self.m].abs().max().item(), 8 / 255)   # sans plafond : au-delà
        torch.testing.assert_close(box[~self.m], free[~self.m], rtol=0, atol=1e-6)

    def test_rand_batch_one_norm_per_batch(self):
        """rand_batch : tout le batch dans la même norme, L2 avec une fréquence ≈ p sur de nombreux batchs."""
        a = args("rand_batch", 0.25)
        fracs = [trades.l2_mask(self.net, self.x, self.y, a, 1.0)[0].float().mean().item() for _ in range(400)]
        self.assertTrue(all(f in (0.0, 1.0) for f in fracs))
        self.assertAlmostEqual(sum(fracs) / len(fracs), 0.25, delta=0.07)   # ± 3,2 écarts-types binomiaux
        for p, expected in ((0.0, 0.0), (1.0, 1.0)):
            m, rho = trades.l2_mask(self.net, self.x, self.y, args("rand_batch", p), 1.0)
            self.assertEqual(m.float().mean().item(), expected)
            self.assertIsNone(rho)


if __name__ == "__main__":
    unittest.main()
