"""Non-régression du bug TRADES du 19/11 : sous précision mixte bf16, la perte TRADES ne donnait aucun
gradient aux conv ni à la couche linéaire (cache des poids de torch.autocast, voir train.trades_step).
Sur CPU, sans données ni entraînement : quelques secondes."""
import argparse
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import model  # noqa: E402
import train  # noqa: E402
from trades import kl_weights  # noqa: E402


class TradesAmpTests(unittest.TestCase):
    def test_all_weights_get_gradients_under_bf16(self):
        torch.manual_seed(0)
        x, y = torch.rand(8, 3, 32, 32), torch.randint(0, 10, (8,))
        for variant in ("linf", "both", "rho"):
            with self.subTest(variant=variant):
                net = model.Net(width=8)
                net.train()
                a = argparse.Namespace(variant=variant, eps=8 / 255, alpha=4 / 255, eps_l2=0.5, alpha_l2=0.25,
                                       steps=2, p=0.25, beta=1.0, beta_inf=None, beta_l2=None)
                loss, _, _, _ = train.trades_step(net, x, y, a, kl_weights(a), "cpu", torch.bfloat16,
                                                  True, 1.0)
                loss.backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, f"aucun gradient pour {name}")
                    self.assertGreater(p.grad.abs().sum().item(), 0.0, f"gradient nul pour {name}")
                self.assertTrue(net.training, "trades_step doit laisser le modèle en mode train")


if __name__ == "__main__":
    unittest.main()
