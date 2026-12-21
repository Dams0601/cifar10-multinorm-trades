"""Le classement par ρ tient-il sur des modèles TRADES, avec la perte de TRADES ? (relecture du rapport, point M6)

L'analyse de départ (src/analyse_rho.py) validait ρ sur un run PGD-AT, avec ρ pris en un point aléatoire de la boîte
L∞ et une vérité terrain fondée sur la CE. La variante `rho` de TRADES utilise autre chose : ρ sur l'image PROPRE
(trades.clean_rho, gradient de la CE, modèle en mode eval) et une attaque qui maximise la KL. Ici, pour chaque
checkpoint, sur les images de validation 0 à n-1 (jamais le test) :
    ρ        : « clean » (comme dans TRADES) et « randpt » (comme dans analyse_rho.py, multinorm.dual_choice) ;
    vérité   : « ce » = norme où PGD-K fait le plus monter la CE ; « kl » = norme où l'attaque KL de TRADES
               (trades.kl_attack, K pas) fait le plus monter KL(p(x) ‖ p(x')) ;
    sorties  : nombre d'images dont la pire norme est L2 (les « positifs » de l'AUC), part sous le seuil ε₂/ε∞,
               AUC = P(ρ d'une image pire-L∞ > ρ d'une image pire-L2).
Rayons d'entraînement (8/255 et 0,5), comme dans l'entraînement et dans analyse_rho.py.

    python src/analyse_rho_trades.py --ckpt-dirs runs/trades_b9_both_s1/best runs/relu_k5/epochs/ep15 \
        --n 5000 --device cuda --out results/rho_trades.csv
"""
import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from analyse_rho import auc  # noqa: E402
from attacks import pgd  # noqa: E402
from data import first_n, get_loaders  # noqa: E402
from model import Net  # noqa: E402
from multinorm import dual_choice  # noqa: E402
from trades import clean_rho, kl_attack, kl_per_image  # noqa: E402


def per_image(net, x, y, a, bs):
    out = {k: [] for k in ["rho_clean", "rho_randpt", "ce_inf", "ce_2", "kl_inf", "kl_2"]}
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        out["rho_clean"].append(clean_rho(net, xb, yb).detach())
        out["rho_randpt"].append(dual_choice(net, xb, yb, a.eps, a.eps_l2)[1].detach())
        xi = pgd(net, xb, yb, a.eps, a.alpha, a.steps, norm="linf")
        x2 = pgd(net, xb, yb, a.eps_l2, a.alpha_l2, a.steps, norm="l2")
        with torch.no_grad():
            p_nat = F.softmax(net.logits(xb).float(), 1)
        ki = kl_attack(net, xb, p_nat, a, l2=False)
        k2 = kl_attack(net, xb, p_nat, a, l2=True)
        with torch.no_grad():
            for key, xa in [("inf", xi), ("2", x2)]:
                out["ce_" + key].append(F.cross_entropy(net(xa).float(), yb, reduction="none"))
            for key, xa in [("inf", ki), ("2", k2)]:
                out["kl_" + key].append(kl_per_image(F.log_softmax(net.logits(xa).float(), 1), p_nat))
    return {k: torch.cat(v).cpu() for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dirs", nargs="+", required=True, help="dossiers contenant models/default_model.pth")
    p.add_argument("--n", type=int, default=5000, help="images de validation 0 à n-1 (5000 max)")
    p.add_argument("--steps", type=int, default=10, help="pas des attaques qui définissent la vraie pire norme")
    p.add_argument("--eps", type=float, default=8 / 255)
    p.add_argument("--eps-l2", type=float, default=0.5)
    p.add_argument("--bs", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "rho_trades.csv"))
    p.add_argument("--data-dir", default=os.environ.get("DATALAB_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    a = SimpleNamespace(steps=args.steps, eps=args.eps, alpha=2.5 * args.eps / args.steps, eps_l2=args.eps_l2,
                        alpha_l2=2.5 * args.eps_l2 / args.steps)
    thr = a.eps_l2 / a.eps
    _, val_loader, _ = get_loaders(args.data_dir, num_workers=0)
    x, y = first_n(val_loader, args.n, dev)

    rows = []
    for c in args.ckpt_dirs:
        t0 = time.time()
        torch.manual_seed(args.seed)
        net = Net().to(dev)
        net.load_for_testing(project_dir=c)
        net.eval()
        d = per_image(net, x, y, a, args.bs)
        name = os.path.relpath(os.path.abspath(c), ROOT)
        for truth in ("ce", "kl"):
            true_inf = d[f"{truth}_inf"] >= d[f"{truth}_2"]
            for rdef in ("clean", "randpt"):
                rho = d[f"rho_{rdef}"]
                rows.append({"ckpt": name, "rho": rdef, "truth": truth, "n": len(rho),
                             "n_l2_worst": int((~true_inf).sum()),
                             "frac_below_thr": round((rho < thr).float().mean().item(), 4),
                             "rho_med": round(rho.median().item(), 2),
                             "auc": round(auc(rho, true_inf), 4),
                             "time_s": round(time.time() - t0, 1)})
                print(rows[-1], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        f.write(f"# src/analyse_rho_trades.py, validation images 0-{args.n - 1}, {args.steps}-step attacks, "
                f"threshold eps2/epsinf = {thr:.2f}; n_l2_worst = positives of the AUC\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("écrit :", args.out)


if __name__ == "__main__":
    main()
