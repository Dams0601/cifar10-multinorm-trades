"""Analyse après coup du critère de norme duale sur les checkpoints d'un run (H1, H3).

Pour chaque checkpoint runs/<name>/epochs/epXX/ et chaque image de validation :
    ρ = ‖g‖₁ / ‖g‖₂   (g = gradient de la perte, pris en un point aléatoire de la boîte L∞, comme dans dual_choice)
    prédiction : L∞ si ρ > ε₂/ε∞, sinon L2
    vérité     : la norme où PGD-K fait le plus monter la perte (CE∞ ≥ CE₂), comme dans criterion_agreement
Mesures par epoch :
    - quantiles de ρ, par rapport au seuil              → H3 (ρ évolue-t-il avec l'entraînement ?)
    - agree, à comparer à agree_majority                → H1 (le critère fait-il mieux que « toujours la norme majoritaire » ?)
    - auc : P(ρ_i > ρ_j) pour i « vrai L∞ », j « vrai L2 » → ρ contient-il l'information, même si le seuil est mal placé ?
Rayons : ceux de l'ENTRAÎNEMENT par défaut (8/255 et 0,5), donc le même seuil que le mode dual (≈ 15,94).
Modèle en mode eval (BatchNorm figé), alors qu'en entraînement dual calcule ρ en mode train.

    python src/analyse_rho.py --run-dir runs/relu_k5 --n 5000 --device cuda
Sorties dans <run-dir> : rho_<split>.csv (une ligne par checkpoint) et rho_<split>.pt (valeurs par image, pour les figures).
"""
import argparse
import csv
import glob
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from attacks import pgd  # noqa: E402
from data import first_n, get_loaders  # noqa: E402
from model import Net  # noqa: E402
from multinorm import dual_choice  # noqa: E402


def per_image(net, x, y, eps_inf, eps_2, steps=10, bs=250):
    """ρ, CE propre, CE après PGD-K L∞ et L2, et bonne classification sous chaque attaque, image par image."""
    out = {k: [] for k in ["rho", "ce_clean", "ce_inf", "ce_2", "ok_clean", "ok_inf", "ok_2"]}
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        _, rho = dual_choice(net, xb, yb, eps_inf, eps_2)
        xi = pgd(net, xb, yb, eps_inf, 2.5 * eps_inf / steps, steps, norm="linf")
        x2 = pgd(net, xb, yb, eps_2, 2.5 * eps_2 / steps, steps, norm="l2")
        with torch.no_grad():
            for key, xa in [("clean", xb), ("inf", xi), ("2", x2)]:
                logp = net(xa).float()
                out["ce_" + key].append(F.cross_entropy(logp, yb, reduction="none"))
                out["ok_" + key].append(logp.argmax(1) == yb)
        out["rho"].append(rho.detach())
    return {k: torch.cat(v).cpu() for k, v in out.items()}


def auc(score, positive):
    """Aire sous la courbe ROC (Mann-Whitney) : P(score d'un positif > score d'un négatif). nan si une classe est vide."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = torch.empty(len(score))
    ranks[score.argsort()] = torch.arange(1, len(score) + 1, dtype=torch.float)
    return ((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def summarize(d, thr):
    rho = d["rho"]
    pred_inf = rho > thr
    true_inf = d["ce_inf"] >= d["ce_2"]
    f_true = true_inf.float().mean().item()
    return {
        "clean": d["ok_clean"].float().mean().item(),
        "acc_linf_pgd": d["ok_inf"].float().mean().item(),
        "acc_l2_pgd": d["ok_2"].float().mean().item(),
        "acc_both_pgd": (d["ok_inf"] & d["ok_2"]).float().mean().item(),
        "threshold": thr,
        "rho_q10": rho.quantile(0.1).item(), "rho_med": rho.median().item(), "rho_q90": rho.quantile(0.9).item(),
        "frac_rho_below_thr": (~pred_inf).float().mean().item(),
        "frac_inf_pred": pred_inf.float().mean().item(),
        "frac_inf_true": f_true,
        "agree": (pred_inf == true_inf).float().mean().item(),
        "agree_majority": max(f_true, 1 - f_true),
        "auc": auc(rho, true_inf),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True, help="ex. runs/relu_k5 (lit epochs/ep*/, sinon best/)")
    p.add_argument("--split", default="val", choices=["val"], help="jamais le test pour l'analyse")
    p.add_argument("--only", nargs="*", default=None, help="sous-ensemble de checkpoints, ex. --only ep01 ep08 ep15")
    p.add_argument("--n", type=int, default=1000, help="images de validation (5000 max)")
    p.add_argument("--eps", type=float, default=8 / 255, help="ε∞ (entraînement par défaut)")
    p.add_argument("--eps-l2", type=float, default=0.5, help="ε₂")
    p.add_argument("--steps", type=int, default=10, help="pas de PGD pour la « vraie » pire norme")
    p.add_argument("--bs", type=int, default=250)
    p.add_argument("--seed", type=int, default=0, help="même seed pour chaque checkpoint → mêmes tirages aléatoires")
    p.add_argument("--data-dir", default=os.environ.get("DATALAB_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = p.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    ckpts = sorted(glob.glob(os.path.join(a.run_dir, "epochs", "ep*"))) or [os.path.join(a.run_dir, "best")]
    if a.only:
        ckpts = [c for c in ckpts if os.path.basename(c) in a.only]
        assert ckpts, f"aucun checkpoint parmi {a.only}"
    _, val_loader, _ = get_loaders(a.data_dir, num_workers=0)
    x, y = first_n(val_loader, a.n, dev)
    thr = a.eps_l2 / a.eps

    csv_path = os.path.join(a.run_dir, f"rho_{a.split}.csv")
    raw, header = {}, None
    for c in ckpts:
        name = os.path.basename(c)
        t0 = time.time()
        torch.manual_seed(a.seed)
        net = Net().to(dev)
        net.load_for_testing(project_dir=c)              # même séquence que le correcteur
        d = per_image(net, x, y, a.eps, a.eps_l2, a.steps, a.bs)
        row = {"ckpt": name, **{k: round(v, 4) for k, v in summarize(d, thr).items()},
               "time_s": round(time.time() - t0, 1)}
        raw[name] = d
        with open(csv_path, "a" if header else "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if header is None:
                w.writeheader()
                header = list(row)
            w.writerow(row)
        print(row, flush=True)
    torch.save({"args": vars(a), "y": y.cpu(), "per_ckpt": raw}, os.path.join(a.run_dir, f"rho_{a.split}.pt"))
    print(f"écrit : {csv_path} et rho_{a.split}.pt")


if __name__ == "__main__":
    main()
