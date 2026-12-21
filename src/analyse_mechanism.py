"""Pourquoi quelques exemples L2 suffisent-ils ? Test de l'explication « perturbations concentrées » (relecture du rapport).

Hypothèse du rapport : la boule L2 de rayon 0,5 permet de bouger un pixel de 0,5, bien au-delà de ε∞ = 8/255 ; un
entraînement L∞ ne voit jamais ces perturbations concentrées, et une petite part d'exemples L2 suffit à les couvrir.
Évaluation seulement, sur la validation B (images 1 000 à 4 999, jamais le test), pour chaque seed, sur TRADES-linf et
TRADES-rand 25 % (β = 9, 60 epochs, best/) :

  1. APGD-CE L2 (ε = 0,5, 100 it., comme la plateforme) sur les deux modèles, en gardant δ = x_adv − x.
     Parmi les images bien classées par les deux modèles, on compare les perturbations trouvées sur linf :
       groupe « réparé » : trompé en L2 sur linf, plus sur rand 25 % ;
       groupe « reste »  : trompé en L2 sur les deux modèles.
     Statistiques de δ (linf) : ‖δ‖∞, part avec ‖δ‖∞ > 8/255, concentration ‖δ‖₁/‖δ‖₂ (petite = concentrée, ≤ √d ≈ 55,4),
     et AUC = P(‖δ‖∞ d'une image « réparée » > ‖δ‖∞ d'une image « reste ») (0,5 = aucune différence).
  2. Test direct : PGD-50 L2 (ε = 0,5) avec et sans contrainte supplémentaire ‖δ‖∞ ≤ 8/255 (perturbations étalées).
     Si le gain L2 de rand 25 % vient des perturbations concentrées, il doit fondre sous la contrainte.
     --boxes 8 16 32 64 : plusieurs plafonds (en /255) → relation dose-réponse (relecture du 27/11, point P3). Le plafond
     affaiblit aussi l'attaque dans son ensemble : la courbe est compatible avec l'explication, elle ne l'isole pas.
     (Projection alternée : boule L2 puis boîte ; couper à la boîte ne fait que réduire ‖δ‖₂, donc δ reste admissible.)

    python src/analyse_mechanism.py --seeds 0 1 2 --device cuda --out results/mechanism.csv
    python src/analyse_mechanism.py --seeds 0 1 2 --device cuda --boxes 8 16 32 64 --out results/mechanism_boxes.csv
"""
import argparse
import csv
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from analyse_rho import auc  # noqa: E402
from attacks import _l2_normalize, _project_l2  # noqa: E402
from data import first_n, get_loaders  # noqa: E402
from evaluate import apgd_ce  # noqa: E402
from model import Net  # noqa: E402


def load(d, dev):
    net = Net().to(dev)
    net.load_for_testing(project_dir=d)
    return net.eval()


@torch.no_grad()
def predict(net, x, bs=500):
    return torch.cat([net(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def pgd_l2(net, x, y, eps2, box=None, steps=50, bs=250):
    """PGD-`steps` L2 (pas 2,5·ε/steps, départ en 0), éventuellement restreint à ‖δ‖∞ ≤ box."""
    out = []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        delta = torch.zeros_like(xb)
        for _ in range(steps):
            delta.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(net(xb + delta).float(), yb, reduction="sum"), delta)
            with torch.no_grad():
                delta = _project_l2(delta + 2.5 * eps2 / steps * _l2_normalize(g), eps2)
                if box is not None:
                    delta = delta.clamp(-box, box)
                delta = (xb + delta).clamp(0, 1) - xb
        out.append((xb + delta).detach())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--linf", default="runs/trades_b9_s{s}/best")
    p.add_argument("--rand", default="runs/trades_b9_rand25_s{s}/best")
    p.add_argument("--offset", type=int, default=1000)
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--eps-l2", type=float, default=0.5)
    p.add_argument("--boxes", nargs="+", type=float, default=[8.0],
                   help="plafonds ‖δ‖∞ de PGD-50 L2, en /255 ; le premier sert aussi aux statistiques de δ")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "mechanism.csv"))
    p.add_argument("--data-dir", default=os.environ.get("DATALAB_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = p.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    _, val_loader, _ = get_loaders(a.data_dir, num_workers=0)
    x, y = first_n(val_loader, a.offset + a.n, dev)
    x, y = x[a.offset:], y[a.offset:]
    d = x[0].numel()
    a.box = a.boxes[0] / 255
    caps = [("pgd50_l2", None)] + [(("pgd50_l2_box" if b == 8 else f"pgd50_l2_box{b:g}"), b / 255) for b in a.boxes]

    rows = []
    for s in a.seeds:
        t0 = time.time()
        nets = {"linf": load(os.path.join(ROOT, a.linf.format(s=s)), dev),
                "rand25": load(os.path.join(ROOT, a.rand.format(s=s)), dev)}
        ok = {k: predict(n, x) == y for k, n in nets.items()}
        adv = {k: apgd_ce(n, x, y, "L2", a.eps_l2, seed=0) for k, n in nets.items()}
        fooled = {k: predict(nets[k], adv[k]) != y for k in nets}
        both_ok = ok["linf"] & ok["rand25"]
        delta = (adv["linf"] - x).flatten(1)
        l2n = delta.norm(dim=1)
        assert (l2n <= a.eps_l2 + 1e-4).all(), "budget L2 dépassé"
        linf = delta.abs().amax(1).cpu()
        conc = (delta.abs().sum(1) / l2n.clamp_min(1e-12)).cpu()
        fixed = (both_ok & fooled["linf"] & ~fooled["rand25"]).cpu()
        rest = (both_ok & fooled["linf"] & fooled["rand25"]).cpu()
        for name, m in [("repaired", fixed), ("rest", rest)]:
            rows.append({"seed": s, "kind": "delta_linf_model", "item": name, "n": int(m.sum()),
                         "linf_median": round(linf[m].median().item(), 4) if m.any() else "",
                         "frac_linf_gt_box": round((linf[m] > a.box).float().mean().item(), 4) if m.any() else "",
                         "conc_median": round(conc[m].median().item(), 2) if m.any() else "", "value": ""})
        sel = fixed | rest
        rows.append({"seed": s, "kind": "auc_repaired_vs_rest", "item": "linf_norm", "n": int(sel.sum()),
                     "value": round(auc(linf[sel], fixed[sel]), 4)})
        rows.append({"seed": s, "kind": "auc_repaired_vs_rest", "item": "concentration(low=repaired)", "n": int(sel.sum()),
                     "value": round(auc(-conc[sel], fixed[sel]), 4)})
        for k, net in nets.items():
            rows.append({"seed": s, "kind": "acc", "item": f"{k}_apgd_l2", "n": len(y),
                         "value": round(100 * (~fooled[k]).float().mean().item(), 2)})
            for att, box in caps:
                xa = pgd_l2(net, x, y, a.eps_l2, box)
                dd = (xa - x).flatten(1)
                assert (dd.norm(dim=1) <= a.eps_l2 + 1e-4).all() and (box is None or (dd.abs() <= box + 1e-6).all())
                rows.append({"seed": s, "kind": "acc", "item": f"{k}_{att}", "n": len(y),
                             "value": round(100 * (predict(net, xa) == y).float().mean().item(), 2)})
        for r in rows:
            if r["seed"] == s:
                print({k: v for k, v in r.items() if v != ""}, flush=True)
        print(f"seed {s} : {time.time() - t0:.0f} s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fields = ["seed", "kind", "item", "n", "value", "linf_median", "frac_linf_gt_box", "conc_median"]
    with open(a.out, "w", newline="") as f:
        f.write(f"# src/analyse_mechanism.py, validation B (images {a.offset}-{a.offset + a.n - 1}), eps2 = {a.eps_l2}, "
                f"boxes = {a.boxes}/255 (pgd50_l2_box = 8/255), d = {d}; acc in %, delta stats on the linf model's "
                f"APGD-L2 perturbations (box {a.boxes[0]:g}/255); concentration = ||delta||_1/||delta||_2\n")
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("écrit :", a.out)


if __name__ == "__main__":
    main()
