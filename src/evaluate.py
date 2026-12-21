"""Évaluation alignée sur le protocole de la plateforme :
précision propre + APGD-CE (composant d'AutoAttack, Croce & Hein 2020), 100 itérations, 1 restart,
L∞ ε = 0,03 et L2 ε = 0,5, pixels dans [0, 1] ; EOT 5 gradients, précision moyennée sur 5 tirages.
Score = précision L∞ + précision L2 (sur 0–200) ; la précision propre est rapportée à part.

    python src/evaluate.py --project-dir .                      # le checkpoint SOUMIS, sur la validation
    python src/evaluate.py --ckpt-dir runs/relu_k5/best         # un checkpoint de run, sur la validation
    python src/evaluate.py --ckpt-dir runs/relu_k5/best --offset 1000 --n 4000   # mesure sur les images NON utilisées pour choisir best/
    python src/evaluate.py --project-dir . --split test --n 10000 --out final.json   # chiffres FINAUX seulement
    python src/evaluate.py --project-dir . --offset 1000 --n 4000 --full-aa --out aa.json   # + AutoAttack complet
    python src/evaluate.py --ckpt-dir runs/X/best --offset 1000 --n 4000 --no-apgd   # contrôles seuls (FGSM, PGD-20, grands ε)

Sanity checks du sujet, écrits dans le JSON :
    - FGSM (un pas, sans départ aléatoire) ≥ PGD-20 ≥ APGD-CE en précision (sinon : bug ou masquage de gradient) ;
    - à ε∞ = 0,3 et à ε₂ = 5, la précision doit tomber vers 0 (sinon : masquage de gradient) ;
    - budget ‖x_adv − x‖ ≤ ε et pixels dans [0, 1].
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from attacks import check_constraints, pgd  # noqa: E402
from data import first_n, get_loaders  # noqa: E402
from model import Net  # noqa: E402

THREATS = [("Linf", 0.03), ("L2", 0.5)]


@torch.no_grad()
def acc_draws(net, x, y, draws=1, bs=500):
    """Précision moyennée sur `draws` passes (moyenne des bonnes réponses, pas un vote majoritaire)."""
    ok = sum((net(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
             for _ in range(draws) for i in range(0, len(x), bs))
    return ok / (draws * len(x))


@torch.no_grad()
def is_stochastic(net, x):
    """Deux passes sur les mêmes images donnent-elles la même sortie ? (tolérance : bruit numérique GPU)"""
    return not torch.allclose(net(x[:64]), net(x[:64]), atol=1e-4)


def apgd_ce(net, x, y, norm, eps, n_iter=100, eot=1, seed=0, bs=250):
    """APGD-CE d'AutoAttack, réglé comme la plateforme. Seules les images bien classées sont attaquées :
    pour les autres, x_adv = x (elles comptent déjà comme des erreurs)."""
    from autoattack import AutoAttack
    adv = AutoAttack(net, norm=norm, eps=eps, version="custom", attacks_to_run=["apgd-ce"],
                     device=x.device, verbose=False, seed=seed)
    adv.apgd.n_iter, adv.apgd.n_restarts, adv.apgd.eot_iter = n_iter, 1, eot   # défaut d'AutoAttack : 5 restarts
    return adv.run_standard_evaluation(x, y, bs=bs)


def autoattack_full(net, x, y, norm, eps, seed=0, bs=500, log_path=None):
    """AutoAttack « standard » complet (Croce & Hein 2020) : APGD-CE, APGD-T, FAB-T et Square, chacun attaquant
    les images qui ont résisté aux précédents. Square n'utilise AUCUN gradient : si la précision ne baisse
    presque pas après APGD-CE, il n'y a pas de masquage de gradient. Le détail par attaque est dans log_path."""
    from autoattack import AutoAttack
    adv = AutoAttack(net, norm=norm, eps=eps, version="standard", device=x.device, verbose=True, seed=seed,
                     log_path=log_path)
    return adv.run_standard_evaluation(x, y, bs=bs)


def pgd_batched(net, x, y, eps, norm, steps=20, bs=250):
    return torch.cat([pgd(net, x[i:i + bs], y[i:i + bs], eps, 2.5 * eps / steps, steps, norm=norm)
                      for i in range(0, len(x), bs)])


def fgsm_batched(net, x, y, eps, norm, bs=250):
    """FGSM (Goodfellow et al. 2015) : un seul pas de taille ε depuis x, sans départ aléatoire ; en L2, pas ε·g/‖g‖₂."""
    return torch.cat([pgd(net, x[i:i + bs], y[i:i + bs], eps, eps, 1, norm=norm, random_start=False)
                      for i in range(0, len(x), bs)])


def evaluate(net, x, y, eot=5, draws=5, n_iter=100, seed=0, eot_auto=True, full_aa=False, aa_log=None, apgd=True):
    net.eval()
    stochastic = is_stochastic(net, x)
    if not stochastic and eot_auto:
        eot, draws = 1, 1        # modèle déterministe : 5 gradients identiques, même attaque, 5 fois moins chère
    res = {"n": len(x), "stochastic": stochastic, "eot": eot, "draws": draws, "clean": acc_draws(net, x, y, draws)}
    for norm, eps in THREATS:
        if apgd:
            t0 = time.time()
            xa = apgd_ce(net, x, y, norm, eps, n_iter=n_iter, eot=eot, seed=seed)
            res[f"apgd_{norm}"] = acc_draws(net, xa, y, draws)
            res[f"time_apgd_{norm}_s"] = round(time.time() - t0, 1)
            res[f"check_{norm}"] = check_constraints(x, xa, eps, norm.lower())
        res[f"pgd20_{norm}"] = acc_draws(net, pgd_batched(net, x, y, eps, norm.lower()), y, draws)
        res[f"fgsm_{norm}"] = acc_draws(net, fgsm_batched(net, x, y, eps, norm.lower()), y, draws)
        res[f"ok_fgsm_ge_pgd20_{norm}"] = res[f"fgsm_{norm}"] >= res[f"pgd20_{norm}"]
        if apgd:
            res[f"ok_pgd20_ge_apgd_{norm}"] = res[f"pgd20_{norm}"] >= res[f"apgd_{norm}"]
    if apgd:
        res["score"] = round(100 * (res["apgd_Linf"] + res["apgd_L2"]), 2)
    for name, eps, norm in (("eps0.3", 0.3, "linf"), ("l2_eps5", 5.0, "l2")):   # clés acc_linf_eps0.3, ok_eps0.3_near_0, …
        xb = pgd_batched(net, x[:200], y[:200], eps, norm, steps=50)
        acc = res["acc_linf_eps0.3" if norm == "linf" else f"acc_{name}"] = acc_draws(net, xb, y[:200], 1)
        res[f"ok_{name}_near_0"] = acc <= 0.05
    if full_aa:
        for norm, eps in THREATS:
            t0 = time.time()
            log = f"{aa_log}_aa_{norm}.log" if aa_log else None
            xa = autoattack_full(net, x, y, norm, eps, seed=seed, log_path=log)
            res[f"aa_{norm}"] = acc_draws(net, xa, y, draws)
            res[f"time_aa_{norm}_s"] = round(time.time() - t0, 1)
            res[f"check_aa_{norm}"] = check_constraints(x, xa, eps, norm.lower())
            res[f"apgd_minus_aa_{norm}"] = round(100 * (res[f"apgd_{norm}"] - res[f"aa_{norm}"]), 2)
        res["score_aa"] = round(100 * (res["aa_Linf"] + res["aa_L2"]), 2)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", default=None, help="évalue <dir>/models/default_model.pth, comme le correcteur")
    p.add_argument("--ckpt-dir", default=None, help="un dossier de checkpoint de run, ex. runs/relu_k5/best")
    p.add_argument("--split", default="val", choices=["val", "test"], help="test = chiffres FINAUX uniquement")
    p.add_argument("--n", type=int, default=1000, help="nombre d'images (val : 5000 max, test : 10000 max)")
    p.add_argument("--offset", type=int, default=0,
                   help="évalue les images [offset, offset+n) ; 1000 = celles qui n'ont PAS servi à choisir best/")
    p.add_argument("--n-iter", type=int, default=100, help="itérations d'APGD (100 = plateforme)")
    p.add_argument("--eot", type=int, default=5)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--no-eot-auto", action="store_true", help="garde EOT = 5 même pour un modèle déterministe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default=os.environ.get("DATALAB_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--full-aa", action="store_true",
                   help="ajoute AutoAttack standard complet (APGD-CE, APGD-T, FAB-T, Square) ; détail dans <out>_aa_*.log")
    p.add_argument("--no-apgd", action="store_true",
                   help="contrôles seuls (propre, FGSM, PGD-20, grands ε), sans APGD : pour des checkpoints déjà évalués")
    p.add_argument("--out", default=None, help="fichier JSON de sortie")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    project_dir = os.path.abspath(a.project_dir or a.ckpt_dir or ROOT)

    net = Net()                                       # exactement la séquence du correcteur
    net.to(dev)
    net.load_for_testing(project_dir=project_dir)

    _, val_loader, test_loader = get_loaders(a.data_dir, num_workers=0)
    x, y = first_n(test_loader if a.split == "test" else val_loader, a.offset + a.n, dev)
    x, y = x[a.offset:], y[a.offset:]
    assert len(y) == a.n, f"seulement {len(y)} images disponibles après l'offset {a.offset}"
    res = {"project_dir": project_dir, "split": a.split, "offset": a.offset, "config": net.config}
    res.update(evaluate(net, x, y, eot=a.eot, draws=a.draws, n_iter=a.n_iter, seed=a.seed,
                        eot_auto=not a.no_eot_auto, full_aa=a.full_aa, apgd=not a.no_apgd,
                        aa_log=a.out[:-5] if a.out and a.out.endswith(".json") else a.out))
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
