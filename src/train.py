"""Entraînement d'un PreActResNet-18 sur CIFAR-10 : standard, ou adversarial (PGD-AT, Madry et al. 2018).

    min_θ  E_(x,y) [ max_{‖δ‖ ≤ ε} L(f_θ(x + δ), y) ]
    - maximisation intérieure (approchée) : PGD à K pas sur chaque batch (K = 1 : FGSM-RS, Wong et al. 2020) ;
    - minimisation extérieure : un pas de SGD sur la perte des images adverses.

Variante TRADES (Zhang et al. 2019) : CE(f(x), y) + β · KL(f(x) ‖ f(x')), voir trades.py (--variant, --beta, --p).

Baseline (avec un checkpoint par epoch, pour analyser ρ après coup) :
    python src/train.py --name relu_k5 --norm linf --steps 5 --epochs 15 --save-every 1
TRADES-ρ(p), 60 epochs piecewise :
    python src/train.py --name trades_rho25 --method trades --variant rho --p 0.25 --beta 6 --epochs 60 --schedule piecewise --lr-max 0.1
Smoke test CPU :
    python src/train.py --name smoke --width 16 --max-batches 20 --epochs 1 --val-n 200 --device cpu

Sorties dans runs/<name>/ : config.json, log.csv (une ligne par epoch), best/, last/ et, avec --save-every,
epochs/epXX/ (chacun contient models/default_model.pth, comme un project_dir). best = meilleur score
PGD-10 sur la VALIDATION ; le test n'est jamais utilisé ici.
"""
import argparse
import copy
import csv
import json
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
from trades import VARIANTS, kl_weights, trades_adv, trades_loss  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="nom du run (dossier runs/<name>)")
    p.add_argument("--width", type=int, default=64, help="largeur du PreActResNet-18 (64 = standard)")
    p.add_argument("--method", default="pgd", choices=["standard", "pgd", "trades"], help="standard = sans attaque")
    p.add_argument("--norm", default="linf", choices=["linf", "l2"], help="norme de l'attaque PGD-AT")
    p.add_argument("--variant", default="linf", choices=VARIANTS, help="TRADES : norme(s) de l'attaque (voir trades.py)")
    p.add_argument("--beta", type=float, default=6.0, help="TRADES : poids du terme KL (frontière)")
    p.add_argument("--beta-inf", type=float, default=None, help="TRADES both : poids de KL∞ (défaut β/2)")
    p.add_argument("--beta-l2", type=float, default=None, help="TRADES both : poids de KL₂ (défaut β/2)")
    p.add_argument("--p", type=float, default=0.25, help="TRADES rho/rand : proportion d'images attaquées en L2")
    p.add_argument("--eps", type=float, default=8 / 255, help="rayon L∞ d'entraînement")
    p.add_argument("--eps-l2", type=float, default=0.5, help="rayon L2 d'entraînement")
    p.add_argument("--l2-box", type=float, default=0.0,
                   help="TRADES : plafond ‖δ‖∞ de l'attaque L2 interne, en /255 (0 = aucun ; 8 = boule L∞ d'entraînement)")
    p.add_argument("--steps", type=int, default=5, help="K pas de PGD à l'entraînement (1 = FGSM-RS)")
    p.add_argument("--alpha", type=float, default=None, help="pas L∞ ; défaut : 1,25 ε si K = 1, sinon 2,5 ε / K")
    p.add_argument("--alpha-l2", type=float, default=None, help="pas L2 ; même règle avec ε₂")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr-max", type=float, default=0.2)
    p.add_argument("--schedule", default="cyclic", choices=["cyclic", "piecewise"])
    p.add_argument("--wd", type=float, default=5e-4, help="weight decay")
    p.add_argument("--ema", type=float, default=0.0, help="moyenne mobile des poids (0 = désactivée, ex. 0.999)")
    p.add_argument("--seed", type=int, default=0, help="seed d'entraînement (le split train/val, lui, est fixe)")
    p.add_argument("--val-n", type=int, default=1000, help="images de validation pour le contrôle de chaque epoch")
    p.add_argument("--data", default=os.environ.get("DATALAB_DATA", os.path.join(ROOT, "data")))
    p.add_argument("--out", default=os.path.join(ROOT, "runs"))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--workers", type=int, default=2, help="processus de chargement (0 en cas de souci sous Windows)")
    p.add_argument("--max-batches", type=int, default=0, help="debug : arrête chaque epoch après N batchs")
    p.add_argument("--save-every", type=int, default=0,
                   help="garde aussi les poids toutes les N epochs dans epochs/epXX/ (0 = non ; ~45 Mo chacun)")
    return p.parse_args()


def lr_at(t, args): # Optimiser la convergence de l'entraînement en ajustant le taux d'apprentissage à différents moments du processus.
    """Taux d'apprentissage à la fraction t ∈ [0, 1] de l'entraînement.
    cyclic : montée linéaire jusqu'à 40 %, puis descente jusqu'à 0 (Wong et al. 2020)."""
    if args.schedule == "cyclic":
        return args.lr_max * (t / 0.4 if t < 0.4 else max(0.0, (1 - t) / 0.6))
    return args.lr_max * (1.0 if t < 0.5 else 0.1 if t < 0.75 else 0.01)


def make_scaler(enabled):
    """GradScaler compatible avec torch 2.0 (Juliet) et torch ≥ 2.3 (RTX 5060, Colab)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def ema_update(ema, net, decay):
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for be, b in zip(ema.buffers(), net.buffers()):
        be.copy_(b)


def attack(net, x, y, args, amp_scale):
    """Maximisation intérieure. Renvoie une LISTE de batchs sur lesquels on entraîne
    (un seul ici ; les modes multi-normes de multinorm.py pourront en renvoyer plusieurs)."""
    if args.method == "standard":
        return [x]
    eps, alpha = (args.eps, args.alpha) if args.norm == "linf" else (args.eps_l2, args.alpha_l2)
    return [pgd(net, x, y, eps, alpha, args.steps, norm=args.norm, amp_scale=amp_scale)]


def trades_step(net, x, y, args, weights, dev, amp_dtype, use_amp, amp_scale):
    """Perte TRADES d'un batch : attaque (mode eval, TRADES original) puis perte (mode train).
    Attaque et perte sont dans DEUX blocs autocast distincts. autocast garde en cache, jusqu'à la sortie du
    bloc, la copie bf16 de chaque poids faite au premier forward. trades_adv commence par un forward sous
    torch.no_grad() : la copie mise en cache n'a pas de lien vers les poids. Dans un bloc unique, la perte
    ne propageait donc AUCUN gradient vers les conv et la couche linéaire ; seuls les paramètres de
    BatchNorm, gardés en float32, apprenaient (bug des runs TRADES du 19/11, voir tests/test_trades_amp.py).
    Renvoie (perte, logits propres, KL moyenne, info)."""
    with torch.autocast(dev, dtype=amp_dtype, enabled=use_amp):
        xs, info = trades_adv(net, x, y, args, amp_scale)
    with torch.autocast(dev, dtype=amp_dtype, enabled=use_amp):
        loss, out_clean, kl = trades_loss(net, x, y, xs, weights)
    return loss, out_clean, kl, info


def robust_acc(net, x, y, eps, norm, steps=10, bs=250):
    """Précision sous PGD-10 (contrôle rapide par epoch ; l'évaluation finale utilise APGD-CE)."""
    ok = 0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        xa = pgd(net, xb, yb, eps, 2.5 * eps / steps, steps, norm=norm)
        with torch.no_grad():
            ok += (net(xa).argmax(1) == yb).sum().item()
    return ok / len(x)


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()                       # sinon les temps GPU mesurés sont faux


def main():
    args = parse()
    torch.manual_seed(args.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    k = args.steps
    if args.alpha is None:
        args.alpha = 1.25 * args.eps if k == 1 else 2.5 * args.eps / k
    args.l2_box = args.l2_box / 255                                # option donnée en /255, utilisée en pixels
    if args.alpha_l2 is None:
        args.alpha_l2 = 1.25 * args.eps_l2 if k == 1 else 2.5 * args.eps_l2 / k
    run_dir = os.path.join(args.out, args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "device_used": dev, "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}, f, indent=1)

    # Précision mixte (GPU seulement) : bf16 si la carte le permet, sinon fp16 avec mise à l'échelle.
    use_amp = dev == "cuda"
    fp16 = use_amp and not torch.cuda.is_bf16_supported()
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    scaler = make_scaler(fp16)
    amp_scale = 512.0 if fp16 else 1.0
    if use_amp:
        torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_loaders(args.data, args.bs, num_workers=args.workers)
    xv, yv = first_n(val_loader, args.val_n, dev)
    net = Net(width=args.width).to(dev)
    ema = copy.deepcopy(net) if args.ema > 0 else None
    opt = torch.optim.SGD(net.parameters(), lr=args.lr_max, momentum=0.9, weight_decay=args.wd, nesterov=True)

    n_batches = min(args.max_batches or len(train_loader), len(train_loader))
    total, it, best = args.epochs * n_batches, 0, -1.0
    fields = ["epoch", "lr", "time_s", "eval_s", "train_loss", "train_acc",
              "val_clean", "val_linf_pgd10", "val_l2_pgd10", "score", "frac_l2", "kl_adv", "rho_med"]
    weights = kl_weights(args) if args.method == "trades" else None
    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    for ep in range(1, args.epochs + 1):
        # ---- entraînement : time_s ne mesure QUE cette partie (coût de la méthode) ----
        net.train()
        sync(dev)
        t0 = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        stats = {"frac_l2": [], "kl_adv": [], "rho_med": []}   # moyennes par epoch (TRADES)
        for b, (x, y) in enumerate(train_loader):
            if b >= n_batches:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            lr = lr_at(it / total, args)
            for g in opt.param_groups:
                g["lr"] = lr
            if args.method == "trades":
                loss, out_clean, kl, info = trades_step(net, x, y, args, weights, dev, amp_dtype, use_amp, amp_scale)
                outs = [out_clean]                                      # train_acc sur les images propres
                stats["kl_adv"].append(kl)
                for k in ("frac_l2", "rho_med"):
                    if k in info:
                        stats[k].append(info[k])
            else:
                with torch.autocast(dev, dtype=amp_dtype, enabled=use_amp):
                    xs = attack(net, x, y, args, amp_scale)  # modèle en mode train pendant l'attaque (Wong et al.)
                    outs = [net.logits(xa) for xa in xs]
                    loss = sum(F.cross_entropy(o.float(), y) for o in outs) / len(outs)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema_update(ema, net, args.ema)
            loss_sum += loss.item() * len(y)
            correct += (outs[0].argmax(1) == y).sum().item()
            seen += len(y)
            it += 1
        sync(dev)
        t_train = time.time() - t0

        # ---- contrôle sur la validation : propre, PGD-10 L∞ (0,03), PGD-10 L2 (0,5) ----
        ev = ema if ema is not None else net
        ev.eval()
        t1 = time.time()
        with torch.no_grad():
            clean = (ev(xv).argmax(1) == yv).float().mean().item()
        r_inf = robust_acc(ev, xv, yv, 0.03, "linf")
        r_l2 = robust_acc(ev, xv, yv, 0.5, "l2")
        score = 100 * (r_inf + r_l2)                   # même agrégation que le classement (0–200)
        sync(dev)
        t_eval = time.time() - t1

        row = [ep, round(lr, 5), round(t_train, 1), round(t_eval, 1), round(loss_sum / seen, 4),
               round(correct / seen, 4), round(clean, 4), round(r_inf, 4), round(r_l2, 4), round(score, 2)]
        row += [round(sum(v) / len(v), 4) if v else "" for v in stats.values()]   # vide si sans objet (PGD-AT)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(dict(zip(fields, row)), flush=True)

        extra = {"epoch": ep, "val_score_pgd10": score, "train_args": vars(args)}
        ev.save(os.path.join(run_dir, "last", Net.model_file), extra)
        if args.save_every and ep % args.save_every == 0:   # pour analyser ρ après coup, epoch par epoch
            ev.save(os.path.join(run_dir, "epochs", f"ep{ep:02d}", Net.model_file), extra)
        if score > best:                               # sélection sur la VALIDATION, jamais sur le test
            best = score
            ev.save(os.path.join(run_dir, "best", Net.model_file), extra)
    print(f"fini. meilleur score de validation (PGD-10) = {best:.2f}. checkpoints : {run_dir}/best et /last")


if __name__ == "__main__":
    main()
