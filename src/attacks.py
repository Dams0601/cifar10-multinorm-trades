"""Attaques en boîte blanche (le gradient du modèle est connu) pour l'entraînement et les contrôles rapides.

Toutes les attaques prennent x dans [0, 1] et renvoient x_adv dans S(x) = B_p(x, ε) ∩ [0, 1]^d :
le budget ε est respecté ET l'image reste valide. `model` renvoie des logits ou des log-probabilités
(l'entropie croisée est la même, car log_softmax(log_softmax(z)) = log_softmax(z)).
Le mode du modèle (train / eval) est laissé à l'appelant.
"""
import torch
import torch.nn.functional as F


def _l2_normalize(g):
    """g / ‖g‖₂, image par image (le clamp évite une division par 0 si le gradient est nul)."""
    return g / g.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)


def _project_l2(delta, eps):
    """Projection sur la boule L2 de rayon ε : on ne réduit que les δ trop longs."""
    n = delta.flatten(1).norm(dim=1).clamp_min(1e-12)
    return delta * torch.clamp(eps / n, max=1.0).view(-1, 1, 1, 1)


def pgd(model, x, y, eps, alpha, steps, norm="linf", random_start=True, target=None, amp_scale=1.0):
    """PGD (Madry et al. 2018) : `steps` pas de montée de gradient sur la perte, de taille alpha,
    chacun suivi d'une projection sur B_p(x, ε) puis sur [0, 1].
      norm="linf" : pas = alpha · signe(g)    (direction de plus forte pente pour ‖·‖∞)
      norm="l2"   : pas = alpha · g / ‖g‖₂    (direction de plus forte pente pour ‖·‖₂)
    target=None : non ciblé, on MAXIMISE la perte de la vraie classe y.
    target donné : ciblé, on MINIMISE la perte de la classe visée.
    amp_scale : multiplie la perte pour éviter que le gradient s'annule en fp16 (sans effet sur la direction)."""
    x = x.detach()
    if not random_start:
        delta = torch.zeros_like(x)
    elif norm == "linf":
        delta = torch.empty_like(x).uniform_(-eps, eps)              # uniforme dans le cube
    else:                                                             # uniforme dans la boule L2
        r = torch.rand(x.size(0), 1, 1, 1, device=x.device) ** (1.0 / x[0].numel())
        delta = _l2_normalize(torch.randn_like(x)) * eps * r
    delta = (x + delta).clamp(0, 1) - x
    sign, label = (1.0, y) if target is None else (-1.0, target)
    for _ in range(steps):
        delta.requires_grad_(True)
        # reduction="sum" : le gradient de chaque image ne dépend pas de la taille du batch
        loss = F.cross_entropy(model(x + delta).float(), label, reduction="sum") * amp_scale
        g, = torch.autograd.grad(loss, delta)                       # gradient par rapport à l'ENTRÉE seulement
        with torch.no_grad():
            if norm == "linf":
                delta = (delta + sign * alpha * g.sign()).clamp(-eps, eps)
            else:
                delta = _project_l2(delta + sign * alpha * _l2_normalize(g), eps)
            delta = (x + delta).clamp(0, 1) - x                       # l'image reste dans [0, 1]
    return (x + delta).detach()


def fgsm(model, x, y, eps):
    """FGSM (Goodfellow et al. 2015) : un seul pas de taille ε dans la direction signe(g), depuis x.
    C'est exactement PGD L∞ avec 1 pas, alpha = ε et sans départ aléatoire."""
    return pgd(model, x, y, eps, alpha=eps, steps=1, norm="linf", random_start=False)


def check_constraints(x, x_adv, eps, norm, tol=1e-5):
    """Sanity check du sujet : budget ‖x_adv − x‖_p ≤ ε et pixels dans [0, 1]."""
    d = (x_adv - x).flatten(1)
    n = d.abs().max(dim=1).values if norm == "linf" else d.norm(dim=1)
    return {"max_norm": float(n.max()), "budget_ok": bool((n <= eps + tol).all()),
            "range_ok": bool(x_adv.min() >= -tol and x_adv.max() <= 1 + tol)}
