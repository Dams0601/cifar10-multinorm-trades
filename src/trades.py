"""TRADES (Zhang et al., ICML 2019) et ses extensions aux deux normes du score (L∞ 8/255 et L2 0,5).

    L(x, y) = CE(f(x), y) + β · KL( f(x) ‖ f(x') )        x' = argmax_{‖δ‖≤ε} KL( f(x) ‖ f(x + δ) )

Attaque interne : PGD sur la KL, départ x + 0,001·N(0, I) (en δ = 0, la KL et son gradient sont nuls),
modèle en mode EVAL pendant l'attaque, comme dans le code original (les statistiques de BatchNorm
sont figées : la norme peut donc être choisie image par image dans une seule attaque, voir kl_attack).

Variantes (--variant), à β total égal par image :
    linf    : TRADES classique, x' dans la boule L∞                                       1 attaque
    l2      : TRADES, x' dans la boule L2                                                  1 attaque
    both    : A. CE + β∞ KL(x'∞) + β₂ KL(x'₂), β∞ = β₂ = β/2 par défaut (toutes les images) 2 attaques
    max     : B. les deux attaques, on garde par image celle de plus grande KL             2 attaques
    rho_thr : C. L2 si ρ < ε₂/ε∞ (≈ 15,94), sinon L∞                                       1 attaque + ρ
    rho     : D. L2 pour les p % d'images du batch de ρ le plus BAS, L∞ pour les autres    1 attaque + ρ
    rand    : contrôle de D : L2 pour p % d'images tirées au hasard (même nombre exact)    1 attaque
    rand_batch : comme E-AT / SAT : TOUT le batch en L2 avec probabilité p, sinon en L∞      1 attaque
En espérance sur le tirage, rand(p) et rand_batch(p) optimisent CE + β[(1−p) KL∞ + p KL₂], c'est-à-dire both
avec les poids ((1−p)β, pβ) : rand 50 % a l'objectif moyen de both (β/2 chacun). Seule la variance du tirage diffère
(both : aucune ; rand : par image ; rand_batch : par batch, la plus forte).
ρ = ‖g‖₁/‖g‖₂ avec g = ∇ₓ CE(f(x), y) sur l'image PROPRE (mode eval) ; le gradient de la KL est nul en x.
--l2-box b (train.py) : l'attaque L2 interne est en plus restreinte à ‖δ‖∞ ≤ b (étape 9 : test du mécanisme à
l'entraînement ; avec b = 8/255, les exemples L2 restent dans la boule L∞ où linf s'entraîne déjà).
"""
import torch
import torch.nn.functional as F

from attacks import _l2_normalize, _project_l2

VARIANTS = ["linf", "l2", "both", "max", "rho_thr", "rho", "rand", "rand_batch"]


def kl_per_image(logp_adv, p_nat):
    """KL(p_nat ‖ p_adv) image par image, en float32."""
    return F.kl_div(logp_adv.float(), p_nat.float(), reduction="none").sum(1)


def kl_attack(net, x, p_nat, a, l2, amp_scale=1.0):
    """PGD qui MAXIMISE KL(p_nat ‖ f(x')) dans B(x, ε) ∩ [0, 1]^d. p_nat est fixé (sans gradient).

    l2 : True ou False pour tout le batch, ou un masque booléen par image (True = boule L2 de rayon a.eps_l2,
    False = boule L∞ de rayon a.eps). Le pas et la projection sont choisis image par image, en UNE SEULE attaque
    sur le batch entier. Découper le batch en deux sous-batchs attaqués l'un après l'autre donne le même calcul
    image par image (le modèle est en mode eval), mais coûte presque deux attaques sur GPU (runs du 19-20/11 :
    25 à 27 s par epoch pour rho/rand contre 17 pour linf). Les deux mises à jour candidates ne sont que des
    opérations élément par élément, négligeables devant les passes avant/arrière."""
    x = x.detach()
    l2 = torch.as_tensor(l2, device=x.device).expand(len(x)).view(-1, 1, 1, 1)
    delta = (x + 0.001 * torch.randn_like(x)).clamp(0, 1) - x
    for _ in range(a.steps):
        delta.requires_grad_(True)
        loss = kl_per_image(F.log_softmax(net.logits(x + delta).float(), dim=1), p_nat).sum() * amp_scale
        g, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            d_inf = (delta + a.alpha * g.sign()).clamp(-a.eps, a.eps)
            d_l2 = _project_l2(delta + a.alpha_l2 * _l2_normalize(g), a.eps_l2)
            if getattr(a, "l2_box", 0):                          # boule L2 ∩ boîte ‖δ‖∞ ≤ l2_box (test du mécanisme)
                d_l2 = d_l2.clamp(-a.l2_box, a.l2_box)           # couper ne fait que réduire ‖δ‖₂ : reste dans la boule
            delta = torch.where(l2, d_l2, d_inf)
            delta = (x + delta).clamp(0, 1) - x
    return (x + delta).detach()


def clean_rho(net, x, y, amp_scale=1.0):
    """ρ = ‖g‖₁/‖g‖₂, g = gradient de la CE sur l'image propre (une passe avant/arrière en plus)."""
    xg = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(net.logits(xg).float(), y, reduction="sum") * amp_scale
    g, = torch.autograd.grad(loss, xg)
    g = g.float().flatten(1)
    return g.abs().sum(1) / g.norm(dim=1).clamp_min(1e-12)


def l2_mask(net, x, y, a, amp_scale):
    """True = cette image est attaquée en L2. Renvoie (masque, ρ ou None)."""
    n = len(y)
    k = round(a.p * n)
    if a.variant == "rand":
        m = torch.zeros(n, dtype=torch.bool, device=x.device)
        m[torch.randperm(n, device=x.device)[:k]] = True
        return m, None
    if a.variant == "rand_batch":                                # une seule norme pour tout le batch
        return torch.full((n,), bool(torch.rand(()) < a.p), dtype=torch.bool, device=x.device), None
    rho = clean_rho(net, x, y, amp_scale)
    if a.variant == "rho_thr":
        return rho < a.eps_l2 / a.eps, rho
    m = torch.zeros(n, dtype=torch.bool, device=x.device)
    m[rho.argsort()[:k]] = True                                  # les k ρ les plus bas
    return m, rho


def trades_adv(net, x, y, a, amp_scale=1.0):
    """Maximisation intérieure (modèle en mode eval). Renvoie (liste de x', info)."""
    was_training = net.training
    net.eval()
    with torch.no_grad():
        p_nat = F.softmax(net.logits(x).float(), dim=1)

    def attack(l2):
        return kl_attack(net, x, p_nat, a, l2, amp_scale)

    info = {}
    if a.variant in ("linf", "l2"):
        xs = [attack(a.variant == "l2")]
        info["frac_l2"] = float(a.variant == "l2")
    elif a.variant in ("both", "max"):
        xi, x2 = attack(False), attack(True)
        if a.variant == "both":
            xs = [xi, x2]
            info["frac_l2"] = 0.5
        else:
            with torch.no_grad():
                ki = kl_per_image(F.log_softmax(net.logits(xi).float(), 1), p_nat)
                k2 = kl_per_image(F.log_softmax(net.logits(x2).float(), 1), p_nat)
            m = k2 > ki
            xs = [torch.where(m.view(-1, 1, 1, 1), x2, xi)]
            info["frac_l2"] = m.float().mean().item()
    else:                                                        # rho_thr, rho, rand, rand_batch
        m, rho = l2_mask(net, x, y, a, amp_scale)
        xs = [attack(m)]                                         # une seule attaque, norme choisie par image
        info["frac_l2"] = m.float().mean().item()
        if rho is not None:
            info["rho_med"] = rho.median().item()
    net.train(was_training)
    return xs, info


def kl_weights(a):
    """Poids des termes KL : both → [β∞, β₂] (β/2 chacun par défaut : même poids total β par image) ; sinon [β]."""
    if a.variant == "both":
        return [a.beta / 2 if a.beta_inf is None else a.beta_inf, a.beta / 2 if a.beta_l2 is None else a.beta_l2]
    return [a.beta]


def trades_loss(net, x, y, xs, weights):
    """CE(f(x), y) + Σ_j w_j · KL(f(x) ‖ f(x'_j)), en mode train.
    Comme dans TRADES, le gradient passe aussi par f(x) dans la KL. Renvoie (perte, logits propres, KL moyenne)."""
    logits_nat = net.logits(x)
    p_nat = F.softmax(logits_nat.float(), dim=1)
    kls = [kl_per_image(F.log_softmax(net.logits(xa).float(), 1), p_nat).mean() for xa in xs]
    loss = F.cross_entropy(logits_nat.float(), y) + sum(w * k for w, k in zip(weights, kls))
    return loss, logits_nat, sum(k.item() for k in kls) / len(kls)
