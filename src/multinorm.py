"""Multi-norm adversarial training (L∞ + L2), including the DUAL-NORM criterion.

First-order argument: with g = ∇ₓL(x), the best linear gain of the attacker is
    L∞ ball of radius e∞ :  e∞ · ‖g‖₁        (dual norm of ‖·‖∞ is ‖·‖₁)
    L2 ball of radius e₂  :  e₂ · ‖g‖₂        (L2 is self-dual)
⇒ predicted worst norm for example i:  L∞  iff  ‖gᵢ‖₁ / ‖gᵢ‖₂ > e₂ / e∞.
The ratio ρᵢ = ‖gᵢ‖₁/‖gᵢ‖₂ ∈ [1, √d] measures how SPREAD the gradient is (√3072 ≈ 55.4):
spread gradient → move every pixel a little (L∞); concentrated gradient → spend the energy where it matters (L2).

Modes (same K for every PGD call):
    linf / l2 : single-norm PGD-AT                              cost ≈ K
    alt       : one norm per batch, alternating                 cost ≈ K
    rand      : random norm per example (50/50)  ← CONTROL      cost ≈ K
    dual      : norm per example chosen by the criterion        cost ≈ K + 1
    max       : both attacks, keep the worse per example         cost ≈ 2K   (Tramèr & Boneh 2019)
    avg       : both attacks, average the two losses              cost ≈ 2K   (+ 2 forward/backward)
"""
import torch
import torch.nn.functional as F

from attacks import pgd


def input_grad(net, x, y, amp_scale=1.0):
    xg = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(net(xg).float(), y, reduction="sum") * amp_scale
    g, = torch.autograd.grad(loss, xg)                 # gradient w.r.t. the input only (no .grad on weights)
    return g.float()


def density(g):
    g = g.flatten(1)
    return g.abs().sum(1) / g.norm(dim=1).clamp_min(1e-12)


def dual_choice(net, x, y, eps_inf, eps_2, amp_scale=1.0, jitter=True):
    """True = attack this example in L∞. Gradient taken at a random point of the L∞ box
    (as PGD's random start) to avoid the degenerate gradient exactly at x."""
    x0 = (x + torch.empty_like(x).uniform_(-eps_inf, eps_inf)).clamp(0, 1) if jitter else x
    rho = density(input_grad(net, x0, y, amp_scale))
    return rho > (eps_2 / eps_inf), rho


def _split_pgd(net, x, y, is_inf, a, amp_scale):
    xa = x.clone()
    if is_inf.any():
        i = is_inf
        xa[i] = pgd(net, x[i], y[i], a.eps, a.alpha, a.steps, norm="linf", amp_scale=amp_scale)
    if (~is_inf).any():
        j = ~is_inf
        xa[j] = pgd(net, x[j], y[j], a.eps_l2, a.alpha_l2, a.steps, norm="l2", amp_scale=amp_scale)
    return xa


def adversarial_batch(net, x, y, a, it, amp_scale=1.0):
    """Returns (list of adversarial batches to train on, info dict)."""
    n = len(y)
    info = {}
    if a.norm == "linf":
        return [pgd(net, x, y, a.eps, a.alpha, a.steps, norm="linf", amp_scale=amp_scale)], {"frac_linf": 1.0}
    if a.norm == "l2":
        return [pgd(net, x, y, a.eps_l2, a.alpha_l2, a.steps, norm="l2", amp_scale=amp_scale)], {"frac_linf": 0.0}
    if a.norm == "alt":
        use_inf = torch.full((n,), it % 2 == 0, dtype=torch.bool, device=x.device)
    elif a.norm == "rand":
        use_inf = torch.rand(n, device=x.device) < 0.5
    elif a.norm == "dual":
        use_inf, rho = dual_choice(net, x, y, a.eps, a.eps_l2, amp_scale)
        info["rho_median"] = rho.median().item()
    elif a.norm in ("max", "avg"):
        xi = pgd(net, x, y, a.eps, a.alpha, a.steps, norm="linf", amp_scale=amp_scale)
        x2 = pgd(net, x, y, a.eps_l2, a.alpha_l2, a.steps, norm="l2", amp_scale=amp_scale)
        if a.norm == "avg":
            return [xi, x2], {"frac_linf": 0.5}
        with torch.no_grad():
            li = F.cross_entropy(net(xi).float(), y, reduction="none")
            l2 = F.cross_entropy(net(x2).float(), y, reduction="none")
        use_inf = li >= l2
        info["frac_linf"] = use_inf.float().mean().item()
        return [torch.where(use_inf.view(-1, 1, 1, 1), xi, x2)], info
    else:
        raise ValueError(a.norm)
    info["frac_linf"] = use_inf.float().mean().item()
    return [_split_pgd(net, x, y, use_inf, a, amp_scale)], info


@torch.no_grad()
def _ce(net, x, y):
    return F.cross_entropy(net(x).float(), y, reduction="none")


def criterion_agreement(net, x, y, a, steps=10):
    """Does the dual criterion predict the norm in which PGD actually hurts most?
    Evaluated with the model in eval mode on a fixed validation subset."""
    net.eval()
    pred_inf, rho = dual_choice(net, x, y, a.eps, a.eps_l2)
    xi = pgd(net, x, y, a.eps, 2.5 * a.eps / steps, steps, norm="linf")
    x2 = pgd(net, x, y, a.eps_l2, 2.5 * a.eps_l2 / steps, steps, norm="l2")
    true_inf = _ce(net, xi, y) >= _ce(net, x2, y)
    return {"agree": (pred_inf == true_inf).float().mean().item(),
            "frac_inf_pred": pred_inf.float().mean().item(),
            "frac_inf_true": true_inf.float().mean().item(),
            "rho_q10": rho.quantile(0.1).item(), "rho_med": rho.median().item(), "rho_q90": rho.quantile(0.9).item(),
            "threshold": a.eps_l2 / a.eps}
