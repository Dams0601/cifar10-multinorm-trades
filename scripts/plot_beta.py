"""Figures de l'étape 1 : score et précisions APGD en fonction de β (TRADES L∞), PGD-AT en référence.
    python scripts/plot_beta.py            → results/figures/beta_score.{pdf,png} et results/figures/beta_details.{pdf,png}
Moyenne sur 3 seeds ; barres = écart-type ; points clairs = seeds individuelles."""
import csv
import os
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "step1_beta.csv")
OUT = os.path.join(ROOT, "results", "figures")

BLUE = "#2a78d6"          # série TRADES (slot catégoriel 1)
REF = "#52514e"           # référence PGD-AT : encre neutre, pas une couleur de série
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ORANGE = "#eb6834"        # segment L2 (slot catégoriel 2)
GREEN, RED = "#1b7a3a", "#b3362f"   # signe de l'écart avec PGD-AT (texte, toujours avec + ou −)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def fr(x, nd=1):
    """Nombre à la française : virgule décimale."""
    return f"{x:.{nd}f}".replace(".", ",")


def load():
    with open(SRC) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    pgd = [r for r in rows if r["method"] == "pgd"]
    tr = {}
    for r in rows:
        if r["method"] == "trades":
            tr.setdefault(float(r["beta"]), []).append(r)
    return pgd, dict(sorted(tr.items()))


def panel(ax, pgd, tr, key, ylabel, label_ref=True, star=None):
    betas = list(tr)
    vals = [[float(r[key]) for r in tr[b]] for b in betas]
    m, s = [mean(v) for v in vals], [stdev(v) for v in vals]
    ref = [float(r[key]) for r in pgd]
    rm, rs = mean(ref), stdev(ref)
    ax.axhspan(rm - rs, rm + rs, color=REF, alpha=0.10, lw=0)
    ax.axhline(rm, color=REF, lw=1.2, ls=(0, (4, 3)))
    if label_ref:                                   # étiquette directe, à gauche, au-dessus de la ligne
        ax.annotate(f"PGD-AT : {fr(rm)} ± {fr(rs)}", (betas[0], rm + rs), xytext=(-2, 3),
                    textcoords="offset points", va="bottom", ha="left", color=MUTED, fontsize=9)
    for b, v in zip(betas, vals):
        ax.scatter([b] * len(v), v, s=14, color=BLUE, alpha=0.30, lw=0, zorder=2)
    ax.errorbar(betas, m, yerr=s, color=BLUE, lw=1.5, marker="o", ms=6, capsize=3,
                mec="white", mew=1.2, zorder=3)
    if star is not None:
        i = betas.index(star)
        ax.annotate(f"β* = {star:g} : {fr(m[i])} ± {fr(s[i])}", (star, m[i] + s[i]), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=9)
        ax.set_ylim(top=m[i] + s[i] + 0.9)
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fr(v, 0) if float(v).is_integer() else fr(v)))
    ax.set_xlabel("β (poids du terme KL de TRADES)")
    ax.set_ylabel(ylabel)


def main():
    os.makedirs(OUT, exist_ok=True)
    pgd, tr = load()

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    panel(ax, pgd, tr, "score", "Score APGD (L∞ + L2, sur 200)", star=9.0)
    ax.set_title("TRADES L∞ : score en fonction de β (3 seeds, moyenne ± écart-type)",
                 loc="left", fontsize=10.5, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"beta_score.{ext}"))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (key, lab) in zip(axes, [("clean", "Précision propre (%)"), ("linf", "APGD L∞, ε = 0,03 (%)"),
                                     ("l2", "APGD L2, ε = 0,5 (%)")]):
        panel(ax, pgd, tr, key, lab, label_ref=False)
    fig.suptitle("Ce que β échange : précision propre contre robustesse L∞ ; la L2 ne suit pas",
                 x=0.01, y=1.02, ha="left", fontsize=10.5, color=INK)
    handles = [Line2D([], [], color=BLUE, lw=1.5, marker="o", ms=6, mec="white", mew=1.2,
                      label="TRADES L∞ (moyenne ± écart-type, 3 seeds)"),
               Line2D([], [], color=REF, lw=1.2, ls=(0, (4, 3)), label="PGD-AT, 60 epochs (moyenne)"),
               Patch(color=REF, alpha=0.10, lw=0, label="PGD-AT ± écart-type")]
    fig.tight_layout(w_pad=2.5)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=9, labelcolor=INK)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"beta_details.{ext}"))
    stacked(pgd, tr)
    print("écrit :", ", ".join(sorted(os.listdir(OUT))))


def stacked(pgd, tr):
    """Barres horizontales empilées L∞ + L2 (= score), classées par score, PGD-AT en référence."""
    rows = [("PGD-AT (référence)", pgd, True)] + [(f"TRADES β = {b:g}", rs, False) for b, rs in tr.items()]
    agg = []
    for name, rs, ref in rows:
        v = {k: [float(r[k]) for r in rs] for k in ("linf", "l2", "score")}
        agg.append(dict(name=name, ref=ref, linf=mean(v["linf"]), l2=mean(v["l2"]), score=mean(v["score"]),
                        sd=stdev(v["score"])))
    ref_score = next(a["score"] for a in agg if a["ref"])
    agg.sort(key=lambda a: a["score"])                  # barh dessine de bas en haut : le meilleur en haut

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ys = range(len(agg))
    h, gap = 0.58, 0.25                                 # gap en unités de données (≈ 2 px à 200 dpi)
    for y, a in zip(ys, agg):
        ax.barh(y, a["linf"] - gap / 2, height=h, color=BLUE, lw=0)
        ax.barh(y, a["l2"] - gap / 2, left=a["linf"] + gap / 2, height=h, color=ORANGE, lw=0)
        ax.text(a["linf"] / 2, y, fr(a["linf"]), ha="center", va="center", color="white", fontsize=9)
        ax.text(a["linf"] + a["l2"] / 2, y, fr(a["l2"]), ha="center", va="center", color=INK, fontsize=9)
        ax.plot([a["score"] - a["sd"], a["score"] + a["sd"]], [y, y], color=INK, lw=1.0, zorder=4)
        d = a["score"] - ref_score
        ax.text(123, y, fr(a["score"]), ha="left", va="center", color=INK, fontsize=9.5)
        ax.text(148, y, "réf." if a["ref"] else ("+" if d > 0 else "") + fr(d).replace("-", "−"),
                ha="right", va="center", fontsize=9.5,
                color=MUTED if a["ref"] else (GREEN if d > 0 else RED))
    ax.axvline(ref_score, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=5)
    ax.text(ref_score, len(agg) - 0.35, f"PGD-AT {fr(ref_score)}", ha="center", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(123, len(agg) - 0.45, "Score", ha="left", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(148, len(agg) - 0.45, "Δ PGD-AT", ha="right", va="bottom", color=MUTED, fontsize=8.5)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([a["name"] for a in agg])
    for t, a in zip(ax.get_yticklabels(), agg):
        t.set_color(INK)
        if a["ref"]:
            t.set_fontweight("bold")
    ax.set_xlim(0, 120)
    ax.set_ylim(-0.6, len(agg) - 0.15)
    ax.set_xticks(range(0, 121, 20))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Précision APGD (%) : L∞ (ε = 0,03) + L2 (ε = 0,5) = score sur 200")
    handles = [Patch(color=BLUE, label="L∞"), Patch(color=ORANGE, label="L2"),
               Line2D([], [], color=INK, lw=1.0, label="± écart-type du score (3 seeds)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9,
              labelcolor=INK, borderaxespad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"beta_stacked.{ext}"))


if __name__ == "__main__":
    main()
