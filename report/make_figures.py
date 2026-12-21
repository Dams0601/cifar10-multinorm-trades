"""Figures and numbers of the A3 report (report/report.tex).

    python report/make_figures.py

Reads results/step1_beta.csv, step2_norms.csv, step3_100epochs.csv, step4_beta4p5.csv and, if present,
results/final/*.json (single test-set evaluation and full AutoAttack, scripts/final_eval.sh and review_checks.sh). Writes report/figures/*.pdf and
report/final_numbers.tex (LaTeX macros; a red "TBD" stands for any final number not yet available).
Also prints the statistics quoted in the text.
"""
import csv
import glob
import json
import os
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

# Colour = metric, everywhere in the report (validated categorical slots 1-3, light surface).
LINF, L2, CLEAN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e1", "#8a8a86"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TEXTW = 6.69  # \textwidth in inches (A4, 2 cm margins)


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


S1, S2, S3 = load("step1_beta.csv"), load("step2_norms.csv"), load("step3_100epochs.csv")
S4 = load("step4_beta4p5.csv")      # TRADES-L∞ at β = 4.5 (= the L∞ weight of both), run after the review
S14 = S1 + S4                         # β sweep including 4.5
BETAS = [1, 3, 4.5, 6, 9, 12]
METRICS = ["clean", "linf", "l2", "score"]


def by_seed(rows, **kw):
    """{seed: row} for the rows matching kw."""
    return {int(r["seed"]): r for r in rows if all(r[k] == v for k, v in kw.items())}


def ms(d, m):
    v = [float(r[m]) for r in d.values()]
    return mean(v), stdev(v)


PGD = by_seed(S1, method="pgd")
LINF60 = by_seed(S1, method="trades", beta="9")
CFG = {"linf": LINF60, "rand25": by_seed(S2, variant="rand", p="0.25"), "rho25": by_seed(S2, variant="rho", p="0.25"),
       "rand50": by_seed(S2, variant="rand", p="0.5"), "rho50": by_seed(S2, variant="rho", p="0.5"),
       "both": by_seed(S2, variant="both"), "l2": by_seed(S2, variant="l2"), "pgd": PGD,
       "linf45": by_seed(S4, method="trades", beta="4.5")}

# ------------------------------------------------------------------ printed statistics
print("== Table 1 (mean ± sd over 3 seeds, val[1000:5000], APGD-CE)")
for k, d in CFG.items():
    print(f"{k:7s}", "  ".join("%.1f ± %.1f" % ms(d, m) for m in METRICS))
print("== paired differences vs linf (per seed 0/1/2, mean)")
for k in ["rand25", "rho25", "rand50", "rho50", "both", "l2", "pgd", "linf45"]:
    for m in METRICS:
        dd = [float(CFG[k][s][m]) - float(LINF60[s][m]) for s in range(3)]
        print(f"{k:7s} {m:6s} {mean(dd):+.2f}  ({' / '.join('%+.1f' % x for x in dd)})")
print("== rho - rand, same p, same seed")
for p in ["25", "50"]:
    for m in METRICS:
        dd = [float(CFG["rho" + p][s][m]) - float(CFG["rand" + p][s][m]) for s in range(3)]
        print(f"p={p} {m:6s} {mean(dd):+.2f}  ({' / '.join('%+.2f' % x for x in dd)})")
print("== decomposition of both - linf through linf at beta = 4.5 (per seed 0/1/2, mean)")
for a, b in [("linf45", "linf"), ("both", "linf45"), ("rand25", "linf45")]:
    for m in METRICS:
        dd = [float(CFG[a][s][m]) - float(CFG[b][s][m]) for s in range(3)]
        print(f"{a}-{b} {m:6s} {mean(dd):+.2f}  ({' / '.join('%+.2f' % x for x in dd)})")
print("== beta sweep")
for b in BETAS:
    d = by_seed(S14, method="trades", beta=f"{b:g}")
    print("beta", b, "  ".join("%.1f ± %.1f" % ms(d, m) for m in METRICS))
print("== step 3 (100 epochs)")
for v, p in [("linf", "0"), ("rand", "0.25"), ("both", "")]:
    d = by_seed(S3, variant=v, p=p)
    dd = [float(r["score"]) - float(r["score_60ep"]) for r in d.values()]
    drop = [float(r["val_last"]) - float(r["val_best"]) for r in d.values()]
    print(v, "  ".join("%.1f ± %.1f" % ms(d, m) for m in METRICS), " Δ100-60 %+.2f" % mean(dd), dd,
          " best_ep", [r["best_epoch"] for r in d.values()], " last-best %.1f" % mean(drop))
r100 = by_seed(S3, variant="rand", p="0.25"); l100 = by_seed(S3, variant="linf", p="0"); b100 = by_seed(S3, variant="both", p="")
print("rand25-linf @100:", [round(float(r100[s]["score"]) - float(l100[s]["score"]), 2) for s in range(3)],
      " both-linf @100:", [round(float(b100[s]["score"]) - float(l100[s]["score"]), 2) for s in range(3)],
      " both-rand25 @100:", [round(float(b100[s]["score"]) - float(r100[s]["score"]), 2) for s in range(3)])
print("best epochs step 2:", {k: [d[s]["best_epoch"] for s in range(3)] for k, d in CFG.items()})


def errbar(ax, x, d, m, color, marker="o", ls="-", label=None, mfc=None, offset=0.0):
    mu = [ms(dd, m)[0] for dd in d]
    sd = [ms(dd, m)[1] for dd in d]
    xs = np.asarray(x, float) + offset
    ax.errorbar(xs, mu, yerr=sd, color=color, marker=marker, ls=ls, capsize=2, elinewidth=0.8, label=label,
                mfc=mfc or color, mec=color, zorder=3)
    for dd, xi in zip(d, xs):
        ax.scatter([xi] * len(dd), [float(r[m]) for r in dd.values()], s=9, color=color, alpha=.55, lw=0, zorder=2)
    return mu


# ------------------------------------------------------------------ Figure 1: β sweep
def fig_beta():
    betas = BETAS
    d = [by_seed(S14, method="trades", beta=f"{b:g}") for b in betas]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 1.85), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.28})
    errbar(a, betas, d, "score", INK)
    mu, sd = ms(PGD, "score")
    a.axhspan(mu - sd, mu + sd, color=REF, alpha=.18, lw=0)
    a.axhline(mu, color=REF, ls="--", lw=1)
    a.text(1, mu + sd + .25, "PGD-AT (same cost)", color=MUTED, fontsize=7, va="bottom", ha="left")
    a.set(xlabel=r"$\beta$", ylabel=r"score (L$_\infty$ + L$_2$, /200)", xticks=betas, xticklabels=[f"{x:g}" for x in betas])
    a.set_title(r"(a) APGD score of TRADES-L$_\infty$", loc="left")
    for m, c, name in [("clean", CLEAN, "clean"), ("linf", LINF, r"L$_\infty$ (0.03)"), ("l2", L2, r"L$_2$ (0.5)")]:
        mu = errbar(b, betas, d, m, c)
        b.text(12.6, mu[-1], name, color=c if m != "clean" else "#137a55", fontsize=7, va="center")
    b.set(xlabel=r"$\beta$", ylabel="accuracy (%)", xticks=betas, xticklabels=[f"{x:g}" for x in betas], xlim=(0.3, 15.8))
    b.set_title("(b) accuracies", loc="left")
    fig.savefig(os.path.join(OUT, "beta.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2: share p of L2 images = weight of the L2 KL
S5 = load("step5_grid.csv")                                     # max and rand 7 % (step 5b)
CFG["max"] = by_seed(S5, variant="max")
CFG["rand7"] = by_seed(S5, variant="rand")
S8 = load("step8.csv") if os.path.exists(os.path.join(ROOT, "results", "step8.csv")) else []   # review runs (step 8)
for key, kw in [("rand35", dict(variant="rand", p="0.35")), ("rand75", dict(variant="rand", p="0.75")),
                ("randb25", dict(variant="rand_batch", p="0.25")), ("bothw", dict(variant="both"))]:
    d = by_seed(S8, **kw)
    if len(d) == 3:
        CFG[key] = d
MAXC = "#6a51a3"


def fig_p():
    """(a) score against p (dashed: segment not measured); (b) the (acc_inf, acc_2) plane: rand(p) traces a frontier,
    rho, max and both are placed on it."""
    rand_keys = [k for k in ["linf", "rand7", "rand25", "rand35", "rand50", "rand75", "l2"] if k in CFG]
    pval = {"linf": 0, "rand7": 7, "rand25": 25, "rand35": 35, "rand50": 50, "rand75": 75, "l2": 100}
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 2.0), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.22})
    ps = [pval[k] for k in rand_keys]
    mu = [ms(CFG[k], "score")[0] for k in rand_keys]
    sd = [ms(CFG[k], "score")[1] for k in rand_keys]
    last = max(i for i, x in enumerate(ps) if x <= 50 or x < 100 and "rand75" in CFG)   # last measured point before l2
    a.plot(ps[:last + 1], mu[:last + 1], color=INK, lw=1.6, zorder=3)
    a.plot(ps[last:], mu[last:], color=INK, lw=1.2, ls=(0, (3, 2)), zorder=3)
    a.errorbar(ps, mu, yerr=sd, color=INK, marker="o", ls="none", capsize=2, elinewidth=.8, zorder=4,
               label=r"random ($\mathtt{rand}$)")
    for k in rand_keys:
        a.scatter([pval[k]] * 3, [float(r["score"]) for r in CFG[k].values()], s=8, color=INK, alpha=.4, lw=0)
    errbar(a, [25, 50], [CFG["rho25"], CFG["rho50"]], "score", INK, marker="D", ls="none", mfc="white", offset=3,
           label=r"lowest $\rho$ ($\mathtt{rho}$)")
    errbar(a, [7.4], [CFG["max"]], "score", MAXC, marker="^", ls="none", offset=0, label=r"worse norm ($\mathtt{max}$)")
    m_, s_ = ms(CFG["both"], "score")
    a.axhspan(m_ - s_, m_ + s_, color=REF, alpha=.2, lw=0)
    a.axhline(m_, color=REF, ls="--", lw=1, label=r"$\mathtt{both}$ (2 attacks)")
    a.set(xlabel=r"share $p$ attacked in L$_2$ (%) = weight of the L$_2$ KL", ylabel="score (/200)",
          xticks=[0, 25, 50, 75, 100], ylim=(106.5, 121))
    a.set_title("(a) score against the share of L$_2$ images", loc="left")
    a.legend(loc="lower center", handlelength=1.6, ncol=1, borderaxespad=.2)

    X0, X1, Y0, Y1 = 47.3, 54.2, 58.8, 70.0
    for S in range(110, 124, 2):                                # iso-score lines acc_inf + acc_2 = S
        b.plot([X0, X1], [S - X0, S - X1], color=GRID, lw=.8, zorder=0)
    xy = {k: (ms(CFG[k], "linf"), ms(CFG[k], "l2")) for k in CFG}
    fr = [k for k in rand_keys if k != "l2"]
    b.plot([xy[k][0][0] for k in fr], [xy[k][1][0] for k in fr], color=INK, lw=1.2, zorder=2)
    x2, y2 = xy["l2"][0][0], xy["l2"][1][0]                      # l2 (40.7; 69.3) is off the axes: arrow towards it
    xe, ye = xy[fr[-1]][0][0], xy[fr[-1]][1][0]
    t = (X0 + .05 - xe) / (x2 - xe)
    b.annotate("", xy=(X0 + .05, ye + t * (y2 - ye)), xytext=(xe, ye),
               arrowprops=dict(arrowstyle="->", color=INK, lw=1, ls=(0, (3, 2))))
    b.text(X0 + .05, ye + t * (y2 - ye) + .45, r"to L$_2$ only (%.1f; %.1f)" % (x2, y2), fontsize=6.5, color=MUTED)
    # markers: circle = rand (one attack, image by image), diamond = rho, cross = rand drawn per batch,
    # square = two attacks per image (both), triangle = max (two attacks, worse norm kept)
    STY = {  # key: label, marker, colour, filled, (dx, dy), ha  -- (dx, dy) in the main panel, or in the inset
        "linf": (r"$\mathtt{linf}$", "o", INK, True, (-.72, 0), "right"),
        "rand7": ("7 %", "o", INK, True, (-.34, 0), "right"),
        "rand25": (r"$\mathtt{rand}$ 25 %", "o", INK, True, (.11, -.13), "left"),
        "rand35": (r"$\mathtt{rand}$ 35 %", "o", INK, True, (.2, .2), "left"),
        "rand50": ("50 %", "o", INK, True, (-.12, -.5), "right"),
        "rand75": ("75 %", "o", INK, True, (0, -.65), "center"),
        "rho25": (r"$\mathtt{rho}$ 25 %", "D", INK, False, (-.27, -.32), "left"),
        "rho50": (r"$\mathtt{rho}$ 50 %", "D", INK, False, (0, .6), "center"),
        "max": (r"$\mathtt{max}$", "^", MAXC, True, (.12, .3), "left"),
        "both": (r"$\mathtt{both}$", "s", REF, True, (.12, .35), "left"),
        "bothw": (r"$\mathtt{both}$ (0.75; 0.25)", "s", REF, False, (-.22, .55), "left"),
        "randb25": (r"$\mathtt{rand}$ 25 % per batch", "x", INK, True, (-.57, -.38), "left"),
    }
    ZOOM = ["rand25", "rand35", "rho25", "bothw", "randb25"]       # within ~1 point: shown in an inset
    ins = b.inset_axes([0.03, 0.04, 0.56, 0.53])
    IX0, IX1, IY0, IY1 = 51.95, 53.2, 64.85, 66.8
    for S in range(110, 124):
        ins.plot([IX0, IX1], [S - IX0, S - IX1], color=GRID, lw=.6, zorder=0)
    ins.plot([xy[k][0][0] for k in fr], [xy[k][1][0] for k in fr], color=INK, lw=1, zorder=2)

    def mark(ax, k, size, bars):
        lab, mk, c, filled, _, _ = STY[k]
        (x, sx), (y, sy) = xy[k]
        ax.errorbar([x], [y], xerr=[sx] if bars else None, yerr=[sy] if bars else None, fmt=mk, ms=size, color=c,
                    mfc=c if filled else "white", mew=1.5 if mk == "x" else 1.1, elinewidth=.6, capsize=1.2, zorder=4,
                    alpha=1, ecolor=(c if c != REF else MUTED))
    for k in STY:
        if k not in xy:
            continue
        lab, mk, c, filled, (dx, dy), ha = STY[k]
        (x, _), (y, _) = xy[k]
        if k in ZOOM:
            mark(b, k, 3.2, False)                               # small, unlabeled in the main panel
            mark(ins, k, 5, False)                               # means only: s.d. in Table 1
            ins.annotate(lab, xy=(x, y), xytext=(x + dx, y + dy), ha=ha, va="center", fontsize=6.9,
                         color=c if c != REF else MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.6,
                                                                          shrinkA=1, shrinkB=3))
        else:
            mark(b, k, 4.5, True)
            b.text(x + dx, y + dy, lab, ha=ha, va="center", fontsize=7.2, color=c if c != REF else MUTED)
    ins.set(xlim=(IX0, IX1), ylim=(IY0, IY1), facecolor="white")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.grid(False)
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color(MUTED)
        sp.set_linewidth(.6)
    b.indicate_inset_zoom(ins, edgecolor=MUTED, lw=.6, alpha=.9)
    b.set(xlim=(X0, X1), ylim=(Y0, Y1), xlabel=r"L$_\infty$ accuracy (%)", ylabel=r"L$_2$ accuracy (%)")
    b.grid(False)
    b.set_title(r"(b) L$_\infty$ against L$_2$ accuracy (grey: equal score)", loc="left")
    fig.savefig(os.path.join(OUT, "share_p.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Figure 4: cost and training length
COST = {"linf": 18.0, "rand25": 17.9, "rho25": 19.8, "both": 30.5}   # s/epoch, one job, same A100 (job 148839)


def fig_cost():
    """Side results in one figure: (a) score against beta (TRADES-linf), (b) score against cost, (c) 60 vs 100 epochs."""
    fig, (c, a, b) = plt.subplots(1, 3, figsize=(TEXTW, 1.65), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.34})
    betas = BETAS
    errbar(c, betas, [by_seed(S14, method="trades", beta=f"{x:g}") for x in betas], "score", INK)
    mu, sd = ms(PGD, "score")
    c.axhspan(mu - sd, mu + sd, color=REF, alpha=.18, lw=0)
    c.axhline(mu, color=REF, ls="--", lw=1)
    c.text(12, mu - sd - .3, "PGD-AT", color=MUTED, fontsize=7, va="top", ha="right")
    c.set(xlabel=r"$\beta$", ylabel="score (/200)", xticks=betas, xticklabels=[f"{x:g}" for x in betas])
    c.set_title(r"(a) $\mathtt{linf}$ against $\beta$", loc="left")
    lab = {"linf": r"$\mathtt{linf}$", "rand25": r"$\mathtt{rand}$ 25%", "rho25": r"$\mathtt{rho}$ 25%",
           "both": r"$\mathtt{both}$", "rand50": r"$\mathtt{rand}$ 50%", "rho50": r"$\mathtt{rho}$ 50%"}
    # 50 % runs were not timed (identical computation to 25 %): same cost, drawn hollow and shifted slightly right
    pts = [(k, t / COST["linf"], True) for k, t in COST.items()] + \
          [("rand50", COST["rand25"] / COST["linf"] + .03, False), ("rho50", COST["rho25"] / COST["linf"] + .03, False)]
    for k, x, timed in pts:
        mu, sd = ms(CFG[k], "score")
        a.errorbar(x, mu, yerr=sd, color=INK, marker="o", mfc=INK if timed else "white", capsize=2, elinewidth=.8)
        dx, dy, ha = {"linf": (.04, 0, "left"), "both": (0, -1.1, "center"), "rand25": (-.06, -1.05, "right"),
                      "rand50": (-.06, 1.25, "right"), "rho25": (.08, -1.15, "left"), "rho50": (.08, .65, "left")}[k]
        a.text(x + dx, mu + dy, lab[k], fontsize=7, va="center", ha=ha, color=INK)
    a.set(xlabel=r"time per epoch / $\mathtt{linf}$ (hollow: not timed)", xlim=(0.55, 1.8))
    a.set_title("(b) score against cost", loc="left")
    xs = np.array([0, 1])
    for j, (v, p, name) in enumerate([("linf", "0", "linf"), ("rand", "0.25", "rand25"), ("both", "", "both")]):
        d = by_seed(S3, variant=v, p=p)
        for s, r in d.items():
            b.plot(xs + 3 * j, [float(r["score_60ep"]), float(r["score"])], color=REF, lw=.9, marker="o", ms=3)
        mu60 = mean(float(r["score_60ep"]) for r in d.values())
        mu100 = mean(float(r["score"]) for r in d.values())
        b.plot(xs + 3 * j, [mu60, mu100], color=INK, lw=2, marker="o", ms=4.5, zorder=3)
        b.text(3 * j + .5, 120.9, lab[name], ha="center", fontsize=7)
    b.set_xticks([0, 1, 3, 4, 6, 7], ["60", "100"] * 3)
    b.set(xlabel="epochs (grey: seeds, black: mean)", ylim=(112, 121.6), xlim=(-.5, 7.5))
    b.set_title("(c) 60 against 100 epochs", loc="left")
    b.grid(axis="x", visible=False)
    fig.savefig(os.path.join(OUT, "cost_epochs.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ final numbers (test set, AutoAttack)
def final_numbers():
    fin = os.path.join(ROOT, "results", "final")
    lines = ["% Generated by report/make_figures.py from results/final/*.json -- do not edit by hand."]

    def macro(name, val):
        lines.append(rf"\newcommand{{\{name}}}{{{val}}}")

    tbd = r"\tbd"

    def r1(x):  # round half away from zero, not Python's binary rounding
        return f"{round(x + (1e-9 if x >= 0 else -1e-9), 1):.1f}"

    for cfg, key in [("pgd_pw60", "Pgd"), ("trades_b9", "Linf"), ("trades_b9_rand25", "Randp"),
                     ("trades_b9_rho25", "Rhop"), ("trades_b9_rand50", "Randf"), ("trades_b9_max", "Max"),
                     ("trades_b9_both", "Both")]:
        files = sorted(glob.glob(os.path.join(fin, f"test_{cfg}_s[0-9].json")))
        res = [json.load(open(f)) for f in files]
        for m, mk in [("clean", "Clean"), ("apgd_Linf", "Inf"), ("apgd_L2", "Two"), ("score", "Score")]:
            if len(res) == 3:
                v = [100 * r[m] if m != "score" else r[m] for r in res]
                macro(f"test{key}{mk}", f"{r1(mean(v))}\\,$\\pm$\\,{r1(stdev(v))}")
            else:
                macro(f"test{key}{mk}", tbd)
        # paired difference with TRADES-linf on the test set (same seed), mean and 95 % Student interval (t = 4.303)
        ref = [json.load(open(os.path.join(fin, f"test_trades_b9_s{s}.json")))["score"] for s in range(3)]
        if cfg == "trades_b9":
            macro(f"test{key}Delta", "---")
        elif len(res) == 3:
            d = [r["score"] - q for r, q in zip(res, ref)]
            h = 4.303 * stdev(d) / 3 ** 0.5
            sg = lambda x: ("$+" if x >= 0 else "$-") + r1(abs(x)) + "$"  # noqa: E731
            macro(f"test{key}Delta", f"{sg(mean(d))} [{sg(mean(d) - h)}, {sg(mean(d) + h)}]")
        else:
            macro(f"test{key}Delta", tbd)
    for split, key in [("val1000-5000", "Val"), ("test", "Test")]:
        f = os.path.join(fin, f"submitted_{split}_aa.json")
        r = json.load(open(f)) if os.path.exists(f) else None
        for m, mk in [("clean", "Clean"), ("apgd_Linf", "ApgdInf"), ("apgd_L2", "ApgdTwo"), ("score", "ApgdScore"),
                      ("aa_Linf", "AaInf"), ("aa_L2", "AaTwo"), ("score_aa", "AaScore")]:
            if r is None or m not in r:
                macro(f"sub{key}{mk}", tbd)
            else:
                macro(f"sub{key}{mk}", r1(100 * r[m] if not m.startswith('score') else r[m]))
    # seed 1 (paired with the submitted checkpoint, both seed 1): APGD-CE and full AutoAttack on the test set
    for run, key in [("trades_b9_s1", "Linf"), ("trades_b9_rand25_s1", "Randp")]:
        f = os.path.join(fin, f"test_{run}_aa.json")
        r = json.load(open(f)) if os.path.exists(f) else None
        for m, mk in [("clean", "Clean"), ("apgd_Linf", "ApgdInf"), ("apgd_L2", "ApgdTwo"), ("score", "ApgdScore"),
                      ("aa_Linf", "AaInf"), ("aa_L2", "AaTwo"), ("score_aa", "AaScore")]:
            if r is None or m not in r:
                macro(f"sOne{key}{mk}", tbd)
            else:
                macro(f"sOne{key}{mk}", r1(100 * r[m] if not m.startswith('score') else r[m]))
    with open(os.path.join(ROOT, "report", "final_numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("final numbers:", "missing" if not os.path.isdir(fin) else sorted(os.listdir(fin)))


fig_p()
fig_cost()
final_numbers()
