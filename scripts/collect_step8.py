"""Étape 8 (relecture du rapport) : compile les runs de validation (1000-4999 seulement) dans results/step8.csv.

    python3 scripts/collect_step8.py            # depuis la racine du dépôt, là où se trouve runs/ (Juliet)
    A3_RUNS=/chemin/vers/copie python3 scripts/collect_step8.py

Lit runs/<name>/config.json, log.csv et eval_best_val1000-5000.json (écrit par scripts/batch_slurm.sh) pour
rand 75 % (étape 8b), both (6,75 ; 2,25), rand 35 % et rand par batch 25 % (étape 8c). Une configuration n'est écrite
que si ses 3 seeds sont présentes. Mêmes colonnes que results/step5_grid.csv (lues par report/make_figures.py).
Affiche moyenne ± écart-type et les écarts appariés par seed, avec IC 95 % de Student (t = 4,30), contre les
références des étapes 1, 2 et 5 (results/*.csv). Descriptif : aucune sélection, le checkpoint soumis ne change pas.
Contrôles : 4 000 images, budgets, FGSM ≥ PGD-20 ≥ APGD, ≤ 5 % à ε∞ = 0,3 et à ε₂ = 5, configuration conforme au nom.
"""
import csv
import json
import os
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("A3_RUNS", os.path.join(ROOT, "runs"))
T95 = 4.303
CONFIGS = {  # nom sans _s<seed> → réglages attendus dans config.json
    "trades_b9_rand75": dict(variant="rand", p=0.75),
    "trades_b9_rand35": dict(variant="rand", p=0.35),
    "trades_b9_randb25": dict(variant="rand_batch", p=0.25),
    "trades_both_i6p75_l2p25": dict(variant="both", beta_inf=6.75, beta_l2=2.25),
}
FIELDS = ["run", "variant", "p", "beta_inf", "beta_l2", "seed", "clean", "linf", "l2", "score", "best_epoch",
          "time_s_per_epoch", "frac_l2"]


def load_csv(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def one_run(name):
    d = os.path.join(RUNS, name)
    files = [os.path.join(d, f) for f in ("config.json", "log.csv", "eval_best_val1000-5000.json")]
    if not all(os.path.exists(f) for f in files):
        return None, []
    cfg = json.load(open(files[0]))
    log = list(csv.DictReader(open(files[1])))
    ev = json.load(open(files[2]))
    problems = []
    if ev.get("n") != 4000 or ev.get("offset") != 1000:
        problems.append(f"{name}: évaluation sur {ev.get('n')} images à partir de {ev.get('offset')}")
    for k, v in ev.items():
        if k.startswith("ok_") and v is not True:
            problems.append(f"{name}: contrôle {k} = {v}")
        if k.startswith("check_") and isinstance(v, dict) and not all(v.values()):
            problems.append(f"{name}: contrainte {k} = {v}")
    best = max(log, key=lambda r: float(r["score"]))
    times = [float(r["time_s"]) for r in log[1:3]]
    row = {"run": name, "variant": cfg["variant"], "p": cfg["p"], "beta_inf": cfg.get("beta_inf") or "",
           "beta_l2": cfg.get("beta_l2") or "", "seed": cfg["seed"], "clean": round(100 * ev["clean"], 3),
           "linf": round(100 * ev["apgd_Linf"], 3), "l2": round(100 * ev["apgd_L2"], 3), "score": ev["score"],
           "best_epoch": best["epoch"], "time_s_per_epoch": round(mean(times), 1),
           "frac_l2": round(mean(float(r["frac_l2"]) for r in log if r.get("frac_l2")), 3)}
    return (row, problems), cfg


def main():
    rows, problems = [], []
    for base, want in CONFIGS.items():
        got = []
        for s in range(3):
            res, cfg = one_run(f"{base}_s{s}")
            if res is None:
                break
            row, pb = res
            problems += pb + [f"{base}_s{s}: {k} = {cfg.get(k)} (attendu {v})" for k, v in want.items() if cfg.get(k) != v]
            got.append(row)
        if len(got) == 3:
            rows += got
        else:
            print(f"{base} : {len(got)}/3 seeds, non écrit")
    out = os.path.join(ROOT, "results", "step8.csv")
    with open(out, "w", newline="") as f:
        f.write("# Étape 8 (relecture) : rand 75 % (8b), both (6,75 ; 2,25), rand 35 %, rand par batch 25 % (8c) ; "
                "β = 9, 60 epochs piecewise, K = 5, APGD-CE sur val[1000:5000] du checkpoint best/ ; précisions en %\n")
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("écrit :", out, f"({len(rows)} runs)")

    def ref(rows_, **kw):
        return {int(r["seed"]): r for r in rows_ if all(str(r[k]) == v for k, v in kw.items())}
    S1, S2, S5 = load_csv("step1_beta.csv"), load_csv("step2_norms.csv"), load_csv("step5_grid.csv")
    REFS = {"linf": ref(S1, method="trades", beta="9"), "rand25": ref(S2, variant="rand", p="0.25"),
            "rand50": ref(S2, variant="rand", p="0.5"), "rho25": ref(S2, variant="rho", p="0.25"),
            "rho50": ref(S2, variant="rho", p="0.5"), "both": ref(S2, variant="both"), "max": ref(S5, variant="max")}
    for base in CONFIGS:
        cur = {int(r["seed"]): r for r in rows if r["run"].startswith(base + "_s")}
        if len(cur) < 3:
            continue
        print(f"== {base}  " + "  ".join(f"{m} {mean(float(cur[s][m]) for s in range(3)):.2f}"
                                         f"±{stdev(float(cur[s][m]) for s in range(3)):.2f}"
                                         for m in ("clean", "linf", "l2", "score", "time_s_per_epoch", "frac_l2")))
        for name, r in REFS.items():
            for m in ("score", "linf", "l2"):
                dd = [float(cur[s][m]) - float(r[s][m]) for s in range(3)]
                h = T95 * stdev(dd) / 3 ** 0.5
                print(f"   - {name:6s} {m:5s} {mean(dd):+.2f} [{mean(dd) - h:+.2f}, {mean(dd) + h:+.2f}] "
                      f"({' / '.join(f'{x:+.2f}' for x in dd)})")
    print("PROBLÈMES :" if problems else "contrôles : OK", *problems, sep="\n  ")


if __name__ == "__main__":
    main()
