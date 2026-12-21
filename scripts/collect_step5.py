"""Étape 5 : compile la grille des poids de both et la variante max (validation 1000-4999 seulement).

    python3 scripts/collect_step5.py            # depuis la racine du dépôt, là où se trouve runs/ (Juliet)

Lit runs/<name>/config.json, log.csv et eval_best_val1000-5000.json (écrit par scripts/batch_slurm.sh).
Écrit results/step5_grid.csv (mêmes colonnes que step2_norms.csv, plus beta_inf / beta_l2) et affiche :
  - moyenne ± écart-type sur 3 seeds (propre, L∞, L2, score, temps par epoch, part d'images en L2) ;
  - écarts appariés par seed contre la référence both (4,5 ; 4,5) de l'étape 2, avec IC 95 % de Student (t = 4,30) ;
  - pour max, les écarts contre rand 7 % (étape 5b, même dose, hors sélection), linf, rand 25 %, rand 50 % et both ;
  - la configuration retenue par la règle fixée avant les résultats (scripts/batches/step5_seed*.txt).
Contrôles : 3 seeds présentes, évaluation sur 4 000 images, budgets d'attaque respectés, PGD-20 ≥ APGD, ≤ 5 % à ε∞ = 0,3,
poids enregistrés dans config.json conformes au nom du run. Bibliothèque standard uniquement.
"""
import csv
import json
import os
import sys
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("A3_RUNS", os.path.join(ROOT, "runs"))        # A3_RUNS : test seulement
T95 = 4.303                                   # Student, 2 degrés de liberté
CONFIGS = {                                   # nom (sans _s<seed>) → (β∞, β₂) attendus, ou la variante attendue
    "trades_both_i3_l3": (3.0, 3.0),
    "trades_both_i6_l6": (6.0, 6.0),
    "trades_both_i6_l3": (6.0, 3.0),
    "trades_both_i3_l6": (3.0, 6.0),
    "trades_b9_max": "max",
    "trades_b9_rand7": "rand",                # étape 5b : contrôle de max à dose égale (p = 0,07), hors sélection
}
REF = "trades_b9_both"                        # (4,5 ; 4,5), étape 2
FIELDS = ["run", "variant", "beta_inf", "beta_l2", "seed", "clean", "linf", "l2", "score", "best_epoch",
          "time_s_per_epoch", "frac_l2", "frac_l2_best_epoch"]
problems = []


def load_run(name):
    d = os.path.join(RUNS, name)
    cfg = json.load(open(os.path.join(d, "config.json")))
    ev = json.load(open(os.path.join(d, "eval_best_val1000-5000.json")))
    log = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    # contrôles de l'évaluation
    if ev.get("n") != 4000:
        problems.append(f"{name}: évaluation sur {ev.get('n')} images au lieu de 4000")
    for nm in ("Linf", "L2"):
        c = ev.get(f"check_{nm}", {})
        if not (c.get("budget_ok") and c.get("range_ok")):
            problems.append(f"{name}: budget/plage {nm} non respecté")
        if ev.get(f"ok_pgd20_ge_apgd_{nm}") is False:
            problems.append(f"{name}: PGD-20 < APGD en {nm} (attaque suspecte)")
    if ev.get("ok_eps0.3_near_0") is not True:
        problems.append(f"{name}: précision {ev.get('acc_linf_eps0.3')} sous PGD-50 à ε∞ = 0,3 (attendu ≤ 5 %)")
    if len(log) != cfg["epochs"]:
        problems.append(f"{name}: {len(log)} epochs dans log.csv sur {cfg['epochs']}")
    scores = [float(r["score"]) for r in log]
    best = scores.index(max(scores))                          # même règle que train.py (premier maximum)
    fl = [float(r["frac_l2"]) for r in log if r.get("frac_l2") not in (None, "")]
    return cfg, {
        "run": name, "variant": cfg["variant"], "seed": cfg["seed"],
        "beta_inf": cfg["beta_inf"] if cfg["variant"] == "both" else "",
        "beta_l2": cfg["beta_l2"] if cfg["variant"] == "both" else "",
        "clean": round(100 * ev["clean"], 2), "linf": round(100 * ev["apgd_Linf"], 2),
        "l2": round(100 * ev["apgd_L2"], 2), "score": round(ev["score"], 2),
        "best_epoch": best + 1, "time_s_per_epoch": round(mean(float(r["time_s"]) for r in log), 1),
        "frac_l2": round(mean(fl), 3) if fl else "", "frac_l2_best_epoch": round(fl[best], 3) if fl else "",
    }


def load_csv(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def step2(variant, p=None):
    """{seed: ligne} de l'étape 2 (β = 9), ou de l'étape 1 pour linf."""
    if variant == "linf":
        rows = [r for r in load_csv("step1_beta.csv") if r["method"] == "trades" and r["beta"] == "9"]
    else:
        rows = [r for r in load_csv("step2_norms.csv") if r["variant"] == variant and (p is None or r["p"] == p)]
    return {int(r["seed"]): {k: float(r[k]) for k in ("clean", "linf", "l2", "score", "time_s_per_epoch")}
            for r in rows}


def ms(vals):
    return f"{mean(vals):6.2f} ± {stdev(vals):4.2f}" if len(vals) > 1 else f"{vals[0]:6.2f}"


def paired(a, b, m):
    """Écart apparié a − b sur les seeds communes : moyenne, IC 95 %, valeurs par seed."""
    dd = [a[s][m] - b[s][m] for s in sorted(a) if s in b]
    if len(dd) < 2:
        return f"{dd}"
    h = T95 * stdev(dd) / len(dd) ** 0.5
    return f"{mean(dd):+5.2f} [{mean(dd) - h:+5.2f} ; {mean(dd) + h:+5.2f}]  ({' / '.join(f'{x:+.2f}' for x in dd)})"


def main():
    rows, res = [], {}
    for base, w in CONFIGS.items():
        res[base] = {}
        for s in range(3):
            name = f"{base}_s{s}"
            if not os.path.exists(os.path.join(RUNS, name, "eval_best_val1000-5000.json")):
                problems.append(f"{name}: évaluation absente (run pas fini ?)")
                continue
            cfg, r = load_run(name)
            if isinstance(w, tuple) and (cfg["beta_inf"], cfg["beta_l2"]) != w:
                problems.append(f"{name}: poids {cfg['beta_inf'], cfg['beta_l2']} au lieu de {w}")
            if isinstance(w, str) and cfg["variant"] != w:
                problems.append(f"{name}: variante {cfg['variant']} au lieu de {w}")
            if w == "rand" and abs(cfg["p"] - 0.07) > 1e-9:
                problems.append(f"{name}: p = {cfg['p']} au lieu de 0.07")
            rows.append(r)
            res[base][s] = {k: float(r[k]) for k in ("clean", "linf", "l2", "score", "time_s_per_epoch")}
            res[base][s]["frac_l2"] = float(r["frac_l2"]) if r["frac_l2"] != "" else float("nan")

    out = os.environ.get("A3_OUT", os.path.join(ROOT, "results", "step5_grid.csv"))
    with open(out, "w", newline="") as f:
        f.write("# Étape 5 : grille des poids de both (β∞ ; β₂) et variante max (β = 9), 60 epochs piecewise, K = 5, "
                "APGD-CE sur val[1000:5000] du checkpoint best/ (PGD-10 sur val[0:1000]) ; précisions en %\n")
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("écrit :", out, f"({len(rows)} runs)")

    ref = step2("both")
    others = {"linf (β = 9)": step2("linf"), "rand 25 %": step2("rand", "0.25"), "rand 50 %": step2("rand", "0.5"),
              "both (4,5 ; 4,5)": ref}
    print("\n== moyenne ± écart-type (3 seeds), validation 1000-4999")
    print(f"{'config':22s} {'propre':>15s} {'L∞':>15s} {'L2':>15s} {'score':>15s} {'s/epoch':>8s} {'part L2':>8s}")
    table = {"both (4,5 ; 4,5)": ref, **{b: d for b, d in res.items() if d}}
    for k, d in table.items():
        if not d:
            continue
        fl = [v.get("frac_l2", float("nan")) for v in d.values()]
        print(f"{k:22s} " + " ".join(f"{ms([v[m] for v in d.values()]):>15s}" for m in ("clean", "linf", "l2", "score"))
              + f" {mean(v['time_s_per_epoch'] for v in d.values()):8.1f} {mean(fl):8.3f}")

    print("\n== écart apparié contre both (4,5 ; 4,5), IC 95 % (t = 4,30)")
    for b, d in res.items():
        if b in ("trades_b9_max", "trades_b9_rand7") or len(d) < 2:
            continue
        print(f"-- {b}")
        for m in ("clean", "linf", "l2", "score"):
            print(f"   {m:6s} {paired(d, ref, m)}")

    if len(res["trades_b9_rand7"]) >= 2:                       # étape 5b : un seul facteur change (critère)
        others = {"rand 7 % (même dose)": res["trades_b9_rand7"], **others}
    if len(res["trades_b9_max"]) >= 2:
        print("\n== max (critère idéal) : écarts appariés")
        for k, d in others.items():
            print(f"-- max − {k}")
            for m in ("clean", "linf", "l2", "score"):
                print(f"   {m:6s} {paired(res['trades_b9_max'], d, m)}")

    # règle fixée avant les résultats : meilleure moyenne ; écart < 0,5 → la plus proche de (4,5 ; 4,5)
    full = {"trades_b9_both (4,5 ; 4,5)": ref,
            **{b: d for b, d in res.items() if len(d) == 3 and b != "trades_b9_rand7"}}   # contrôle, hors sélection
    if len(full) > 1:
        sc = {k: mean(v["score"] for v in d.values()) for k, d in full.items()}
        top = max(sc.values())
        close = [k for k in sc if top - sc[k] < 0.5]
        dist = {"trades_b9_both (4,5 ; 4,5)": 0, "trades_both_i3_l3": 1, "trades_both_i6_l6": 1,
                "trades_both_i6_l3": 1, "trades_both_i3_l6": 1, "trades_b9_max": 2}
        pick = min(close, key=lambda k: (dist[k], -sc[k]))
        print(f"\n== règle de sélection : meilleur = {max(sc, key=sc.get)} ({top:.2f}) ; "
              f"à moins de 0,5 : {close} → retenu : {pick}")

    print("\n== contrôles :", "OK" if not problems else "")
    for p in problems:
        print("  !", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
