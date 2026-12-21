"""Étape 7 : compile TOUTE la grille des poids de both (β∞ ; β₂) et applique la règle de sélection.

    python3 scripts/collect_grid.py                 # depuis la racine du dépôt, là où se trouve runs/ (Juliet)
    python3 scripts/collect_grid.py --seeds 0 1 2   # seeds prises en compte (les mêmes pour toutes les configurations)

Lit tous les runs/trades_both_i*_l*_s<seed> (étapes 5 et 7) et la référence runs/trades_b9_both_s<seed> (4,5 ; 4,5) :
config.json, log.csv et eval_best_val1000-5000.json (écrit par scripts/batch_slurm.sh).
Écrit results/step7_grid.csv et affiche :
  - la carte du score moyen (lignes β∞, colonnes β₂), puis propre / L∞ / L2 ;
  - les écarts appariés par seed contre la référence, avec IC 95 % de Student ;
  - la configuration retenue par la règle fixée avant les résultats (voir scripts/make_grid.py), et la seed à soumettre.
Contrôles : comme collect_step5.py (4 000 images, budgets, PGD-20 ≥ APGD, ≤ 5 % à ε∞ = 0,3, epochs complètes,
poids de config.json conformes au nom). Bibliothèque standard uniquement.
"""
import argparse
import csv
import json
import os
import re
import sys
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("A3_RUNS", os.path.join(ROOT, "runs"))        # A3_RUNS / A3_OUT : tests seulement
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
REF = (4.5, 4.5)
MARGIN = 0.5                                  # écart minimal pour quitter la référence
PAT = re.compile(r"^trades_both_i([0-9p]+)_l([0-9p]+)_s(\d+)$")
FIELDS = ["run", "beta_inf", "beta_l2", "seed", "clean", "linf", "l2", "score", "best_epoch", "time_s_per_epoch"]
METRICS = ("clean", "linf", "l2", "score")
problems = []


def num(t):
    return float(t.replace("p", "."))


def find_runs(seeds):
    """{(β∞, β₂): {seed: nom du run}} pour les runs dont l'évaluation existe."""
    out = {}
    for name in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        m = PAT.match(name)
        if m:
            key, s = (num(m.group(1)), num(m.group(2))), int(m.group(3))
        elif re.fullmatch(r"trades_b9_both_s\d+", name):
            key, s = REF, int(name.rsplit("_s", 1)[1])
        else:
            continue
        if s not in seeds:
            continue
        if not os.path.exists(os.path.join(RUNS, name, "eval_best_val1000-5000.json")):
            problems.append(f"{name}: évaluation absente (run pas fini ou en échec ?)")
            continue
        out.setdefault(key, {})[s] = name
    return out


def load_run(name, key):
    d = os.path.join(RUNS, name)
    cfg = json.load(open(os.path.join(d, "config.json")))
    ev = json.load(open(os.path.join(d, "eval_best_val1000-5000.json")))
    log = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    bi = cfg["beta_inf"] if cfg.get("beta_inf") is not None else cfg["beta"] / 2
    bl = cfg["beta_l2"] if cfg.get("beta_l2") is not None else cfg["beta"] / 2
    if cfg["variant"] != "both" or (bi, bl) != key:
        problems.append(f"{name}: config.json dit {cfg['variant']} ({bi} ; {bl}), le nom dit both {key}")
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
    return {
        "run": name, "beta_inf": key[0], "beta_l2": key[1], "seed": cfg["seed"],
        "clean": round(100 * ev["clean"], 2), "linf": round(100 * ev["apgd_Linf"], 2),
        "l2": round(100 * ev["apgd_L2"], 2), "score": round(ev["score"], 2),
        "best_epoch": scores.index(max(scores)) + 1,
        "time_s_per_epoch": round(mean(float(r["time_s"]) for r in log), 1),
    }


def paired(a, b, m):
    dd = [a[s][m] - b[s][m] for s in sorted(a) if s in b]
    if len(dd) < 2:
        return "(moins de 2 seeds communes)"
    h = T975[len(dd) - 1] * stdev(dd) / len(dd) ** 0.5
    return f"{mean(dd):+5.2f} [{mean(dd) - h:+5.2f} ; {mean(dd) + h:+5.2f}]  ({' / '.join(f'{x:+.2f}' for x in dd)})"


def heatmap(res, m, binf, bl2, n_full):
    print(f"\n-- {m} (moyenne sur les seeds ; * = seeds incomplètes)")
    print("β∞ \\ β₂ " + "".join(f"{b:>9g}" for b in bl2))
    for bi in binf:
        cells = []
        for bl in bl2:
            d = res.get((bi, bl))
            cells.append(f"{'':>9s}" if not d else
                         f"{mean(v[m] for v in d.values()):8.2f}{'' if len(d) == n_full else '*'}")
        print(f"{bi:>8g} " + "".join(f"{c:>9s}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    found = find_runs(set(a.seeds))
    rows, res = [], {}
    for key in sorted(found):
        for s, name in sorted(found[key].items()):
            r = load_run(name, key)
            rows.append(r)
            res.setdefault(key, {})[s] = {m: float(r[m]) for m in METRICS}

    out = os.environ.get("A3_OUT", os.path.join(ROOT, "results", "step7_grid.csv"))
    with open(out, "w", newline="") as f:
        f.write("# Étape 7 : grille complète des poids de both (β∞ ; β₂), 60 epochs piecewise, K = 5, APGD-CE sur "
                "val[1000:5000] du checkpoint best/ (PGD-10 sur val[0:1000]) ; précisions en %\n")
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("écrit :", out, f"({len(rows)} runs)")
    if REF not in res:
        print("référence trades_b9_both_s* introuvable dans", RUNS)
        return 1

    n_full = len(a.seeds)
    binf = sorted({k[0] for k in res})
    bl2 = sorted({k[1] for k in res})
    print(f"\n== carte de la grille, validation 1000-4999, seeds {a.seeds}")
    for m in METRICS:
        heatmap(res, m, binf, bl2, n_full)

    print("\n== écart apparié contre la référence (4,5 ; 4,5), IC 95 % de Student")
    for key in sorted(res):
        if key == REF:
            continue
        d = res[key]
        print(f"-- ({key[0]:g} ; {key[1]:g})  total {key[0] + key[1]:g}, part L2 du poids "
              f"{key[1] / (key[0] + key[1]):.2f}, {len(d)} seeds")
        for m in METRICS:
            print(f"   {m:6s} {paired(d, res[REF], m)}")

    # règle fixée avant les résultats : meilleure moyenne (seeds complètes) ; écart < 0,5 avec la référence → référence
    full = {k: d for k, d in res.items() if len(d) == n_full}
    sc = {k: mean(v["score"] for v in d.values()) for k, d in full.items()}
    if REF in sc and len(sc) > 1:
        best = max(sc, key=sc.get)
        gap = sc[best] - sc[REF]
        pick = best if gap >= MARGIN else REF
        print(f"\n== règle de sélection : meilleur = ({best[0]:g} ; {best[1]:g}) {sc[best]:.2f}, "
              f"référence {sc[REF]:.2f}, écart {gap:+.2f} (seuil {MARGIN})")
        print("   classement : " + ", ".join(f"({k[0]:g};{k[1]:g}) {v:.2f}"
                                           for k, v in sorted(sc.items(), key=lambda kv: -kv[1])[:6]))
        if pick == REF:
            print("   → retenu : la référence (4,5 ; 4,5). Checkpoint soumis inchangé, test non rouvert.")
        else:
            s_best = max(full[pick], key=lambda s: full[pick][s]["score"])
            base = found[pick][s_best].rsplit("_s", 1)[0]
            print(f"   → retenu : ({pick[0]:g} ; {pick[1]:g}) = {base}. Seed à soumettre (meilleure validation) : "
                  f"{s_best} ({full[pick][s_best]['score']:.2f}).")
            print(f"   test, une seule fois : sbatch --account=\"$DATALAB_ACCOUNT\" --time=00:45:00 "
                  f"scripts/final_eval.sh test_cfg {base}")
    incomplete = [k for k, d in res.items() if len(d) < n_full]
    if incomplete:
        print(f"\n   hors règle (seeds incomplètes) : {sorted(incomplete)}")

    print("\n== contrôles :", "OK" if not problems else "")
    for p in problems:
        print("  !", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
