"""Étape 9 (relecture du 28/11) : compile les runs de validation (1000-4999) dans results/step9.csv et applique les
règles fixées avant les résultats (scripts/batches/step9_*.txt).

    python3 scripts/collect_step9.py            # depuis la racine du dépôt, là où se trouve runs/ (Juliet)
    A3_RUNS=/chemin/vers/copie python3 scripts/collect_step9.py

9a : rand 25 % avec l'attaque L2 interne plafonnée à ‖δ‖∞ ≤ 8/255 (trades_b9_rand25_cap8_s0-2) : gain sur linf et part
     conservée du gain de rand 25 %, écarts appariés par seed (IC de Student, t = 4,303).
9b : max et rand 7 %, seeds 3 à 7, ajoutées aux seeds 0-2 de results/step5_grid.csv : max − rand 7 % sur 8 seeds
     appariées (t = 2,365) ; tranché si l'IC exclut 0.
Contrôles et colonnes : ceux de scripts/collect_step8.py.

LECTURE FIXÉE AVANT LES RÉSULTATS (28/11, jobs 152878-152890 en attente, aucun résultat vu) :
9a  r = gain de cap8 sur linf / gain de rand 25 % sur linf (moyennes appariées, 3 seeds).
    - « soutient » le mécanisme (pixels au-delà de 8/255 nécessaires) si r ≤ 0,5 ET l'IC de cap8 − rand25 est < 0 ;
    - « réfute » si r ≥ 0,8 ET l'IC de cap8 − rand25 contient 0 ;
    - sinon « non tranché » : on rapporte les chiffres et on retire du rapport toute affirmation sur le mécanisme.
    Dans tous les cas, on rapporte la KL moyenne atteinte par l'attaque d'entraînement (kl_adv, log.csv) de cap8 et de
    rand 25 % : elle mesure de combien le plafond affaiblit l'attaque (confondant), et le rapport écrit « supports »,
    jamais « establishes ».
9b  IC apparié à 95 % de max − rand 7 % sur 8 seeds (t = 2,365) :
    - borne basse > 0  → « établi » : le choix oracle des images ajoute m [lo, hi] points à part égale ;
    - IC contient 0    → « borné » : l'effet est inférieur à hi points (on ne dit pas « nul ») ;
    - borne haute < 0  → max fait moins bien que rand 7 % à part égale.
    Seules ces deux configurations passent à 8 seeds ; les seeds 3-7 ont été ajoutées après avoir vu les seeds 0-2.
"""
import csv
import os
import sys
from statistics import mean, stdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_step8 import FIELDS, ROOT, load_csv, one_run  # noqa: E402

T95 = {2: 4.303, 7: 2.365}
NEW = {"trades_b9_rand25_cap8": ([0, 1, 2], dict(variant="rand", p=0.25, l2_box=8 / 255)),
       "trades_b9_max": ([3, 4, 5, 6, 7], dict(variant="max")),
       "trades_b9_rand7": ([3, 4, 5, 6, 7], dict(variant="rand", p=0.07))}


def paired(a, b, m="score"):
    seeds = sorted(set(a) & set(b))
    d = [float(a[s][m]) - float(b[s][m]) for s in seeds]
    h = T95[len(d) - 1] * stdev(d) / len(d) ** 0.5
    return mean(d), mean(d) - h, mean(d) + h, d


def fmt(name, res):
    m, lo, hi, d = res
    return f"{name}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] ({len(d)} seeds : {' / '.join(f'{x:+.2f}' for x in d)})"


def main():
    rows, problems, got = [], [], {}
    for base, (seeds, want) in NEW.items():
        got[base] = {}
        for s in seeds:
            res, cfg = one_run(f"{base}_s{s}")
            if res is None:
                print(f"absent : {base}_s{s}")
                continue
            row, pb = res
            problems += pb
            problems += [f"{base}_s{s}: {k} = {cfg.get(k)} (attendu {v})" for k, v in want.items()
                         if (abs(cfg.get(k, 0) - v) > 1e-9 if isinstance(v, float) else cfg.get(k) != v)]
            row["l2_box"] = round(cfg.get("l2_box", 0) * 255, 3)
            rows.append(row)
            got[base][s] = row
    out = os.path.join(ROOT, "results", "step9.csv")
    with open(out, "w", newline="") as f:
        f.write("# Étape 9 : rand 25 % avec attaque L2 interne plafonnée à 8/255 (9a) ; max et rand 7 %, seeds 3-7 (9b) ; "
                "β = 9, 60 epochs piecewise, K = 5, APGD-CE sur val[1000:5000] du checkpoint best/ ; précisions en % ; "
                "l2_box en /255\n")
        w = csv.DictWriter(f, fieldnames=FIELDS + ["l2_box"])
        w.writeheader()
        w.writerows(rows)
    print("écrit :", out, f"({len(rows)} runs)")

    S1, S2, S5 = load_csv("step1_beta.csv"), load_csv("step2_norms.csv"), load_csv("step5_grid.csv")
    by = lambda rr, **kw: {int(r["seed"]): r for r in rr if all(str(r[k]) == v for k, v in kw.items())}  # noqa: E731
    linf, rand25 = by(S1, method="trades", beta="9"), by(S2, variant="rand", p="0.25")
    cap = got["trades_b9_rand25_cap8"]
    if len(cap) == 3:
        print("== 9a : rand 25 % plafonné à 8/255 (3 seeds)")
        for m in ("clean", "linf", "l2", "score"):
            print(f"   {m:5s} {mean(float(cap[s][m]) for s in cap):.2f} ± {stdev(float(cap[s][m]) for s in cap):.2f}")
        for m in ("score", "linf", "l2"):
            print("  ", fmt(f"cap8 − linf   [{m}]", paired(cap, linf, m)))
            print("  ", fmt(f"cap8 − rand25 [{m}]", paired(cap, rand25, m)))
        g_cap, g_rand = paired(cap, linf)[0], paired(rand25, linf)[0]
        r = g_cap / g_rand
        _, lo, hi, _ = paired(cap, rand25)
        verdict = ("soutient" if r <= 0.5 and hi < 0 else "réfute" if r >= 0.8 and lo <= 0 <= hi else "non tranché")
        print(f"   part conservée du gain de rand 25 % : {g_cap:.2f} / {g_rand:.2f} = {r:.0%} → LECTURE : {verdict}")
        kl = {}
        for name, base in (("cap8", "trades_b9_rand25_cap8"), ("rand25", "trades_b9_rand25")):
            v = []
            for s in range(3):
                f = os.path.join(os.environ.get("A3_RUNS", os.path.join(ROOT, "runs")), f"{base}_s{s}", "log.csv")
                if os.path.exists(f):
                    v += [float(r_["kl_adv"]) for r_ in csv.DictReader(open(f)) if r_.get("kl_adv")]
            kl[name] = mean(v) if v else None
        print(f"   KL moyenne de l'attaque d'entraînement (toutes epochs, 3 seeds) : {kl}")
    mx = {**by(S5, variant="max"), **got["trades_b9_max"]}
    r7 = {**by(S5, variant="rand"), **got["trades_b9_rand7"]}
    if len(mx) == 8 and len(r7) == 8:
        print("== 9b : max − rand 7 %, 8 seeds appariées")
        for m in ("score", "linf", "l2"):
            res = paired(mx, r7, m)
            print("  ", fmt(f"max − rand7 [{m}]", res))
        m_, lo, hi, _ = paired(mx, r7)
        print("   LECTURE :", f"établi, {m_:+.2f} [{lo:+.2f}, {hi:+.2f}]" if lo > 0 else
              f"max < rand 7 %, {m_:+.2f} [{lo:+.2f}, {hi:+.2f}]" if hi < 0 else f"borné, effet < {hi:.2f} point")
        for name, d in (("max", mx), ("rand7", r7)):
            v = [float(d[s]["score"]) for s in range(8)]
            print(f"   {name}: score {mean(v):.2f} ± {stdev(v):.2f} (8 seeds)")
    else:
        print(f"9b incomplet : max {len(mx)}/8, rand 7 % {len(r7)}/8")
    print("PROBLÈMES :" if problems else "contrôles : OK", *problems, sep="\n  ")


if __name__ == "__main__":
    main()
