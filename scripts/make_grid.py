"""Génère les fichiers de runs Slurm d'une grille des poids de both : perte CE + β∞·KL(x'∞) + β₂·KL(x'₂).

    python3 scripts/make_grid.py                                   # grille par défaut (étape 7), seeds 0 1 2
    python3 scripts/make_grid.py --binf 4.5 6 7.5 --bl2 4.5 6 7.5 --extra 9:9 --seeds 0 1 2 --per-file 3

Produit le produit cartésien --binf × --bl2 (plus les points --extra β∞:β₂), en RETIRANT les configurations déjà
entraînées : la référence (4,5 ; 4,5) = runs trades_b9_both_s*, et celles de results/step5_grid.csv. Les runs sont
répartis dans scripts/batches/<prefix>_jobNN.txt (--per-file runs par fichier = un job Slurm, tous lancés en même temps
sur des GPU différents). Affiche les commandes sbatch à copier sur Juliet.
Nom des runs : trades_both_i<β∞>_l<β₂>_s<seed>, avec « 4.5 » écrit « 4p5 » (mêmes noms que l'étape 5).
Tous les autres réglages sont ceux de la référence (60 epochs piecewise, lr 0,1, K = 5, ε∞ = 8/255, ε₂ = 0,5).
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_PER_RUN = 33          # both : 30,5 s/epoch × 60 epochs + évaluation APGD sur 4 000 images (A100, Juliet)


def tag(x):
    return f"{x:g}".replace(".", "p")


def run_name(bi, bl, seed):
    return f"trades_both_i{tag(bi)}_l{tag(bl)}_s{seed}"


def already_done():
    """(β∞, β₂) déjà entraînés sur les seeds 0-2 : la référence et la grille de l'étape 5."""
    done = {(4.5, 4.5)}
    path = os.path.join(ROOT, "results", "step5_grid.csv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(line for line in f if not line.startswith("#")):
                if r["variant"] == "both":
                    done.add((float(r["beta_inf"]), float(r["beta_l2"])))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binf", type=float, nargs="+", default=[4.5, 6, 7.5], help="valeurs de β∞")
    ap.add_argument("--bl2", type=float, nargs="+", default=[4.5, 6, 7.5], help="valeurs de β₂")
    ap.add_argument("--extra", nargs="*", default=["9:9"], help="points hors produit cartésien, format β∞:β₂")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--per-file", type=int, default=3, help="runs par fichier (= par job Slurm)")
    ap.add_argument("--prefix", default="step7")
    a = ap.parse_args()

    grid = [(bi, bl) for bi in a.binf for bl in a.bl2]
    grid += [tuple(float(v) for v in e.split(":")) for e in a.extra]
    done = already_done()
    todo = [g for g in dict.fromkeys(grid) if g not in done]
    skipped = [g for g in dict.fromkeys(grid) if g in done]

    runs = [(bi, bl, s) for s in a.seeds for (bi, bl) in todo]
    files = [runs[i:i + a.per_file] for i in range(0, len(runs), a.per_file)]
    hours = MIN_PER_RUN * a.per_file / 60 * 1.3 + 0.25                # marge de 30 % + démarrage
    walltime = f"{int(hours):02d}:{int(hours % 1 * 60):02d}:00"

    header = [
        f"# Étape 7 : grille des poids de both, perte CE + β∞·KL(x'∞) + β₂·KL(x'₂). Mesure sur la validation 1000-4999.",
        f"# Grille β∞ ∈ {a.binf} × β₂ ∈ {a.bl2} + {a.extra} ; déjà entraînés (non relancés) : {sorted(skipped)}.",
        "# Un seul facteur change par rapport à la référence (4,5 ; 4,5) : les poids des deux termes KL.",
        "# Règle fixée AVANT les résultats (scripts/collect_grid.py) : meilleur score moyen val 1000-4999 sur les seeds",
        f"# {a.seeds}, parmi toutes les configurations both ; si l'écart avec la référence est < 0,5 point, on garde la",
        "# référence (checkpoint soumis inchangé). Sinon : test évalué UNE fois sur les 3 seeds de la configuration",
        "# retenue (final_eval.sh test_cfg), et on soumet sa seed de meilleur score de validation.",
    ]
    os.makedirs(os.path.join(ROOT, "scripts", "batches"), exist_ok=True)
    paths = []
    for k, chunk in enumerate(files):
        p = os.path.join("scripts", "batches", f"{a.prefix}_job{k:02d}.txt")
        with open(os.path.join(ROOT, p), "w") as f:
            f.write("\n".join(header) + "\n")
            f.write(f"# {len(chunk)} runs × ~{MIN_PER_RUN} min sur A100 → sbatch --time={walltime}\n")
            for bi, bl, s in chunk:
                f.write(f"--name {run_name(bi, bl, s)} --variant both --beta {bi + bl:g} --beta-inf {bi:g} "
                        f"--beta-l2 {bl:g} --method trades --steps 5 --epochs 60 --schedule piecewise "
                        f"--lr-max 0.1 --seed {s}\n")
        paths.append(p)

    print(f"configurations nouvelles ({len(todo)}) : {todo}")
    print(f"déjà faites, ignorées ({len(skipped)}) : {skipped}")
    print(f"{len(runs)} runs dans {len(paths)} fichiers ; ~{len(runs) * MIN_PER_RUN / 60:.1f} h GPU au total\n")
    print("# sur Juliet, après git pull :")
    print("mkdir -p logs")
    for p in paths:
        print(f'sbatch --account="$DATALAB_ACCOUNT" --time={walltime} scripts/batch_slurm.sh {p}')


if __name__ == "__main__":
    main()
