#!/bin/bash
# Contrôles finaux. Toutes les décisions (configuration, checkpoint soumis) sont déjà prises sur la VALIDATION :
# le test ne sert ici qu'à rapporter les chiffres finaux, une seule fois.
#   mkdir -p logs
#   sbatch --account="$DATALAB_ACCOUNT" --time=08:00:00 scripts/final_eval.sh aa     # checkpoint soumis, AutoAttack complet
#   sbatch --account="$DATALAB_ACCOUNT" --time=02:00:00 scripts/final_eval.sh test   # 15 runs, protocole plateforme, test
#   sbatch --account="$DATALAB_ACCOUNT" --time=01:00:00 scripts/final_eval.sh test_extra   # rand50 et max, 6 runs
#   sbatch --account="$DATALAB_ACCOUNT" --time=00:45:00 scripts/final_eval.sh test_step6   # both et max, seeds 3-4
#   sbatch --account="$DATALAB_ACCOUNT" --time=00:45:00 scripts/final_eval.sh test_cfg <run sans _sN>   # étape 7
# aa   : models/default_model.pth, AutoAttack standard (APGD-CE, APGD-T, FAB-T, Square) en L∞ 0,03 et L2 0,5,
#        d'abord sur la validation 1000-4999 (contrôle du masquage de gradient), puis sur les 10 000 images du test.
# test : APGD-CE réglé comme la plateforme, sur le test, pour les 5 configurations du tableau principal × 3 seeds.
# test_extra : même protocole pour random 50 % et max (× 3 seeds), ajoutés pour la présentation (27/11) ; aucune
#        décision n'en dépend, chaque configuration n'est évaluée qu'une fois sur le test ; ne réécrit pas les autres.
# test_step6 : même protocole pour both et max (β = 9), seeds 3 et 4 (étape 6, scripts/batches/step6_seed{3,4}.txt).
# test_cfg <base> : même protocole pour runs/<base>_s{0,1,2} ; seulement pour la configuration retenue par
#        scripts/collect_grid.py (étape 7), jamais pour comparer plusieurs configurations sur le test.
# Sorties : results/final/*.json (petits fichiers, à commiter) et le détail AutoAttack par attaque dans *_aa_*.log.
#SBATCH --job-name=a3-final
#SBATCH --partition=mesonet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?lancer avec sbatch depuis la racine du dépôt}"
MODE="${1:?usage : sbatch scripts/final_eval.sh aa|test|test_extra|test_step6|test_cfg <base>}"
: "${DATALAB_VENV:=$PWD/.venv}"
: "${DATALAB_DATA:=$PWD/data}"
source "$DATALAB_VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
OUT=results/final
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-?} sur $(hostname) | mode $MODE | commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
sha256sum models/default_model.pth

ev() { srun python -u src/evaluate.py --device cuda --data-dir "$DATALAB_DATA" "$@" < /dev/null || echo "ÉCHEC : $*"; }

case "$MODE" in
  aa)
    echo "===== AutoAttack complet, validation 1000-4999 ($(date +%H:%M))"
    ev --project-dir . --split val --offset 1000 --n 4000 --full-aa --out "$OUT/submitted_val1000-5000_aa.json"
    echo "===== AutoAttack complet, test 10 000 ($(date +%H:%M))"
    ev --project-dir . --split test --n 10000 --full-aa --out "$OUT/submitted_test_aa.json"
    ;;
  test)
    for cfg in pgd_pw60 trades_b9 trades_b9_rand25 trades_b9_rho25 trades_b9_both; do
      for s in 0 1 2; do
        echo "===== test : ${cfg}_s$s ($(date +%H:%M))"
        ev --ckpt-dir "runs/${cfg}_s$s/best" --split test --n 10000 --out "$OUT/test_${cfg}_s$s.json"
      done
    done
    ;;
  test_extra|test_step6|test_cfg)
    if [ "$MODE" = test_extra ]; then CFGS="trades_b9_rand50 trades_b9_max"; SEEDS="0 1 2"
    elif [ "$MODE" = test_cfg ]; then CFGS="${2:?usage : final_eval.sh test_cfg <nom du run sans _sN>}"; SEEDS="0 1 2"
    else CFGS="trades_b9_both trades_b9_max"; SEEDS="3 4"; fi
    for cfg in $CFGS; do
      for s in $SEEDS; do
        f="$OUT/test_${cfg}_s$s.json"
        if [ -e "$f" ]; then echo "déjà évalué, ignoré : $f"; continue; fi
        echo "===== test : ${cfg}_s$s ($(date +%H:%M))"
        ev --ckpt-dir "runs/${cfg}_s$s/best" --split test --n 10000 --out "$f"
      done
    done
    ;;
  *) echo "mode inconnu : $MODE (aa, test, test_extra, test_step6 ou test_cfg)"; exit 1 ;;
esac
echo "fini ($(date +%H:%M))"
