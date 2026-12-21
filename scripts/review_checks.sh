#!/bin/bash
# Contrôles demandés par la relecture du rapport (points M4 et M6). Aucune décision n'en dépend : le test ne sert
# ici qu'à rapporter des chiffres, comme dans scripts/final_eval.sh.
#   mkdir -p logs
#   sbatch --account="$DATALAB_ACCOUNT" --time=02:30:00 scripts/review_checks.sh aa trades_b9_s1          # M4
#   sbatch --account="$DATALAB_ACCOUNT" --time=02:30:00 scripts/review_checks.sh aa trades_b9_rand25_s1   # M4
#   sbatch --account="$DATALAB_ACCOUNT" --time=01:00:00 scripts/review_checks.sh rho                      # M6
#   sbatch --account="$DATALAB_ACCOUNT" --time=00:45:00 scripts/review_checks.sh mech                     # mécanisme
# Relecture du 27/11 (étape 8, évaluation seule, aucune décision n'en dépend) :
#   sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh mech_boxes               # P3
#   sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh checks                   # P7, P8
#   for c in trades_b9 trades_b9_rand25 trades_b9_rand50 trades_b9_both; do
#     sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh aa1k $c; done          # AA 3 seeds
# aa <run> : AutoAttack standard (APGD-CE, APGD-T, FAB-T, Square), L∞ 0,03 et L2 0,5, sur les 10 000 images du test,
#            pour runs/<run>/best (seed 1, apparié au checkpoint soumis trades_b9_both_s1).
#            Sortie : results/final/test_<run>_aa.json et le détail par attaque dans *_aa_*.log.
# rho      : src/analyse_rho_trades.py sur la validation 0-4999 (ρ propre et en point aléatoire, vérité CE et KL),
#            pour le checkpoint PGD-AT de l'analyse d'origine et trois checkpoints TRADES. Sortie : results/rho_trades.csv.
# mech     : src/analyse_mechanism.py sur la validation B (1000-4999), linf contre rand 25 %, seeds 0-2 : perturbations
#            APGD-L2 « réparées » par rand 25 % et PGD-50 L2 avec/sans ‖δ‖∞ ≤ 8/255. Sortie : results/mechanism.csv.
# mech_boxes : idem avec les plafonds ‖δ‖∞ ≤ 8, 16, 32 et 64/255 (dose-réponse ; médiane de ‖δ‖∞ sans plafond ≈ 34/255). Sortie : results/mechanism_boxes.csv.
# checks   : FGSM, PGD-20, PGD-50 à ε∞ = 0,3 et à ε₂ = 5 (sans APGD, déjà fait) sur la validation 1000-4999, pour les
#            27 checkpoints des tableaux (9 configurations × 3 seeds). Sortie : results/checks/<run>.json.
# aa1k <cfg> : AutoAttack standard sur les 1 000 premières images du test, seeds 0, 1, 2 de runs/<cfg>_sN/best
#            (la seed 1 est aussi évaluée sur 10 000 images, mode aa). Sortie : results/final/test1k_<cfg>_sN_aa.json.
#SBATCH --job-name=a3-review
#SBATCH --partition=mesonet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?lancer avec sbatch depuis la racine du dépôt}"
MODE="${1:?usage : sbatch scripts/review_checks.sh aa <run> | rho | mech | mech_boxes | checks | aa1k <cfg>}"
: "${DATALAB_VENV:=$PWD/.venv}"
: "${DATALAB_DATA:=$PWD/data}"
source "$DATALAB_VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-?} sur $(hostname) | mode $MODE ${2:-} | commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

case "$MODE" in
  aa)
    RUN="${2:?usage : sbatch scripts/review_checks.sh aa <run>}"
    test -f "runs/$RUN/best/models/default_model.pth" || { echo "checkpoint absent : runs/$RUN/best"; exit 1; }
    mkdir -p results/final
    srun python -u src/evaluate.py --device cuda --data-dir "$DATALAB_DATA" --ckpt-dir "runs/$RUN/best" \
      --split test --n 10000 --full-aa --out "results/final/test_${RUN}_aa.json" < /dev/null
    ;;
  rho)
    srun python -u src/analyse_rho_trades.py --device cuda --data-dir "$DATALAB_DATA" --n 5000 \
      --ckpt-dirs runs/relu_k5/epochs/ep15 runs/trades_b9_s1/best runs/trades_b9_rho25_s1/best runs/trades_b9_both_s1/best \
      --out results/rho_trades.csv < /dev/null
    ;;
  mech)
    for s in 0 1 2; do for r in trades_b9_s$s trades_b9_rand25_s$s; do
      test -f "runs/$r/best/models/default_model.pth" || { echo "checkpoint absent : runs/$r/best"; exit 1; }
    done; done
    srun python -u src/analyse_mechanism.py --device cuda --data-dir "$DATALAB_DATA" --seeds 0 1 2 \
      --out results/mechanism.csv < /dev/null
    ;;
  mech_boxes)
    for s in 0 1 2; do for r in trades_b9_s$s trades_b9_rand25_s$s; do
      test -f "runs/$r/best/models/default_model.pth" || { echo "checkpoint absent : runs/$r/best"; exit 1; }
    done; done
    srun python -u src/analyse_mechanism.py --device cuda --data-dir "$DATALAB_DATA" --seeds 0 1 2 --boxes 8 16 32 64 \
      --out results/mechanism_boxes.csv < /dev/null
    ;;
  checks)
    mkdir -p results/checks
    for cfg in pgd_pw60 trades_b9 trades_b9_l2 trades_b9_rand25 trades_b9_rho25 trades_b9_rand50 trades_b9_rho50 \
               trades_b9_both trades_b9_max; do
      for s in 0 1 2; do
        r="${cfg}_s$s"
        test -f "runs/$r/best/models/default_model.pth" || { echo "checkpoint absent : runs/$r/best"; continue; }
        echo "===== contrôles : $r ($(date +%H:%M))"
        srun python -u src/evaluate.py --device cuda --data-dir "$DATALAB_DATA" --ckpt-dir "runs/$r/best" \
          --split val --offset 1000 --n 4000 --no-apgd --out "results/checks/$r.json" < /dev/null || echo "ÉCHEC : $r"
      done
    done
    ;;
  aa1k)
    CFG="${2:?usage : sbatch scripts/review_checks.sh aa1k <cfg sans _sN>}"
    mkdir -p results/final
    for s in 0 1 2; do
      r="${CFG}_s$s"
      test -f "runs/$r/best/models/default_model.pth" || { echo "checkpoint absent : runs/$r/best"; continue; }
      echo "===== AutoAttack, test 0-999 : $r ($(date +%H:%M))"
      srun python -u src/evaluate.py --device cuda --data-dir "$DATALAB_DATA" --ckpt-dir "runs/$r/best" \
        --split test --n 1000 --full-aa --out "results/final/test1k_${r}_aa.json" < /dev/null || echo "ÉCHEC : $r"
    done
    ;;
  *) echo "mode inconnu : $MODE (aa, rho, mech, mech_boxes, checks ou aa1k)"; exit 1 ;;
esac
echo "fini ($(date +%H:%M))"
