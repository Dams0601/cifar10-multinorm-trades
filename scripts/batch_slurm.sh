#!/bin/bash
# Enchaîne plusieurs runs dans UN SEUL job Slurm (on ne paie la file d'attente qu'une fois).
# Fichier de runs : une ligne = les arguments de src/train.py ; « @eval <dossier> » = évaluation seule ;
# lignes vides et commentaires (#) ignorés. Après chaque entraînement : APGD sur runs/<name>/best, mesuré sur
# les images de validation 1000 à 4999 (celles qui n'ont PAS servi à choisir best/, qui utilise 0 à 999).
#   mkdir -p logs
#   sbatch --account="$DATALAB_ACCOUNT" --time=03:00:00 scripts/batch_slurm.sh scripts/batches/step1_seed0.txt
# Un fichier par seed, soumis en même temps : les jobs tournent en parallèle sur plusieurs GPU.
#SBATCH --job-name=a3-batch
#SBATCH --partition=mesonet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail                       # pas de -e : un run qui échoue ne doit pas arrêter les suivants
cd "${SLURM_SUBMIT_DIR:?lancer avec sbatch depuis la racine du dépôt}"
RUNS="${1:?usage : sbatch scripts/batch_slurm.sh <fichier_de_runs>}"
[[ -f "$RUNS" ]] || { echo "fichier de runs introuvable : $RUNS (git pull fait ?)" >&2; exit 1; }
: "${DATALAB_VENV:=$PWD/.venv}"
: "${DATALAB_DATA:=$PWD/data}"
source "$DATALAB_VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID:-?} sur $(hostname) | fichier $RUNS | commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| GPU", torch.cuda.get_device_name(0))'

evaluate() {   # $1 = dossier contenant models/default_model.pth
  srun python -u src/evaluate.py --ckpt-dir "$1" --split val --offset 1000 --n 4000 --device cuda \
    --data-dir "$DATALAB_DATA" --out "$1/../eval_$(basename "$1")_val1000-5000.json" < /dev/null \
    || echo "ÉCHEC évaluation : $1"
}

# Lecture sur le descripteur 3 : srun lit l'entrée standard et avalerait sinon le reste du fichier.
while IFS= read -r -u 3 line; do
  line="${line%%#*}"
  read -r -a args <<< "$line"
  (( ${#args[@]} )) || continue
  if [[ "${args[0]}" == "@eval" ]]; then
    echo "===== évaluation seule : ${args[1]} ($(date +%H:%M))"
    evaluate "${args[1]}"
    continue
  fi
  NAME=""
  for ((i = 0; i < ${#args[@]}; i++)); do
    [[ "${args[$i]}" == "--name" ]] && NAME="${args[$((i + 1))]}"
  done
  [[ -n "$NAME" ]] || { echo "ligne sans --name, ignorée : $line"; continue; }
  echo "===== run $NAME ($(date +%H:%M)) : ${args[*]}"
  if srun python -u src/train.py --device cuda --data "$DATALAB_DATA" --workers "${SLURM_CPUS_PER_TASK:-4}" \
       "${args[@]}" < /dev/null; then
    evaluate "runs/$NAME/best"
  else
    echo "ÉCHEC entraînement : $NAME"
  fi
done 3< "$RUNS"
echo "fini ($(date +%H:%M))"
