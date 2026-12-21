#!/bin/bash
# Entraînement sur Juliet (MesoNET), puis évaluation APGD-CE du meilleur checkpoint sur la VALIDATION.
# Tous les arguments sont transmis à src/train.py. Exemple (depuis la racine du dépôt) :
#   mkdir -p logs
#   sbatch --account="$DATALAB_ACCOUNT" scripts/train_slurm.sh --name relu_k5 --norm linf --steps 5 --epochs 15 --save-every 1
# Durée demandée : 3 h par défaut ; à ajuster d'après le time_s mesuré (ex. sbatch --time=01:30:00 ...).
#SBATCH --job-name=a3-train
#SBATCH --partition=mesonet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?lancer avec sbatch depuis la racine du dépôt}"
: "${DATALAB_VENV:=$PWD/.venv}"
: "${DATALAB_DATA:=$PWD/data}"
source "$DATALAB_VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

# Nom du run (pour retrouver le dossier runs/<name>/ et y écrire l'évaluation)
NAME=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [[ "${args[$i]}" == "--name" ]] && NAME="${args[$((i + 1))]}"
done
: "${NAME:?il faut passer --name <nom_du_run>}"

echo "job ${SLURM_JOB_ID:-?} sur $(hostname) | run $NAME | commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| GPU", torch.cuda.get_device_name(0))'

# 1. Entraînement (les options passées à sbatch viennent après, donc elles l'emportent)
srun python -u src/train.py --device cuda --data "$DATALAB_DATA" --workers "${SLURM_CPUS_PER_TASK:-4}" "$@"

# 2. Évaluation du meilleur checkpoint, comme la plateforme, sur 1 000 images de VALIDATION
if python -c "import autoattack" 2>/dev/null; then
  srun python -u src/evaluate.py --ckpt-dir "runs/$NAME/best" --split val --n 1000 --device cuda \
    --data-dir "$DATALAB_DATA" --out "runs/$NAME/eval_best_val.json"
else
  echo "AutoAttack absent : évaluation sautée (pip install -r requirements-a3.txt)"
fi
echo "fini : runs/$NAME/"
