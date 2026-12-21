#!/bin/bash
# Génère les fichiers de runs de l'étape 2, une fois β* choisi sur la VALIDATION à l'étape 1.
#   bash scripts/batches/make_step2.sh 3        → step2_seed{0,1,2}.txt et step2_opt.txt
# Hypothèses : T5 (both contre linf), T6 (rho contre rand à p égal), T7 (coût de rho contre both),
# T8 (courbe du score en p : linf = p 0 [étape 1], rho/rand à 0,25 et 0,5, l2 = p 1), T9 en option (rho_thr, max).
set -euo pipefail
B="${1:?usage : make_step2.sh <beta*>}"
D="$(dirname "$0")"
C="--method trades --beta $B --steps 5 --epochs 60 --schedule piecewise --lr-max 0.1"
for s in 0 1 2; do
  {
    echo "# Étape 2 (seed $s), β* = $B : environ 7 unités de TRADES, soit ~2 h 45 sur A100 → sbatch --time=04:00:00"
    for p in 25 50; do
      echo "--name trades_b${B}_rho${p}_s$s --variant rho --p 0.$p $C --seed $s"
      echo "--name trades_b${B}_rand${p}_s$s --variant rand --p 0.$p $C --seed $s"
    done
    echo "--name trades_b${B}_both_s$s --variant both $C --seed $s"
    echo "--name trades_b${B}_l2_s$s --variant l2 $C --seed $s"
  } > "$D/step2_seed$s.txt"
done
{
  echo "# Étape 2 bis (optionnel, seed 0), β* = $B : T9, le seuil théorique (C) contre la pire norme exacte (B) → --time=01:30:00"
  echo "--name trades_b${B}_rhothr_s0 --variant rho_thr $C --seed 0"
  echo "--name trades_b${B}_max_s0 --variant max $C --seed 0"
} > "$D/step2_opt.txt"
echo "écrit : $D/step2_seed{0,1,2}.txt et $D/step2_opt.txt"
