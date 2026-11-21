#!/bin/bash
# Gate the stacked-CNN canary, then fan out the remaining 10 drugs.
#
# Submitted with a SLURM dependency on the canary, so it needs no watcher
# process and survives the terminal being closed:
#
#   sbatch --dependency=afterany:<canary> -c 1 --mem=4G -t 00:20:00 \
#       --job-name=cnn_fanout job.sbatch bash models/drugfusion/auto/cnn_fanout.sh <canary_id>
#
# It verifies the canary paired with LocusFusion's folds before spending ten
# GPU jobs, and submits a results refresh that depends on them.
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
CANARY_ID="${1:?pass the canary job id}"
RUN=cnn19all_L2
LOCI="eis embA embB embC ethA ethR fabG1 gid gyrA gyrB inhA katG pncA rpoB rpoC rpsL rrl rrs tlyA"
REST="ISONIAZID RIFAMPICIN ETHAMBUTOL STREPTOMYCIN KANAMYCIN AMIKACIN CAPREOMYCIN LEVOFLOXACIN MOXIFLOXACIN ETHIONAMIDE"

echo "=== cnn_fanout $(date -Is) on $(hostname) ==="
state=$(sacct -n -j "${CANARY_ID}.batch" -o State 2>/dev/null | tr -d ' ' | head -1)
echo "canary ${CANARY_ID} state: ${state:-unknown}"

if ! python -m models.drugfusion.auto.verify_cnn "$RUN" PYRAZINAMIDE; then
  echo "[FAILED] canary did not pass the gate -- fanning out nothing."
  echo "Look at outputs/logs/cnn19all_L2_PZA-${CANARY_ID}.out ."
  echo "If it was killed for memory, raise --mem above 128G and resubmit the canary."
  exit 1
fi

ids=()
for d in $REST; do
  out=$(sbatch --parsable -p gpu --gres=gpu:1 --constraint=vram23 --mem=128G \
    -t 16:00:00 --job-name="cnn19all_${d:0:3}" job.sbatch \
    python -m models.stacked_cnn.train --drugs "$d" --modalities all --loci $LOCI \
      --split-dir outputs/results/splits/heldout_2_match \
      --epochs 300 --patience 30 --min-epochs 50 --device cuda \
      --run-name "stacked_cnn/${RUN}" 2>&1)
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[FAILED] sbatch for $d: $out"
    continue
  fi
  echo "submitted $d -> $out"
  ids+=("$out")
done

echo "submitted ${#ids[@]} of 10 CNN drugs"

# one results refresh after the whole fan-out, however each job ends
if [[ ${#ids[@]} -gt 0 ]]; then
  dep=$(IFS=:; echo "${ids[*]}")
  r=$(sbatch --parsable --dependency="afterany:${dep}" --kill-on-invalid-dep=no \
      -c 4 --mem=48G -t 04:00:00 --job-name=df_refresh job.sbatch \
      bash models/drugfusion/auto/refresh_results.sh 2>&1)
  echo "results refresh queued as $r (after the fan-out)"
fi
echo "=== done $(date -Is) ==="
