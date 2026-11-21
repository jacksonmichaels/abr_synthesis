#!/bin/bash
# Re-run the eleven stacked-CNN cells with EVERY drug's promoter windows.
#
#   sbatch --dependency=afterany:<canary> --kill-on-invalid-dep=no -c 1 --mem=4G \
#       -t 00:20:00 --job-name=cnn_fanout_reg job.sbatch \
#       bash models/drugfusion/auto/cnn_fanout_reg.sh <canary_id>
#
# WHY THIS RUN EXISTS
# The finished `cnn19all_L2` runs matched LocusFusion and DrugFusion on the
# split, the folds (val_ids_sha1 identical in all 55 cells), the test set, the
# protocol (300/30/50, batch 128, same lr) and all 19 loci of DNA, protein and
# biophysical input -- but NOT on promoter windows. `modalities/loader.py` gives
# a single-drug run only that drug's WHO regulatory set (1-3 regions), while a
# multi-drug run gets the union over its drugs (17). So each per-drug CNN saw
# 1-3 promoters against LocusFusion's 17.
#
# That handicaps the CNN, so it does not threaten the measured tie
# (DrugFusion vs CNN +0.0018, p = 0.35 over 50 paired cells) -- but it does
# block any claim that DrugFusion BEATS the CNN, which is the comparison a
# reviewer will press hardest. `--regulatory-union` closes it.
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
CANARY_ID="${1:?pass the canary job id}"
RUN=cnn19reg_L2
LOCI="eis embA embB embC ethA ethR fabG1 gid gyrA gyrB inhA katG pncA rpoB rpoC rpsL rrl rrs tlyA"
REST="ISONIAZID RIFAMPICIN ETHAMBUTOL STREPTOMYCIN KANAMYCIN AMIKACIN CAPREOMYCIN LEVOFLOXACIN MOXIFLOXACIN ETHIONAMIDE"

echo "=== cnn_fanout_reg $(date -Is) on $(hostname) ==="
state=$(sacct -n -j "${CANARY_ID}.batch" -o State 2>/dev/null | tr -d ' ' | head -1)
echo "canary ${CANARY_ID} state: ${state:-unknown}"

# Same gate as the first fan-out: a canary that cannot be paired with
# LocusFusion's folds makes all ten cells useless, so check before spending them.
if ! python -m models.drugfusion.auto.verify_cnn "$RUN" PYRAZINAMIDE; then
  echo "[FAILED] canary did not pass the gate -- fanning out nothing."
  echo "Look at outputs/logs/cnn19reg_PZA-${CANARY_ID}.out ."
  exit 1
fi

# The canary must also actually have the extra promoters, or the whole point of
# this run is lost and we would silently reproduce cnn19all_L2.
python - "$RUN" <<'PY' || exit 1
import glob, json, sys
run = sys.argv[1]
f = sorted(glob.glob(f"outputs/results/stacked_cnn/{run}/PYRAZINAMIDE__*.json"))
if not f:
    print("[FAILED] no canary JSON to check promoters in"); raise SystemExit(1)
d = json.load(open(f[0]))
reg = sorted(b.split(":", 1)[1] for b in d["blocks"] if b.startswith("regulatory"))
print(f"canary promoter regions: {len(reg)} -> {reg}")
if len(reg) <= 3:
    print(f"[FAILED] canary still has only {len(reg)} promoter regions; "
          "--regulatory-union did not take effect. Fanning out nothing.")
    raise SystemExit(1)
print(f"[ok] canary carries {len(reg)} promoter regions, not the per-drug 1-3")
PY

ids=()
for d in $REST; do
  out=$(sbatch --parsable -p gpu --gres=gpu:1 --constraint=vram23 --mem=128G \
    -t 16:00:00 --job-name="cnn19reg_${d:0:3}" job.sbatch \
    python -m models.stacked_cnn.train --drugs "$d" --modalities all --loci $LOCI \
      --regulatory-union \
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

if [[ ${#ids[@]} -gt 0 ]]; then
  dep=$(IFS=:; echo "${ids[*]}")
  r=$(sbatch --parsable --dependency="afterany:${dep}" --kill-on-invalid-dep=no \
      -c 4 --mem=48G -t 04:00:00 --job-name=df_refresh job.sbatch \
      bash models/drugfusion/auto/refresh_results.sh 2>&1)
  echo "results refresh queued as $r (after the fan-out)"
fi
echo "=== done $(date -Is) ==="
