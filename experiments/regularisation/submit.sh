#!/bin/bash
# Regularisation: does the lean DrugFusion model's over-fitting cost it AUC?
# See experiments/regularisation/README.md.
#
#   bash experiments/regularisation/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary   AdamW path + the highest dropout together, fold 0, 8 epochs   (1 job)
#   main     seven arms, each ONE regulariser changed on df_Z_LEAN_L2
#            (six single changes + one combined), 5 folds                  (7 jobs)
#
# ARMS="reg_drop20 reg_wd1" restricts `main` to the named arms.
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canary (afterok).
# NICE (default 2500) keeps these behind everything else already queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
#
# Every arm is the canonical flags (A3, --no-distance, shared locus encoder, no
# keyed summary norm) on the eleven drugs with the same split and protocol
# (300 epochs / patience 30 / min-epochs 50), so its 50 (fold, drug) cells pair
# with df_Z_LEAN_L2. The flag values below must match ARMS in readout.py.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2500}"
HERE="experiments/regularisation"
SPLIT="outputs/results/splits/heldout_${L}"

[[ -f "$SPLIT/MULTIDRUG.csv" ]] || { echo "missing split file: $SPLIT/MULTIDRUG.csv" >&2; exit 2; }

sub() {                       # sub <walltime> <job-name> <python args...>
  local tlim="$1" name="$2"; shift 2
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  # eleven-drug runs: a shell left over from a 17-drug experiment must not hand
  # its ABR_PHENOTYPE_CSV to these jobs (the token-cache key hashes that path)
  local cmd=(env -u ABR_PHENOTYPE_CSV sbatch -p gpu --gres=gpu:1 --constraint=vram23
             --mem=32G -t "$tlim" --nice="$NICE" "${dep[@]}" --job-name="$name"
             job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

lean() {                      # lean <walltime> <job-name> <run> <extra args...>
  local tlim="$1" name="$2" run="$3"; shift 3
  sub "$tlim" "$name" python -m models.drugfusion.train --drugs all \
    --split-dir "$SPLIT" --out "$HERE/results/$run" --arm A3 --no-distance \
    --locus-encoder shared --summary-norm none --drug-repr genes_dense \
    --device cuda "$@"
}

want() { [[ -z "${ARMS:-}" || " ${ARMS} " == *" $1 "* ]]; }
# Lean took 16.3 s/epoch and 1.94 GPU-hours (428 epochs over five folds). No arm
# changes the cost of an epoch; a regularised arm can train LONGER before
# patience runs out. 8 h covers ~1,750 epochs, i.e. every fold running to the
# 300-epoch ceiling (1,500 epochs = 6.8 h).
T=08:00:00

case "$STAGE" in
canary)
  # One job for the two things no finished DrugFusion run has exercised: the
  # AdamW branch of build_optimizer (weight_decay > 0) and dropout above 0.1.
  lean 01:00:00 "reg_canary_L${L}" "canary_drop30_wd1_L${L}" \
    --dropout 0.3 --drug-dropout 0.3 --weight-decay 1.0 \
    --folds 0 --epochs 8 --min-epochs 2 --patience 4
  ;;
main)
  want reg_drop0      && lean $T "reg_drop0_L${L}"      "reg_drop0_L${L}"      --dropout 0.0
  want reg_drop20     && lean $T "reg_drop20_L${L}"     "reg_drop20_L${L}"     --dropout 0.2
  want reg_drop30     && lean $T "reg_drop30_L${L}"     "reg_drop30_L${L}"     --dropout 0.3
  want reg_ddrop30    && lean $T "reg_ddrop30_L${L}"    "reg_ddrop30_L${L}"    --drug-dropout 0.3
  want reg_wd01       && lean $T "reg_wd01_L${L}"       "reg_wd01_L${L}"       --weight-decay 0.1
  want reg_wd1        && lean $T "reg_wd1_L${L}"        "reg_wd1_L${L}"        --weight-decay 1.0
  want reg_drop20_wd1 && lean $T "reg_drop20_wd1_L${L}" "reg_drop20_wd1_L${L}" \
    --dropout 0.2 --weight-decay 1.0
  true
  ;;
*)
  sed -n '2,16p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
