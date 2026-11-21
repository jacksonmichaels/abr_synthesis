#!/bin/bash
# Capacity: where could the canonical DrugFusion model use more parameters?
# See experiments/capacity/README.md.
#
#   bash experiments/capacity/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary   the widest arm (d_model 256), fold 0, 8 epochs: fits and its cost  (1 job)
#   main     six arms, each ONE widening or deepening of df_Z_LEAN_L2, 5 folds  (6 jobs)
#
# ARMS="cap_enc4 cap_wide256" restricts `main` to the named arms.
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canary (afterok).
# NICE (default 3000) keeps these behind everything else already queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
#
# Every arm is the canonical flags (A3, --no-distance, shared locus encoder, no
# keyed summary norm) on the eleven drugs with the same split and protocol, so
# its 50 (fold, drug) cells pair with df_Z_LEAN_L2. The flag values below must
# match ARMS in readout.py, which is what param_table.py counts.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-3000}"
HERE="experiments/capacity"
SPLIT="outputs/results/splits/heldout_${L}"

[[ -f "$SPLIT/MULTIDRUG.csv" ]] || { echo "missing split file: $SPLIT/MULTIDRUG.csv" >&2; exit 2; }

sub() {                       # sub <walltime> <job-name> <python args...>
  local tlim="$1" name="$2"; shift 2
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem=32G -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

lean() {                      # lean <walltime> <job-name> <run> <extra args...>
  local tlim="$1" name="$2" run="$3"; shift 3
  sub "$tlim" "$name" python -m models.drugfusion.train --drugs all \
    --split-dir "$SPLIT" --out "$HERE/results/$run" --arm A3 --no-distance \
    --locus-encoder shared --summary-norm none --drug-repr genes_dense \
    --device cuda "$@"
}

WIDE=(--d-model 256 --enc-dim-ff 512 --fusion-dim-ff 512 --hidden 512)
want() { [[ -z "${ARMS:-}" || " ${ARMS} " == *" $1 "* ]]; }

case "$STAGE" in
canary)
  # The lean model takes 16 s/epoch and ~2 GPU-hours for five folds. Doubling
  # every width is the only arm that could change that by much, so it is the
  # one whose memory and seconds per epoch are measured before the rest go.
  lean 01:00:00 "cap_canary_L${L}" "canary_wide256_L${L}" "${WIDE[@]}" \
    --folds 0 --epochs 8 --min-epochs 2 --patience 4
  ;;
main)
  # Walltime: lean used 1.9 h. 6 h covers a 3x slower epoch; the 4x-parameter
  # arm gets 12 h.
  want cap_drug256 && lean 06:00:00 "cap_drug256_L${L}" "cap_drug256_L${L}" --drug-d 256
  want cap_enc4    && lean 06:00:00 "cap_enc4_L${L}"    "cap_enc4_L${L}"    --enc-layers 4
  want cap_ff512   && lean 06:00:00 "cap_ff512_L${L}"   "cap_ff512_L${L}" \
    --enc-dim-ff 512 --fusion-dim-ff 512
  want cap_fuse4   && lean 06:00:00 "cap_fuse4_L${L}"   "cap_fuse4_L${L}"   --fusion-layers 4
  want cap_head512 && lean 06:00:00 "cap_head512_L${L}" "cap_head512_L${L}" --hidden 512
  want cap_wide256 && lean 12:00:00 "cap_wide256_L${L}" "cap_wide256_L${L}" "${WIDE[@]}"
  true
  ;;
*)
  sed -n '2,15p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
