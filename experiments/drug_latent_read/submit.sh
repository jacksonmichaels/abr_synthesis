#!/bin/bash
# The drug-latent read, lineage 2. See experiments/drug_latent_read/README.md.
#
#   bash experiments/drug_latent_read/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   lf       19 loci, LocusFusion tower: A3 with no stage 2, and A6        (2 jobs)
#   canary   GenomeFusion tower, 19r, A6, fold 0, 8 epochs: does it run    (1 job)
#   gf19r    GenomeFusion tower, 19r: A2, A3, A6, 5 folds                  (3 jobs)
#   genome   GenomeFusion tower, whole genome: A2 and A6, fold 0           (2 jobs)
#
# DEPEND=<jobid> chains a stage behind the canary (--dependency=afterok), so a
# bug in the new runner costs one short job instead of five long ones.
#
# NICE (default 2000) lowers these jobs' priority below everything else this
# user has queued, so they start only when nothing else of ours is waiting on
# the same resource. They run on the `gpu` partition under the ABR account.
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
HERE="experiments/drug_latent_read"
SPLIT="outputs/results/splits/heldout_${L}"

sub() {                       # sub <mem> <walltime> <job-name> <python args...>
  local mem="$1" tlim="$2" name="$3"; shift 3
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem="$mem" -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

lf() {                        # lf <job-name> <run> <extra args...>   (LocusFusion tower)
  local name="$1" run="$2"; shift 2
  sub 32G 12:00:00 "$name" python -m models.drugfusion.train --drugs all \
    --split-dir "$SPLIT" --out "$HERE/results/$run" --drug-repr genes_dense \
    --no-distance --device cuda "$@"
}

gf() {                        # gf <mem> <walltime> <job-name> <run> <extra args...>
  local mem="$1" tlim="$2" name="$3" run="$4"; shift 4
  sub "$mem" "$tlim" "$name" python -m models.drugfusion.train_genome --drugs all \
    --split-dir "$SPLIT" --out "$HERE/results/$run" --drug-repr genes_dense \
    --device cuda "$@"
}

case "$STAGE" in
lf)
  # Against the canonical model (df_Z_NODIST_L2: A3, no distance channels), on
  # the same tokens, split and protocol. The first is the canonical model with
  # stage 2 removed and nothing put in its place; the second is the full design.
  lf "dlr_nofuse_L${L}" "lf_nofuse_A3_L${L}" --arm A3 --fusion-layers 0
  lf "dlr_lfA6_L${L}"   "lf_A6_L${L}"        --arm A6 --fusion-layers 0
  ;;
canary)
  gf 32G 01:00:00 "dlr_canary_L${L}" "canary_gf19r_A6_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set 19r --folds 0 --epochs 8 --min-epochs 2 --patience 4
  ;;
gf19r)
  # The three arms on the sparse tower at a locus set where stage 2 is still
  # cheap (19 genes + their WHO regulatory loci), so A3 is affordable and the
  # A6 - A3 difference is measured before the genome makes A3 impractical.
  gf 32G 12:00:00 "dlr_g19A2_L${L}" "gf19r_A2_L${L}" --arm A2 --locus-set 19r --max-hours 10
  gf 32G 12:00:00 "dlr_g19A3_L${L}" "gf19r_A3_L${L}" --arm A3 --locus-set 19r --max-hours 10
  gf 32G 12:00:00 "dlr_g19A6_L${L}" "gf19r_A6_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set 19r --max-hours 10
  ;;
genome)
  # One fold each: the measured cost per epoch of one across-locus pass (A2)
  # against the latent read (A6) at ~700 active loci, and a first AUC. The
  # whole-genome input sits near chance for ~20 epochs, so min-epochs stays at
  # its default 50 and the budget is generous.
  gf 48G 24:00:00 "dlr_genA2_L${L}" "gf_genome_A2_L${L}" --arm A2 --locus-set genome \
    --folds 0 --max-hours 20
  gf 48G 24:00:00 "dlr_genA6_L${L}" "gf_genome_A6_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set genome --folds 0 --max-hours 20
  ;;
*)
  sed -n '2,19p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
