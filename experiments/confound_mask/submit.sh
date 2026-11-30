#!/bin/bash
# The confound mask, lineage 2. See experiments/confound_mask/README.md.
#
#   bash experiments/confound_mask/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary   one short job per runner, masked, fold 0, 8 epochs            (4 jobs)
#   lf       LocusFusion specialists, 19 loci, masked                     (11 jobs)
#   df       DrugFusion (canonical A3), LocusFusion tower, masked          (1 job)
#   gf19r    GenomeFusion specialists, 19r, unmasked and masked           (22 jobs)
#            + DrugFusion on the GenomeFusion tower, 19r, A3 and A6 masked (2 jobs)
#   genome   GenomeFusion specialists, whole genome, unmasked and masked  (22 jobs)
#            + DrugFusion A6 on the GenomeFusion tower, whole genome,
#              unmasked and masked                                         (2 jobs)
#   ft-canary  the two genome runners with --test-every-fold, masked, folds 0 1,
#            8 epochs                                                      (2 jobs)
#   foldtest the `genome` stage again with --test-every-fold, into *_ft_L2:
#            TEST scored by every fold's model, so the mask's TEST effect
#            pairs on (drug, fold) like CV does                            (24 jobs)
#
# Every specialist trains on the split's MULTIDRUG.csv, as v5_fixed_match_L2
# does, so its folds are the folds DrugFusion uses.
#
# DRUGS="PYRAZINAMIDE ETHIONAMIDE" restricts the specialist stages.
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canaries (afterok).
# NICE (default 2000) keeps these below everything else this user has queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
HERE="experiments/confound_mask"
SPLIT="outputs/results/splits/heldout_${L}/MULTIDRUG.csv"
DRUGS="${DRUGS:-ISONIAZID RIFAMPICIN ETHAMBUTOL PYRAZINAMIDE STREPTOMYCIN KANAMYCIN \
AMIKACIN CAPREOMYCIN LEVOFLOXACIN MOXIFLOXACIN ETHIONAMIDE}"

sub() {                       # sub <mem> <walltime> <job-name> <python args...>
  local mem="$1" tlim="$2" name="$3"; shift 3
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem="$mem" -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

lf() {                        # lf <job-name> <run> <drug> <extra...>   LocusFusion specialist
  local name="$1" run="$2" drug="$3"; shift 3
  sub 32G 12:00:00 "$name" python -m models.locusfusion.train --drugs "$drug" \
    --input-drugs all --split-file "$SPLIT" --out "$HERE/results/$run" --device cuda "$@"
}

gf() {                        # gf <mem> <walltime> <job-name> <run> <drug> <extra...>   GenomeFusion specialist
  local mem="$1" tlim="$2" name="$3" run="$4" drug="$5"; shift 5
  sub "$mem" "$tlim" "$name" python -m models.genomefusion.train --drugs "$drug" \
    --split-file "$SPLIT" --out "$HERE/results/$run" --device cuda "$@"
}

df() {                        # df <job-name> <run> <extra...>   DrugFusion, LocusFusion tower
  local name="$1" run="$2"; shift 2
  sub 32G 12:00:00 "$name" python -m models.drugfusion.train --drugs all \
    --split-file "$SPLIT" --out "$HERE/results/$run" --drug-repr genes_dense \
    --no-distance --device cuda "$@"
}

dfg() {                       # dfg <mem> <walltime> <job-name> <run> <extra...>   DrugFusion, GenomeFusion tower
  local mem="$1" tlim="$2" name="$3" run="$4"; shift 4
  sub "$mem" "$tlim" "$name" python -m models.drugfusion.train_genome --drugs all \
    --split-file "$SPLIT" --out "$HERE/results/$run" --drug-repr genes_dense \
    --device cuda "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
canary)
  # Each runner's masked path once, on real data, before anything long.
  lf  "cm_can_lf_L${L}"  "canary_lf_mask_L${L}"  PYRAZINAMIDE --mask-confounders "${SHORT[@]}"
  df  "cm_can_df_L${L}"  "canary_df_mask_A3_L${L}" --arm A3 --mask-confounders "${SHORT[@]}"
  gf  32G 01:00:00 "cm_can_gf_L${L}"  "canary_gf_genome_mask_L${L}" PYRAZINAMIDE \
    --locus-set genome --mask-confounders "${SHORT[@]}"
  dfg 48G 02:00:00 "cm_can_dfg_L${L}" "canary_dfg_genome_mask_A6_L${L}" --arm A6 \
    --fusion-layers 0 --locus-set genome --mask-confounders "${SHORT[@]}"
  ;;
lf)
  # Unmasked reference already exists: outputs/results/locusfusion/v5_fixed_match_L2
  # (same command without --mask-confounders).
  for d in $DRUGS; do
    lf "cm_lf_${d:0:3}_L${L}" "lf_mask_L${L}" "$d" --mask-confounders
  done
  ;;
df)
  # Unmasked reference already exists: outputs/results/drugfusion/df_Z_NODIST_L2.
  df "cm_df_A3_L${L}" "df_mask_A3_L${L}" --arm A3 --mask-confounders
  ;;
gf19r)
  for d in $DRUGS; do
    gf 32G 12:00:00 "cm_g19_${d:0:3}_L${L}"  "gf19r_L${L}"      "$d" --locus-set 19r --max-hours 10
    gf 32G 12:00:00 "cm_g19m_${d:0:3}_L${L}" "gf19r_mask_L${L}" "$d" --locus-set 19r --max-hours 10 \
      --mask-confounders
  done
  # Unmasked references already exist: experiments/drug_latent_read/results/gf19r_{A3,A6}_L2.
  dfg 32G 12:00:00 "cm_dg19A3_L${L}" "dfg19r_mask_A3_L${L}" --arm A3 --locus-set 19r \
    --max-hours 10 --mask-confounders
  dfg 32G 12:00:00 "cm_dg19A6_L${L}" "dfg19r_mask_A6_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set 19r --max-hours 10 --mask-confounders
  ;;
genome)
  # The whole-genome input sits near chance for ~20 epochs, so min-epochs stays
  # at its default 50 and the budgets are generous. --max-hours stops 4 h short
  # of the SLURM limit and writes the folds that finished.
  for d in $DRUGS; do
    gf 48G 48:00:00 "cm_gen_${d:0:3}_L${L}"  "gf_genome_L${L}"      "$d" --locus-set genome --max-hours 44
    gf 48G 48:00:00 "cm_genm_${d:0:3}_L${L}" "gf_genome_mask_L${L}" "$d" --locus-set genome --max-hours 44 \
      --mask-confounders
  done
  # A6 is the only DrugFusion arm affordable here (A3 re-runs the across-locus
  # stage per drug). The existing unmasked genome A6 run is fold 0 only, so the
  # unmasked reference is run here on all five folds.
  dfg 48G 48:00:00 "cm_dgenA6_L${L}"  "dfg_genome_A6_L${L}"      --arm A6 --fusion-layers 0 \
    --locus-set genome --max-hours 44
  dfg 48G 48:00:00 "cm_dgenA6m_L${L}" "dfg_genome_mask_A6_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set genome --max-hours 44 --mask-confounders
  ;;
ft-canary)
  gf  32G 02:00:00 "cm_ftcan_gf_L${L}"  "canary_gf_genome_mask_ft_L${L}" PYRAZINAMIDE \
    --locus-set genome --mask-confounders --test-every-fold --folds 0 1 \
    --epochs 8 --min-epochs 2 --patience 4
  dfg 48G 03:00:00 "cm_ftcan_dfg_L${L}" "canary_dfg_genome_mask_A6_ft_L${L}" --arm A6 \
    --fusion-layers 0 --locus-set genome --mask-confounders --test-every-fold --folds 0 1 \
    --epochs 8 --min-epochs 2 --patience 4
  ;;
foldtest)
  # Same commands as `genome`, same seed, plus --test-every-fold.
  for d in $DRUGS; do
    gf 48G 48:00:00 "cm_ft_${d:0:3}_L${L}"  "gf_genome_ft_L${L}"      "$d" --locus-set genome \
      --max-hours 44 --test-every-fold
    gf 48G 48:00:00 "cm_ftm_${d:0:3}_L${L}" "gf_genome_mask_ft_L${L}" "$d" --locus-set genome \
      --max-hours 44 --mask-confounders --test-every-fold
  done
  dfg 48G 48:00:00 "cm_ftA6_L${L}"  "dfg_genome_A6_ft_L${L}"      --arm A6 --fusion-layers 0 \
    --locus-set genome --max-hours 44 --test-every-fold
  dfg 48G 48:00:00 "cm_ftA6m_L${L}" "dfg_genome_mask_A6_ft_L${L}" --arm A6 --fusion-layers 0 \
    --locus-set genome --max-hours 44 --mask-confounders --test-every-fold
  ;;
*)
  sed -n '2,29p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
