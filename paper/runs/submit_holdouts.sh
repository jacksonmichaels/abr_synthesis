#!/bin/bash
# The paper's main grid on the other lineage holdouts (docs/paper/PAPER_PLAN.md section 2).
# Every command copies the flags of its finished lineage-2 run; see README.md here.
#
#   bash paper/runs/submit_holdouts.sh <stage>
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
# Run from the repo root. Stages, in order (read the logs before the next):
#
#   canary     heldout_4 only, one drug (ETHIONAMIDE, the smallest), one model each:
#              LF fold 0 / 8 epochs, stacked CNN (both input sets) 4 epochs, LASSO
#              (full, it is CPU minutes), DrugFusion lean fold 0 / 8 epochs     (5 jobs)
#   grid       for L in $HOLDOUTS (default "4 1 3"), every feasible drug:
#              LF v5_fixed_match_L<L> (--save-all-folds), cnn19all_L<L>, cnn19reg_L<L>
#              (--save-weights all), lasso_19_L<L>; plus df_Z_LEAN_L4 on L4 only
#   gf-canary  GenomeFusion 19r and whole genome, heldout_4, ETHIONAMIDE, fold 0,
#              8 epochs (plumbing only: the genome arm sits at chance for ~20
#              epochs, so this says nothing about accuracy)                   (2 jobs)
#   gf         for L in $GF_HOLDOUTS (default "2 4"): clean GenomeFusion mains,
#              gf19r_main_L<L> and gf_genome_main_L<L>, every feasible drug.
#              EXPENSIVE: genome jobs ask 48 h walltime.
#
# Feasible drugs come from outputs/results/splits/summary.csv (`feasible`), and
# LEVOFLOXACIN is never run (no feasible cell in any holdout).
# Lineage 2 is refused by canary/grid: its runs exist and these names would
# overwrite them. GF on L2 uses new *_main_ names, so it overwrites nothing.
#
# CNN and LASSO read one split file per drug from heldout_<L>_match/, which is
# what heldout_2_match/ is: <DRUG>.csv symlinks to MULTIDRUG.csv, so every model
# trains on the same folds. With DRY=0 the script creates those symlinks.
#
# A failed job can exit 0 (COMPLETED): grep outputs/logs for FAILED / Traceback.
# Account pi_annagreen_umass_edu and the logs (outputs/logs/%x-%j.out) come from job.sbatch.
set -euo pipefail

STAGE="${1:-}"
DRY="${DRY:-1}"
HOLDOUTS="${HOLDOUTS:-4 1 3}"
GF_HOLDOUTS="${GF_HOLDOUTS:-2 4}"
SPLITS="outputs/results/splits"
LOCI19="eis embA embB embC ethA ethR fabG1 gid gyrA gyrB inhA katG pncA rpoB rpoC rpsL rrl rrs tlyA"
CANARY_DRUG=ETHIONAMIDE

GPU=(-p gpu --gres=gpu:1 --constraint=vram23)

sub() {                       # sub <resources...> -- <job-name> <command...>
  local -a res=()
  while [[ "$1" != "--" ]]; do res+=("$1"); shift; done
  shift
  local name="$1"; shift
  local cmd=(sbatch "${res[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

feasible() {                  # feasible <L>: the drugs with feasible=True, never LEVOFLOXACIN
  awk -F, -v L="$1" 'NR > 1 && $2 == L && $3 == "True" && $1 != "LEVOFLOXACIN" {print $1}' \
    "$SPLITS/summary.csv"
}

match_dir() {                 # match_dir <L>: heldout_<L>_match/<DRUG>.csv -> ../heldout_<L>/MULTIDRUG.csv
  local L="$1" d dir="$SPLITS/heldout_${1}_match"
  [[ -f "$SPLITS/heldout_${L}/MULTIDRUG.csv" ]] || { echo "no $SPLITS/heldout_${L}/MULTIDRUG.csv" >&2; exit 2; }
  for d in $(feasible "$L"); do
    if [[ -e "$dir/$d.csv" ]]; then continue; fi
    if [[ "$DRY" == "1" ]]; then
      echo "[dry] ln -s ../heldout_${L}/MULTIDRUG.csv $dir/$d.csv"
    else
      mkdir -p "$dir"
      ln -s "../heldout_${L}/MULTIDRUG.csv" "$dir/$d.csv"
    fi
  done
}

no_l2() {
  [[ "$1" != "2" ]] || { echo "lineage 2 runs exist; refusing to overwrite them" >&2; exit 2; }
}

# ---- one function per model, flags copied from the lineage-2 run ----------------
lf() {        # lf <L> <drug> <run> <extra...>      as v5_fixed_match_L2 (lfm_*_L2 jobs 1978587-1978597)
  local L="$1" d="$2" run="$3"; shift 3
  sub "${GPU[@]}" --mem=32G -t 12:00:00 -- "lfm_${d:0:3}_L${L}" \
    python -m models.locusfusion.train --drugs "$d" --input-drugs all \
    --split-file "$SPLITS/heldout_${L}/MULTIDRUG.csv" --run "$run" --device cuda \
    --save-all-folds "$@"
}

cnn() {       # cnn <L> <drug> <run> <extra...>     as cnn19all_L2 / cnn19reg_L2 (128G, 16 h)
  local L="$1" d="$2" run="$3"; shift 3
  sub "${GPU[@]}" --mem=128G -t 16:00:00 -- "${run%_L*}_${d:0:3}_L${L}" \
    python -m models.stacked_cnn.train --drugs "$d" --modalities all --loci $LOCI19 \
    --split-dir "$SPLITS/heldout_${L}_match" --device cuda \
    --run-name "stacked_cnn/${run}" --save-weights all "$@"
}

lasso() {     # lasso <L> <drug> <out>              as lasso_19_L2 (CPU, -c 2, 64G)
  local L="$1" d="$2" out="$3"
  sub -p cpu -c 2 --mem=64G -t 12:00:00 -- "lasso19_${d:0:3}_L${L}" \
    python -m models.lasso.lasso --drugs "$d" --locus-set all \
    --split-dir "$SPLITS/heldout_${L}_match" --out "$out"
}

df() {        # df <L> <run> <extra...>             as df_Z_LEAN_L2 (job 1986409)
  local L="$1" run="$2"; shift 2
  sub "${GPU[@]}" --mem=32G -t 12:00:00 -- "${run}" \
    python -m models.drugfusion.train --split-dir "$SPLITS/heldout_${L}" --run "$run" \
    --drug-repr genes_dense --device cuda --drugs all --arm A3 --no-distance \
    --locus-encoder shared --summary-norm none "$@"
}

gf() {        # gf <mem> <time> <L> <drug> <out> <extra...>   as experiments/confound_mask gf19r/genome (unmasked)
  local mem="$1" tlim="$2" L="$3" d="$4" out="$5"; shift 5
  sub "${GPU[@]}" --mem="$mem" -t "$tlim" -- "${out##*/}_${d:0:3}" \
    python -m models.genomefusion.train --drugs "$d" \
    --split-file "$SPLITS/heldout_${L}/MULTIDRUG.csv" --out "$out" --device cuda "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
canary)
  L=4; d="$CANARY_DRUG"
  match_dir "$L"
  lf  "$L" "$d" "canary_v5_fixed_match_L${L}" "${SHORT[@]}"
  # the stacked CNN has no --folds: five folds of four epochs
  cnn "$L" "$d" "canary_cnn19all_L${L}" --epochs 4 --patience 2 --min-epochs 0
  cnn "$L" "$d" "canary_cnn19reg_L${L}" --regulatory-union --epochs 4 --patience 2 --min-epochs 0
  lasso "$L" "$d" "outputs/results/lasso/canary_lasso_19_L${L}"
  df  "$L" "canary_df_Z_LEAN_L${L}" "${SHORT[@]}"
  ;;
grid)
  for L in $HOLDOUTS; do
    no_l2 "$L"
    match_dir "$L"
    for d in $(feasible "$L"); do
      lf    "$L" "$d" "v5_fixed_match_L${L}"
      cnn   "$L" "$d" "cnn19all_L${L}" --epochs 300 --patience 30 --min-epochs 50
      cnn   "$L" "$d" "cnn19reg_L${L}" --regulatory-union --epochs 300 --patience 30 --min-epochs 50
      lasso "$L" "$d" "outputs/results/lasso/lasso_19_L${L}"
    done
    # DrugFusion is a multi-drug model; L1/L3 test only 5 of its 11 drugs, so it runs on L4 only
    if [[ "$L" == "4" ]]; then df "$L" "df_Z_LEAN_L${L}"; fi
  done
  ;;
gf-canary)
  L=4; d="$CANARY_DRUG"
  gf 32G 01:00:00 "$L" "$d" "outputs/results/genomefusion/canary_gf19r_main_L${L}" \
    --locus-set 19r --test-every-fold "${SHORT[@]}"
  gf 48G 02:00:00 "$L" "$d" "outputs/results/genomefusion/canary_gf_genome_main_L${L}" \
    --locus-set genome --test-every-fold "${SHORT[@]}"
  ;;
gf)
  # --test-every-fold writes fold<k>.pt for every fold (and scores TEST per fold);
  # min-epochs stays at its default 50, which covers the genome arm's ~20-epoch
  # warm-up. --max-hours stops 2-4 h short of the SLURM limit and writes the
  # folds that finished (check `complete` in the JSON).
  for L in $GF_HOLDOUTS; do
    for d in $(feasible "$L"); do
      gf 32G 12:00:00 "$L" "$d" "outputs/results/genomefusion/gf19r_main_L${L}" \
        --locus-set 19r --max-hours 10 --test-every-fold
      gf 48G 48:00:00 "$L" "$d" "outputs/results/genomefusion/gf_genome_main_L${L}" \
        --locus-set genome --max-hours 44 --test-every-fold
    done
  done
  ;;
*)
  sed -n '2,36p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
