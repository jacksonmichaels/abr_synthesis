#!/bin/bash
# The confound mask as a training augmentation, lineage 2.
# See experiments/confound_augment/README.md.
#
#   bash experiments/confound_augment/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   rescore  score EXISTING checkpoints with the mask on AND off, no training
#            (3 jobs: the LocusFusion specialists, DrugFusion full, DrugFusion masked)
#   canary   one short job per new training path, fold 0, 8 epochs       (3 jobs)
#   lf       LocusFusion specialists, stochastic p=0.5, and the p=1
#            forward-mask control                                      (22 jobs)
#   df       DrugFusion A3, stochastic p=0.5                             (1 job)
#   lf_p     a second p on LocusFusion -- ONLY if p=0.5 showed something (11 jobs)
#
# Every specialist trains on the split's MULTIDRUG.csv, as v5_fixed_match_L2
# does, so its folds are the folds DrugFusion and experiments/confound_mask use.
#
# P (default 0.5) sets --mask-p for the lf_p stage.
# DRUGS="PYRAZINAMIDE ETHIONAMIDE" restricts the specialist stages.
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canaries (afterok).
# NICE (default 2000) keeps these below everything else this user has queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
P="${P:-0.25}"
HERE="experiments/confound_augment"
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

df() {                        # df <job-name> <run> <extra...>   DrugFusion, LocusFusion tower
  local name="$1" run="$2"; shift 2
  sub 32G 12:00:00 "$name" python -m models.drugfusion.train --drugs all \
    --split-file "$SPLIT" --out "$HERE/results/$run" --drug-repr genes_dense \
    --no-distance --device cuda "$@"
}

score() {                     # score <job-name> <extra...>   no training, forward passes only
  local name="$1"; shift
  sub 32G 02:00:00 "$name" python -m experiments.confound_augment.score_checkpoints \
    --split-file "$SPLIT" --device cuda "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
rescore)
  # The cheapest cells in the whole design: existing weights, forward passes
  # only, both regimes from one checkpoint. Only the best fold's weights were
  # saved, so these give (drug, best fold) cells and TEST -- not 50 cells.
  score "ca_rs_lf_L${L}" --model lf --runs v5_fixed_match_L2 \
    --weights-dir outputs/model_weights_lf --out "$HERE/results/rescore_lf_full_L${L}"
  score "ca_rs_dff_L${L}" --model df --runs df_Z_NODIST_L2 \
    --weights-dir outputs/model_weights_df --out "$HERE/results/rescore_df_full_L${L}"
  score "ca_rs_dfm_L${L}" --model df --runs df_mask_A3_L2 \
    --weights-dir outputs/model_weights_df --out "$HERE/results/rescore_df_mask_L${L}"
  ;;
canary)
  # Each new training path once, on real data, before anything long. The
  # stochastic mask and --mask-eval both are new code: this is where they fail.
  lf "ca_can_lf_L${L}" "canary_lf_aug_L${L}" PYRAZINAMIDE \
    --mask-confounders --mask-mode forward --mask-p 0.5 --mask-eval both "${SHORT[@]}"
  lf "ca_can_lfm_L${L}" "canary_lf_fwdmask_L${L}" PYRAZINAMIDE \
    --mask-confounders --mask-mode forward --mask-eval both "${SHORT[@]}"
  df "ca_can_df_L${L}" "canary_df_aug_A3_L${L}" --arm A3 \
    --mask-confounders --mask-p 0.5 --mask-eval both "${SHORT[@]}"
  ;;
lf)
  # Unmasked reference exists: outputs/results/locusfusion/v5_fixed_match_L2.
  # Dropped-axis masked reference exists: confound_mask/results/lf_mask_L2.
  for d in $DRUGS; do
    lf "ca_lf_${d:0:3}_L${L}" "lf_aug50_L${L}" "$d" \
      --mask-confounders --mask-mode forward --mask-p 0.5 --mask-eval both
    # p = 1 in the same mechanism: the fixed mask with the locus axis kept, so
    # it has an unmasked score and the p axis is one axis
    lf "ca_lfm_${d:0:3}_L${L}" "lf_fwdmask_L${L}" "$d" \
      --mask-confounders --mask-mode forward --mask-eval both
  done
  ;;
df)
  # Unmasked reference exists: outputs/results/drugfusion/df_Z_NODIST_L2;
  # fixed-mask reference exists: confound_mask/results/df_mask_A3_L2 (and the
  # rescore stage gives that checkpoint's unmasked score for nothing).
  df "ca_df_A3_L${L}" "df_aug50_A3_L${L}" --arm A3 \
    --mask-confounders --mask-p 0.5 --mask-eval both
  ;;
lf_p)
  # A second point on p. Not worth running until p=0.5 has been read.
  for d in $DRUGS; do
    lf "ca_lfp_${d:0:3}_L${L}" "lf_aug_p${P}_L${L}" "$d" \
      --mask-confounders --mask-mode forward --mask-p "$P" --mask-eval both
  done
  ;;
*)
  sed -n '2,26p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
