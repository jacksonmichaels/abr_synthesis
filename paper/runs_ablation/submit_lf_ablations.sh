#!/bin/bash
# LocusFusion v5_fixed ablations for the paper (docs/paper/PAPER_PLAN.md §3), on
# the lineage holdouts 2 and 4, ten drugs (LEVOFLOXACIN dropped).
#
#   bash paper/runs_ablation/submit_lf_ablations.sh <stage> [lineage ...]
#
# Run from the repo root. DRY RUN BY DEFAULT: prints the sbatch lines and
# submits nothing. DRY=0 submits. Lineages default to "2 4".
#
#   canary    PYRAZINAMIDE, fold 0, 8 epochs, every arm, first lineage   (5 jobs)
#             -- also builds the no-promoter token cache once
#   modality  the modality ladder, 3 arms x 10 drugs                    (30 / lineage)
#   stages    the attention-stage arms, 2 arms x 10 drugs               (20 / lineage)
#   main      modality + stages                                         (50 / lineage)
#
# Every arm is the canonical specialist (outputs/results/locusfusion/
# v5_fixed_match_L2: --input-drugs all, the split's MULTIDRUG.csv, defaults
# otherwise; 656,897 parameters, token width 60) plus ONE change, so its
# (fold, drug) cells pair with it:
#
#   arm                flags                                          params  width
#   lfab_dna           --drop-modality regulatory protein biophysical distance
#                                                                    650,113      7
#   lfab_dna_reg       --drop-modality protein biophysical distance   650,881     13
#   lfab_dna_reg_prot  --drop-modality distance                       655,489     49
#   (full = v5_fixed_match_L<L>, the main run; not submitted here)
#   lfab_nowithin      --enc-layers 0    (tokens mean-pooled per locus) 391,937   60
#   lfab_noacross      --fusion-layers 0 (as DrugFusion's la_nofuse)    391,937   60
#
# The arm that drops `regulatory` reads a separate token cache with no promoter
# windows (built on first use, a few minutes, ~4 GB): run the canary first and
# chain the grid behind it with DEPEND=<jobid>[:<jobid>...] (afterok).
# DRUGS="..." restricts the drugs. NICE (default 2000) keeps these behind
# everything else already queued. Account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

STAGE="${1:-}"
[[ $# -gt 0 ]] && shift
LINEAGES=("$@")
[[ ${#LINEAGES[@]} -eq 0 ]] && LINEAGES=(2 4)
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
DRUGS="${DRUGS:-ISONIAZID RIFAMPICIN ETHAMBUTOL PYRAZINAMIDE STREPTOMYCIN KANAMYCIN \
AMIKACIN CAPREOMYCIN MOXIFLOXACIN ETHIONAMIDE}"

declare -A ARM=(
  [lfab_dna]="--drop-modality regulatory protein biophysical distance"
  [lfab_dna_reg]="--drop-modality protein biophysical distance"
  [lfab_dna_reg_prot]="--drop-modality distance"
  [lfab_nowithin]="--enc-layers 0"
  [lfab_noacross]="--fusion-layers 0"
)
MODALITY=(lfab_dna lfab_dna_reg lfab_dna_reg_prot)
STAGES=(lfab_nowithin lfab_noacross)

sub() {                       # sub <walltime> <job-name> <python args...>
  local tlim="$1" name="$2"; shift 2
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  # the canonical runs read the ORIGINAL phenotype table; the token cache key
  # hashes that path, so a leftover ABR_PHENOTYPE_CSV must not reach these jobs
  local cmd=(env -u ABR_PHENOTYPE_CSV sbatch -p gpu --gres=gpu:1 --constraint=vram23
             --mem=32G -t "$tlim" --nice="$NICE" "${dep[@]}" --job-name="$name"
             job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

lf() {                        # lf <walltime> <arm> <run> <lineage> <drug> <extra...>
  local tlim="$1" arm="$2" run="$3" L="$4" drug="$5"; shift 5
  local split="outputs/results/splits/heldout_${L}/MULTIDRUG.csv"
  [[ -f "$split" ]] || { echo "missing split file: $split" >&2; exit 2; }
  local -a flags
  read -r -a flags <<< "${ARM[$arm]}"
  sub "$tlim" "${run}_${drug:0:3}" python -m models.locusfusion.train \
    --drugs "$drug" --input-drugs all --split-file "$split" --run "$run" \
    --device cuda "${flags[@]}" "$@"
}

grid() {                      # grid <arm...>
  for L in "${LINEAGES[@]}"; do
    for arm in "$@"; do
      for d in $DRUGS; do lf 12:00:00 "$arm" "${arm}_L${L}" "$L" "$d"; done
    done
  done
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
canary)
  L="${LINEAGES[0]}"
  for arm in "${MODALITY[@]}" "${STAGES[@]}"; do
    lf 01:00:00 "$arm" "canary_${arm}_L${L}" "$L" PYRAZINAMIDE "${SHORT[@]}"
  done
  ;;
modality) grid "${MODALITY[@]}" ;;
stages)   grid "${STAGES[@]}" ;;
main)     grid "${MODALITY[@]}" "${STAGES[@]}" ;;
*)
  sed -n '2,34p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
