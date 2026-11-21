#!/bin/bash
# Submit DrugFusion runs, one stage at a time (models/drugfusion/design.md section 11.3).
#
#   bash models/drugfusion/submit.sh <stage> [held-out lineage]
#
# DRY RUN BY DEFAULT: it prints the sbatch lines and submits nothing. Set DRY=0
# to actually submit. Run the stages in order and read the logs before the next:
#
#   bash models/drugfusion/submit.sh baseline 2    # v5_fixed PZA/ETO, the Stage-1 yardstick
#   bash models/drugfusion/submit.sh canary 2      # ONE cell, 2 folds: does it train at all
#   bash models/drugfusion/submit.sh gate 2        # Stage 1, single-task equivalence
#   bash models/drugfusion/submit.sh insertion 2   # Stage 2, A0-A4 + the shuffle control
#   bash models/drugfusion/submit.sh repr 2        # gene tokens vs the flat vector
#   bash models/drugfusion/submit.sh simplify 2   # smaller drug tower, fewer fields (ARM=)
#   bash models/drugfusion/submit.sh a5 2         # arm A5, the fixed locus prior (SCOPE=, FLOOR=)
#   bash models/drugfusion/submit.sh gi 2         # arm A4 + the GI matrix (CANARY=1 by default)
#   bash models/drugfusion/submit.sh frozen 2      # Stage 3   (set ARM=, TOWER=)
#   bash models/drugfusion/submit.sh features 2    # Stage 4   (set ARM=)
#   bash models/drugfusion/submit.sh heldout 2     # Stage 6   (set ARM=)
#
# Lineage 2 is the default cell: it is feasible for 10 of the 11 drugs (lineages
# 1 and 3 reach only EMB/INH/PZA/RIF/STR, and LEVOFLOXACIN has no feasible cell
# at all, so it trains but is never tested).
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
ARM="${ARM:-A2}"
REPR="${REPR:-genes_dense}"   # genes_dense | genes_dense_id | genes | vector | onehot
TOWER="${TOWER:-}"
SPLIT="outputs/results/splits/heldout_${L}"
GPU=(-p gpu --gres=gpu:1 --constraint=vram23 --mem=32G -t 12:00:00)

sub() {                       # sub <job-name> <python args...>
  local name="$1"; shift
  local cmd=(sbatch "${GPU[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

df() {                        # df <job-name> <run-name> <extra args...>
  local name="$1" run="$2"; shift 2
  sub "$name" python -m models.drugfusion.train --split-dir "$SPLIT" --run "$run" \
    --drug-repr "$REPR" --device cuda "$@"
}

case "$STAGE" in
baseline)
  # v5_fixed on the same folds: the number the Stage-1 gate is read against.
  # DRUGS= picks which; the default is every drug, so the per-drug comparison
  # is "one DrugFusion model against eleven specialist models", each specialist
  # trained on its own drug alone. LEVOFLOXACIN trains but has no feasible test
  # cell in this lineage, so its CV is readable and its TEST is not.
  for d in ${DRUGS:-ISONIAZID RIFAMPICIN ETHAMBUTOL PYRAZINAMIDE STREPTOMYCIN \
                     KANAMYCIN AMIKACIN CAPREOMYCIN LEVOFLOXACIN MOXIFLOXACIN \
                     ETHIONAMIDE}; do
    sub "lf_${d:0:3}_L${L}" python -m models.locusfusion.train \
      --drugs "$d" --split-dir "$SPLIT" --run "v5_fixed_L${L}" --device cuda
  done
  ;;
canary)
  # One cell, two folds, a short ceiling: proves the pair model trains, writes
  # its JSON and costs what we think. Read the log before anything else.
  df "df_canary_L${L}" "df_canary_${ARM}_L${L}" --drugs all --arm "$ARM" \
    --folds 0 1 --epochs 60 --min-epochs 20 --patience 15
  ;;
gate)
  # Stage 1: the identical architecture on one drug's rows, against v5_fixed.
  for d in PYRAZINAMIDE ETHIONAMIDE; do
    df "df_S1_${d:0:3}_L${L}" "df_S1_${ARM}_L${L}" --drugs "$d" --arm "$ARM"
  done
  ;;
insertion)
  # Stage 2: where the drug vector joins, at 19 loci, end to end.
  for a in A0 A1 A2 A3 A4; do
    df "df_I_${a}_L${L}" "df_I_${a}_L${L}" --drugs all --arm "$a"
  done
  # the control that decides whether any of it means drug biology
  df "df_I_SHUF_L${L}" "df_I_SHUF_${ARM}_L${L}" --drugs all --arm "$ARM" --shuffle-features 0
  ;;
simplify)
  # Is the drug tower bigger than it needs to be? It is 173,824 parameters, of
  # which 76% is ONE transformer layer attending over 1-3 tokens (1 token for
  # PZA and KAN, where self-attention is close to an identity map). The
  # shuffled-feature control ties the real features, so that capacity is what
  # lets u_d become an arbitrary 11-drug lookup. Three cells, each a strict
  # simplification of the one before, so a loss can be attributed:
  #   NOENC  drop the transformer layer          173,824 -> 41,344
  #   MIN    drop ec3 + is_activator + has_structure + the 2 distance fields
  #   MIN32  MIN, no layer, token width 32       173,824 ->  6,912  (25x less)
  df "df_X_NOENC_L${L}" "df_X_NOENC_${ARM}_L${L}" --drugs all --arm "$ARM" \
    --drug-encoder 0
  REPR=genes_min df "df_X_MIN_L${L}" "df_X_MIN_${ARM}_L${L}" --drugs all --arm "$ARM"
  REPR=genes_min df "df_X_MIN32_L${L}" "df_X_MIN32_${ARM}_L${L}" --drugs all \
    --arm "$ARM" --drug-encoder 0 --drug-d 32
  # MIN drops BOTH binding-site distance fields, which were the only thing
  # separating embA/embB/embC, gyrA/gyrB, rpoB/rpoC, rrs/rrl and eis/tlyA: the
  # 24 gene tokens collapse from 20 distinct to 12, and a masked mean over
  # duplicates equals one token. Keeping frac_within_8A (17 distinct values
  # against prox_closest's 8) buys that separation back for one field.
  REPR=genes_min_frac df "df_X_MINF_L${L}" "df_X_MINF_${ARM}_L${L}" --drugs all \
    --arm "$ARM" --drug-encoder 0 --drug-d 32
  ;;

a5)
  # Arm A5: the drug's own biology decides which loci the readout may read,
  # as a stated prior rather than learned attention. Aimed at the co-resistance
  # confound -- capreomycin scores 0.43 restricted to isolates susceptible to
  # amikacin and kanamycin, i.e. below chance, which is a model reading
  # aminoglycoside loci. A5 adds NO parameters over A2.
  #   SCOPE=ec       targets widened by shared EC class (default; generalises)
  #   SCOPE=targets  the drug's own genes only
  #   FLOOR=0        hard mask; a small value makes it a strong prior instead
  SCOPE="${SCOPE:-ec}"
  FLOOR="${FLOOR:-0}"
  df "df_A5_${SCOPE}_L${L}" "df_A5_${SCOPE}_L${L}" --drugs all --arm A5 \
    --target-mask "$SCOPE" --mask-floor "$FLOOR"
  ;;
gi)
  # Arm A4 with the Kresse genetic-interaction matrix in its drug-by-locus bias.
  # GI="" runs A4 with locus_feat all zero -- the purely architectural control,
  # which is what job 1934122 was before it died on NaN logits.
  # Needs: python -m modalities.gene_interaction.parse_gi (one CPU minute).
  GI="${GI:-gi1}"
  CANARY="${CANARY:-1}"
  if [[ "$CANARY" == "1" ]]; then
    df "df_A4gi_canary_L${L}" "df_A4_${GI}_canary_L${L}" --drugs all --arm A4 \
      --gi-bias "$GI" --folds 0 1 --epochs 60 --min-epochs 20 --patience 15
  else
    df "df_A4_${GI}_L${L}" "df_A4_${GI}_L${L}" --drugs all --arm A4 --gi-bias "$GI"
    df "df_A4_zero_L${L}" "df_A4_zero_L${L}" --drugs all --arm A4
  fi
  ;;
frozen)
  # Stage 3: the cost of freezing a trained v5_fixed, at the Stage-2 winner and A1.
  [[ -n "$TOWER" ]] || { echo "set TOWER=<v5_fixed best.pt> for the frozen arms" >&2; exit 2; }
  # A1 was dropped from this stage: it pools the locus set before the drug is
  # seen, so the drug cannot condition feature extraction at all, and it
  # measured worse than the one-hot control (-0.0064 over 55 cells, p=0.002).
  for a in "$ARM"; do
    df "df_T_${a}_L${L}" "df_T_FROZEN_${a}_L${L}" --drugs all --arm "$a" \
      --freeze-tower --tower-weights "$TOWER"
  done
  ;;
repr)
  # The representation comparison at one arm: gene tokens, gene tokens plus a
  # gene-identity one-hot, and the flat 64-dim vector. Run before the held-out
  # arms, since the whole claim for gene tokens is that they score a drug
  # absent from training. Identity is all-zero for a held-out drug whose
  # targets no trained drug shares (every target of EMB, PZA and RIF), so the
  # three are expected to separate per drug, not in a pooled number.
  # genes_dense at this arm is already the insertion stage's I-A2 cell, so it is
  # not repeated here.
  for r in genes_dense_id genes vector; do
    REPR="$r" df "df_R_${r}_L${L}" "df_R_${r}_${ARM}_L${L}" --drugs all --arm "$ARM"
  done
  ;;
features)
  # SUPERSEDED by the `simplify` stage. This ablates blocks of the flat 64-dim
  # `vector` representation, which is not what we would ship -- `genes_dense` is
  # -- and the shuffled-feature control ties the real features on trained drugs,
  # so a trained-drug ablation measures identity memorisation, not biology. Kept
  # runnable for the record; prefer `simplify`, and read held-out cells instead.
  # Stage 4: feature families, by removal from the full 64 dims.
  # Only the 'vector' representation reads --features.
  for f in moa no_class no_target no_site no_pathway no_chem; do
    REPR=vector df "df_F_${f}_L${L}" "df_F_${f}_${ARM}_L${L}" --drugs all --arm "$ARM" \
      --features "$f"
  done
  ;;
heldout)
  # Stage 6: each drug removed from training entirely, then scored from its
  # features. The nearest-trained-classmate baseline is computed in the same run.
  # MOXI runs here at 19 loci on purpose: the WHO locus set would hand it
  # LEVOFLOXACIN's gene list (both map to WHO FQ).
  for d in MOXIFLOXACIN AMIKACIN KANAMYCIN CAPREOMYCIN ETHIONAMIDE \
           RIFAMPICIN ETHAMBUTOL PYRAZINAMIDE ISONIAZID STREPTOMYCIN; do
    df "df_H_${d:0:3}_L${L}" "df_H_${d}_${ARM}_L${L}" --drugs all --arm "$ARM" --hold-out "$d"
  done
  ;;
*)
  sed -n '2,20p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
