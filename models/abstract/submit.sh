#!/bin/bash
# Submit the abstract models, one stage at a time (models/abstract/README.md).
#
#   bash models/abstract/submit.sh <stage> [held-out lineage]
#
# DRY RUN BY DEFAULT: it prints the sbatch lines and submits nothing. Set DRY=0
# to actually submit. Run the stages in order and read the logs before the next.
#
#   bash models/abstract/submit.sh canary 2     # 1 fold, few epochs: does it train at all
#   bash models/abstract/submit.sh gate 2       # single-task equivalence vs v5_fixed
#   bash models/abstract/submit.sh main 2       # the three models, full CV
#   bash models/abstract/submit.sh shuffle 2    # THE gate: beat your own shuffled fields
#   bash models/abstract/submit.sh gi 2         # graph + the Kresse interaction edges
#   bash models/abstract/submit.sh heldout 2    # each drug removed, scored from its fields
#
# Order by cost, from the design note: metric first (CPU-minutes, 145 numbers),
# then effectfield, and graph only once one of the others has cleared `shuffle`.
# If nothing clears `shuffle`, the ceiling is in the data, not the architecture.
#
# Lineage 2 is the default cell: feasible for 10 of the 11 drugs. LEVOFLOXACIN
# trains but is never testable.
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
MODEL="${MODEL:-}"
SPLIT="outputs/results/splits/heldout_${L}"
GPU=(-p gpu --gres=gpu:1 --constraint=vram23 --mem=48G -t 12:00:00)
# All three take a GPU, INCLUDING the metric model. Its 145 parameters say
# nothing about its cost: being non-parametric is exactly what makes it
# expensive, because it has no compressed representation and so re-reads the
# whole training set every step. Measured per-fold cost of the dominant
# operation, 4 CPU threads, realistic shapes (10,700 bank rows, 4,096 events,
# 11 drugs):
#     metric       12.0 s per batch -> 8.2 min/epoch -> ~27 HOURS on CPU
#     graph        67 ms  per batch -> ~2.3 hours on CPU
#     effectfield  3.8 ms per batch -> ~0.4 hours on CPU
# So the metric model is the one that cannot run on CPU, and the two with far
# more parameters are the ones that could. If the GPU queue is long,
# effectfield and graph are fine on `-p cpu -c 8`; the metric model is not.
# Its knobs if it is still too slow are --bank-sample and --max-events.
CPU=(-p cpu -c 8 --mem=48G -t 08:00:00)

sub() {                       # sub <job-name> <resources...> -- <python args...>
  local name="$1"; shift
  local -a res=()
  while [[ "$1" != "--" ]]; do res+=("$1"); shift; done
  shift
  local cmd=(sbatch "${res[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

ab() {                        # ab <model> <job-name> <run-name> <extra args...>
  local model="$1" name="$2" run="$3"; shift 3
  local -a res=("${GPU[@]}") dev=(--device cuda)
  # CPUONLY=1 forces the cheap two onto the cpu partition when gpu is busy
  if [[ "${CPUONLY:-0}" == "1" && "$model" != "metric" ]]; then
    res=("${CPU[@]}"); dev=(--device cpu)
  fi
  sub "$name" "${res[@]}" -- python -m models.abstract.train --model "$model" \
    --split-dir "$SPLIT" --run "$run" "${dev[@]}" "$@"
}

models() { [[ -n "$MODEL" ]] && echo "$MODEL" || echo "metric effectfield graph"; }

case "$STAGE" in
canary)
  # One fold, few epochs: proves each model trains, writes its JSON and costs
  # what we think. Read the logs before anything else.
  for m in $(models); do
    ab "$m" "ab_canary_${m:0:2}_L${L}" "ab_canary_${m}_L${L}" --drugs all \
      --folds 0 --epochs 20 --min-epochs 5 --patience 5
  done
  ;;
gate)
  # Single-task equivalence: the identical architecture on one drug's rows,
  # against v5_fixed on the same folds (PZA 0.9573, ETO 0.8376 at lineage 2).
  # A model that cannot reproduce the per-drug model is not readable as a
  # multi-drug one.
  for m in $(models); do
    for d in PYRAZINAMIDE ETHIONAMIDE; do
      ab "$m" "ab_S1_${m:0:2}_${d:0:3}_L${L}" "ab_S1_${m}_L${L}" --drugs "$d"
    done
  done
  ;;
main)
  for m in $(models); do
    ab "$m" "ab_${m:0:2}_L${L}" "ab_${m}_L${L}" --drugs all
  done
  ;;
shuffle)
  # The gate this whole exercise exists for. Each model against ITS OWN
  # shuffled drug fields, submitted in the same batch as the real arm so the
  # two are never compared across a code change. DrugFusion fails this:
  # I-SHUF 0.9135 vs A2 0.9136.
  for m in $(models); do
    ab "$m" "ab_SHUF_${m:0:2}_L${L}" "ab_SHUF_${m}_L${L}" --drugs all --shuffle-fields 0
  done
  ;;
gi)
  # The graph with the Kresse interaction edges filled in, against the same
  # graph with them zeroed (that is `main`). Needs the parse:
  #   python -m modalities.gene_interaction.parse_gi
  GI="${GI:-gi1}"
  ab graph "ab_GI_${GI}_L${L}" "ab_graph_${GI}_L${L}" --drugs all --gi-bias "$GI"
  ;;
heldout)
  # Each drug removed from training entirely, then scored from its fields.
  # The nearest-trained-drug baseline is computed in the same run.
  [[ -n "$MODEL" ]] || { echo "set MODEL=<model> for the held-out arms" >&2; exit 2; }
  for d in MOXIFLOXACIN AMIKACIN KANAMYCIN CAPREOMYCIN ETHIONAMIDE \
           RIFAMPICIN ETHAMBUTOL PYRAZINAMIDE ISONIAZID STREPTOMYCIN; do
    ab "$MODEL" "ab_H_${MODEL:0:2}_${d:0:3}_L${L}" "ab_H_${d}_${MODEL}_L${L}" \
      --drugs all --hold-out "$d"
  done
  ;;
*)
  sed -n '2,20p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
