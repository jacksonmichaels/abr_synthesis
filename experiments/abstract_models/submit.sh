#!/bin/bash
# The abstract models on CPU, lineage 2. See experiments/abstract_models/README.md.
#
#   bash experiments/abstract_models/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary   1 fold, 20 epochs      -- does it train at all, and what does it cost
#   main     effectfield + graph    -- full 5-fold CV
#   shuffle  the same two, with the drug fields permuted across drugs -- THE gate
#
# CPU ONLY, on purpose. Measured cost of the dominant op at realistic per-fold
# shapes (4 threads): effectfield 3.8 ms/batch -> ~0.4 h for the full 5-fold
# run, graph 67 ms/batch -> ~2.3 h. Both are upper bounds: early stopping
# (patience 30) normally cuts well below the 300-epoch ceiling.
#
# The THIRD model, `metric`, is deliberately absent. It is 145 parameters and
# ~27 HOURS on CPU, because being non-parametric means it re-reads the whole
# bank every step. It needs a GPU; run it from models/abstract/submit.sh.
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
HERE="experiments/abstract_models"
SPLIT="outputs/results/splits/heldout_${L}"
# 8 cores, 32G: the token set is ~1.7 GB in RAM and the models are small.
RES=(-p cpu -c 8 --mem=32G)

# DEPEND=<jobid> chains a stage behind a canary: `--dependency=afterok` means
# the full runs never start if the canary failed, so a bug costs one short job
# instead of four long ones. SLURM does the waiting; nothing here polls.
ab() {                        # ab <model> <walltime> <job-name> <run> <extra...>
  local model="$1" tlim="$2" name="$3" run="$4"; shift 4
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch "${RES[@]}" -t "$tlim" "${dep[@]}" --job-name="$name" job.sbatch
             python -m models.abstract.train --model "$model" --drugs all
             --split-dir "$SPLIT" --out "$HERE/results/$run" --device cpu "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

case "$STAGE" in
canary)
  ab effectfield 01:00:00 "abc_ef_L${L}" "canary_effectfield_L${L}" \
    --folds 0 --epochs 20 --min-epochs 5 --patience 5
  ab graph       02:00:00 "abc_gr_L${L}" "canary_graph_L${L}" \
    --folds 0 --epochs 20 --min-epochs 5 --patience 5
  ;;
main)
  ab effectfield 06:00:00 "ab_ef_L${L}" "effectfield_L${L}"
  ab graph       12:00:00 "ab_gr_L${L}" "graph_L${L}"
  ;;
main-ef)
  ab effectfield 06:00:00 "ab_ef_L${L}" "effectfield_L${L}"
  ab effectfield 06:00:00 "abs_ef_L${L}" "shuffle_effectfield_L${L}" --shuffle-fields 0
  ;;
main-gr)
  ab graph 12:00:00 "ab_gr_L${L}" "graph_L${L}"
  ab graph 12:00:00 "abs_gr_L${L}" "shuffle_graph_L${L}" --shuffle-fields 0
  ;;
shuffle)
  # Each model against ITS OWN shuffled drug fields, submitted alongside the
  # real arm so the two are never compared across a code change. This is the
  # gate DrugFusion fails: I-SHUF 0.9135 vs A2 0.9136.
  ab effectfield 06:00:00 "abs_ef_L${L}" "shuffle_effectfield_L${L}" --shuffle-fields 0
  ab graph       12:00:00 "abs_gr_L${L}" "shuffle_graph_L${L}" --shuffle-fields 0
  ;;
*)
  sed -n '2,20p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
