#!/bin/bash
# The in-silico WHO mutation test. See experiments/insilico_who/README.md.
#
#   bash experiments/insilico_who/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   tests    the standalone suites this experiment owns, CPU            (1 job)
#   cells    rebuild experiments/insilico_who/results/variant_cells.csv (1 job)
#   canary   one drug, two arms, every piece of the harness, GPU        (1 job)
#   score    all eleven checkpoints, all seven arms, GPU                (1 job)
#
# Nothing here trains. `score` reads the `v5_fixed_match_L2` checkpoints and
# scores them again, so it cannot change any existing result; it writes only
# into results/.
#
# DRUGS="PYRAZINAMIDE ETHIONAMIDE" restricts `canary` and `score`.
# ARMS="A,N" restricts the arms.
# DEPEND=<jobid>[:<jobid>...] chains a stage behind another (afterok).
# NICE (default 2000) keeps these below everything else this user has queued.
# Account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
HERE="experiments/insilico_who"
RUN="${RUN:-v5_fixed_match_L2}"
SPLIT="outputs/results/splits/heldout_${L}/MULTIDRUG.csv"
CELLS="$HERE/results/variant_cells.csv"
ARMS="${ARMS:-A,B,C,D,D2,N,F}"
DRUGS="${DRUGS:-all}"

sub() {                       # sub <gpu|cpu> <cores> <mem> <walltime> <name> <args...>
  local kind="$1" cores="$2" mem="$3" tlim="$4" name="$5"; shift 5
  local -a res=()
  if [[ "$kind" == "gpu" ]]; then
    res=(-p gpu --gres=gpu:1 --constraint=vram23)
  fi
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch "${res[@]}" -c "$cores" --mem="$mem" -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

case "$STAGE" in
tests)
  # The login node is too slow for the token-cache suites. No pytest in abr_env.
  sub cpu 4 24G 01:00:00 "iw_tests" bash -c '
    python models/locusfusion/tests/test_insilico_edit.py &&
    python models/locusfusion/tests/test_insilico.py &&
    python modalities/tests/test_who_cells.py &&
    python modalities/tests/test_who_variants.py'
  ;;
cells)
  # Only needed if the catalogue, the geometry or the split changes. The table
  # on disk was built 2026-11-20 (2,368 x 30).
  sub cpu 2 16G 00:30:00 "iw_cells" python -m modalities.who_cells --build \
    --out "$CELLS" --split-file "$SPLIT"
  ;;
canary)
  # Every piece of the harness on one drug before the full run: the rebuild, the
  # cache-slice identity check, the validation threshold, two arms, the splice
  # and the synonymous no-op. PZA has the most arm-A cells (75) and the most
  # real TEST carriers (26), so the faithfulness check has content.
  sub gpu 4 32G 01:00:00 "iw_canary" python -m models.locusfusion.insilico \
    --run "$RUN" --drugs PYRAZINAMIDE --arms "${ARMS_CANARY:-A,N}" \
    --max-isolates 400 --seed 0 --cells "$CELLS" --split-file "$SPLIT" \
    --out "$HERE/results/canary" --device cuda
  ;;
score)
  # One job for everything: eleven checkpoints share one token cache, so the
  # 1.1 GB load and the alignment read happen once and the drugs loop inside.
  sub gpu 4 32G 04:00:00 "iw_score" python -m models.locusfusion.insilico \
    --run "$RUN" --drugs $DRUGS --arms "$ARMS" \
    --max-isolates 400 --max-cells 400 --arm-n 25 --seed 0 \
    --cells "$CELLS" --split-file "$SPLIT" \
    --out "$HERE/results/$RUN" --device cuda
  ;;
*)
  sed -n '2,23p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
