#!/bin/bash
# Binding-site distance as the WHOLE drug representation, lineage 2.
# See experiments/drug_arbitrary/README.md -- read section 1 before stage
# `heldout`, which is staged and NOT recommended.
#
#   bash experiments/drug_arbitrary/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary   the new code path on real data, fold 0, 8 epochs            (3 jobs)
#   main     the three eleven-drug arms, 5 folds                         (3 jobs)
#   heldout  the 17-drug verification -- ~38 GPU-h to confirm arithmetic
#            that models/drugfusion/tests/test_distance_only.py already
#            proves without a GPU. Here so the decision to skip it is
#            recorded next to the command.                               (2 jobs)
#
# Every arm is `--drug-block-ablate genes,class,chem`, so `u_d` is constant and
# the only drug input left is the genotype token's site-proximity channel. That
# channel is a drug input ONLY under `--prox-mode single`; under the default
# `per_drug` every drug's channel sits in every token and the run is the
# drug-blind floor. da_blind_floor is that floor on purpose, via --no-distance.
#
# Single distance makes stage 1 run per (isolate, drug): 114.7 s/epoch against
# the lean model's 16.3, so the two `single` arms get 24 h and the floor 6 h.
#
# Stage `heldout` trains on 17 drugs, so it must see the UPDATED phenotype
# table: the token cache key hashes that path and a job without it silently
# builds and reads an eleven-drug cache. `sub` exports it rather than leaving it
# to the submitting shell.
#
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canaries (afterok).
# NICE (default 3000) keeps these behind everything else already queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-3000}"
HERE="experiments/drug_arbitrary"
SPLIT="outputs/results/splits/heldout_${L}/MULTIDRUG.csv"
PHENO="${ABR_PHENOTYPE_CSV:-/home/jacksonmicha_umass_edu/abr_workspace/data/master_resistance_table_updated.csv}"
#: every arm ablates all three drug blocks; the distance channel is the whole
#: drug representation, so this is not optional per arm
ABLATE=(--drug-block-ablate genes,class,chem)

[[ -f "$SPLIT" ]] || { echo "missing split file: $SPLIT" >&2; exit 2; }

sub() {                       # sub <walltime> <job-name> <python args...>
  local tlim="$1" name="$2"; shift 2
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem=48G -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name"
             --export="ALL,ABR_PHENOTYPE_CSV=$PHENO" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

df() {                        # df <walltime> <job-name> <run> <extra args...>
  local tlim="$1" name="$2" run="$3"; shift 3
  sub "$tlim" "$name" python -m models.drugfusion.train --drugs all \
    --split-file "$SPLIT" --out "$HERE/results/$run" --arm A3 \
    --drug-repr genes_dense "${ABLATE[@]}" --device cuda "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
canary)
  # One short job per code path, on real data, before anything long:
  #   * single distance with every drug block ablated -- the arm. Its log must
  #     print "distance rows: 10 distinct over 11 drugs" and its JSON's
  #     drug_input.conditioned_by must be the site_proximity channel ALONE.
  #   * the same with the rows permuted -- the log prints the shuffle map.
  #   * the floor, which must report conditioned_by == [].
  df 02:00:00 "da_can_dist_L${L}"  "canary_dist_L${L}"  --prox-mode single "${SHORT[@]}"
  df 02:00:00 "da_can_shuf_L${L}"  "canary_shuf_L${L}"  --prox-mode single \
      --shuffle-distance 0 "${SHORT[@]}"
  df 01:00:00 "da_can_floor_L${L}" "canary_floor_L${L}" --no-distance "${SHORT[@]}"
  ;;
main)
  # The experiment and its two references. df_A3_1dist_L2 (single distance PLUS
  # the full drug vector) and df_Z_LEAN_L2 (no distance, full vector) already
  # exist in outputs/results/drugfusion/ and are NOT re-run: readout.py reads
  # them by name, so one copy serves this folder and the main read-out, and the
  # arms are paired against the same reference rather than a second training
  # run with its own ~0.002 drift.
  df 24:00:00 "da_dist_only_L${L}"   "da_dist_only_L${L}"   --prox-mode single
  df 24:00:00 "da_dist_shuf_L${L}"   "da_dist_shuf_L${L}"   --prox-mode single \
      --shuffle-distance 0
  df 06:00:00 "da_blind_floor_L${L}" "da_blind_floor_L${L}" --no-distance
  ;;
heldout)
  # NOT RECOMMENDED -- README section 1. With --extra-drug-sites, OFLOXACIN
  # reads LEVOFLOXACIN's distance row BIT-IDENTICALLY (a site is defined by its
  # residues on a locus, so every drug binding it reads the same numbers), and
  # likewise RIFABUTIN/RIFAMPICIN and PROTHIONAMIDE/ETHIONAMIDE; PAS,
  # cycloserine and amoxicillin have no site in the 19 loci and get no distance
  # at all. So each of the six is pinned to the classmate substitute or to the
  # drug-blind floor with difference EXACTLY zero, for any weights, and the
  # never-trained gate is undefined rather than failed. The 17-drug floor is
  # experiments/drug_generalisation/results/dg_blind_L2 and is not re-run.
  echo "# heldout: ~38 GPU-h to confirm arithmetic test_distance_only.py already proves." >&2
  echo "# Read experiments/drug_arbitrary/README.md section 1 first." >&2
  [[ -f "$PHENO" ]] || { echo "missing updated phenotype table: $PHENO" >&2; exit 2; }
  df 36:00:00 "da_dist_only_17_L${L}" "da_dist_only_17_L${L}" --extra-drugs \
      --extra-drug-sites --prox-mode single
  df 36:00:00 "da_dist_shuf_17_L${L}" "da_dist_shuf_17_L${L}" --extra-drugs \
      --extra-drug-sites --prox-mode single --shuffle-distance 0
  ;;
*)
  echo "usage: bash $0 {canary|main|heldout} [lineage]" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
