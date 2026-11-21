#!/bin/bash
# SUPERSEDED 2026-11-19 by experiments/drug_generalisation/, which runs this as
# its `dg_base_L2` arm (same flags, 5 folds, results inside the experiment
# folder) alongside the shuffled control and the block ablations. Kept because
# the canary it staged (dtd_canary2_L2) is the run referenced there.
#
# DrugFusion with six NEW drugs added as held-out test drugs.
#
#   DRY=0 bash models/drugfusion/auto/submit_test_drugs.sh
#
# The six come from master_resistance_table_updated.csv and are the ones with at
# least 100 labelled isolates in the lineage-2 TEST split (see
# models/drugfusion/extra_drugs.py for the counts and for why the other nine are
# excluded -- bedaquiline has ZERO resistant isolates in the held-out lineage).
#
# Architecture is the canonical one: A3, no distance channels. That matters
# here for a reason beyond accuracy -- with no channel indexed by the drug set,
# the genotype token does not depend on which drugs are in the run, so adding
# six drugs does not invalidate the existing token cache layout. The cache KEY
# still changes (it hashes the drug list and the phenotype path), so a fresh
# cache is built, which took ~85 s last time.
#
# Every one of the six is masked out of the loss on every row and excluded from
# early stopping, so none of them contributes any training signal.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"

DRY="${DRY:-1}"
L="${L:-2}"
RUN="df_TESTDRUGS_L${L}"
PHENO=/home/jacksonmicha_umass_edu/abr_workspace/data/master_resistance_table_updated.csv

[[ -f "$PHENO" ]] || { echo "missing updated phenotype table: $PHENO" >&2; exit 2; }

cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem=48G -t 16:00:00
     --job-name="$RUN" --export="ALL,ABR_PHENOTYPE_CSV=$PHENO"
     job.sbatch python -m models.drugfusion.train
       --split-dir "outputs/results/splits/heldout_${L}"
       --run "$RUN" --drugs all --extra-drugs
       --arm A3 --no-distance --drug-repr genes_dense --device cuda)

if [[ "$DRY" == "1" ]]; then
  printf '[dry] %s\n' "${cmd[*]}"
  echo "(dry run: nothing submitted; set DRY=0 to submit)"
else
  "${cmd[@]}"
fi
