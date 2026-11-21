#!/bin/bash
# Drug generalisation, lineage 2. See experiments/drug_generalisation/README.md.
#
#   bash experiments/drug_generalisation/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   probe      the scoring-time probe on checkpoints that already exist  (1 job)
#   canary     the three NEW code paths, fold 0, 8 epochs                (3 jobs)
#   main       the eight arms, 5 folds                                   (8 jobs)
#   probe-new  the probe again, over this folder's own runs              (1 job)
#   rotate     --rotate-holdout, added 2026-11-20: CANARY=1 (default) is the
#              one-fold canary, CANARY=0 the five-fold arm. ROTATE_K="1 3"
#              adds a second arm with three drugs out per epoch.       (1 job each)
#
# Every training job trains on 17 drugs -- the eleven plus the six held-out
# test drugs of models/drugfusion/extra_drugs.py -- so every one of them must
# see the UPDATED phenotype table. The token cache key hashes that path, so a
# job without it silently builds and reads an eleven-drug cache; `sub` exports
# it rather than leaving it to the submitting shell.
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
HERE="experiments/drug_generalisation"
SPLIT="outputs/results/splits/heldout_${L}/MULTIDRUG.csv"
PHENO="${ABR_PHENOTYPE_CSV:-/home/jacksonmicha_umass_edu/abr_workspace/data/master_resistance_table_updated.csv}"
#: the three extras whose target genes lie outside the 19 loci, so training on
#: them adds labels without handing over the FQ / RIF / ETO rows
WIDE_TRAIN=(PARA-AMINOSALICYLIC_ACID CYCLOSERINE AMOXICILLIN)
#: the eleven-drug checkpoints the probe reads first: ten one-at-a-time
#: held-out runs, plus the canonical model and the one it replaced
OLD_RUNS=(df_H_ISONIAZID_A3_L2 df_H_RIFAMPICIN_A3_L2 df_H_ETHAMBUTOL_A3_L2
          df_H_PYRAZINAMIDE_A3_L2 df_H_STREPTOMYCIN_A3_L2 df_H_KANAMYCIN_A3_L2
          df_H_AMIKACIN_A3_L2 df_H_CAPREOMYCIN_A3_L2 df_H_MOXIFLOXACIN_A3_L2
          df_H_ETHIONAMIDE_A3_L2 df_Z_LEAN_L2 df_Z_NODIST_L2)
#: the baseline is the SHARED run in outputs/, not a copy of it -- see README
NEW_RUNS=(df_TESTDRUGS_L${L} dg_shuf_L${L} dg_abl_class_L${L} dg_abl_chem_L${L}
          dg_abl_genes_L${L} dg_blind_L${L} dg_drop_L${L} dg_wide_L${L})
#: the rotation arms join the probe only once they exist, so `probe-new` can
#: still be run before them
for r in "$HERE"/results/dg_rotate*_L"${L}"; do
  [[ -f "$r/MULTIDRUG.json" ]] && NEW_RUNS+=("$(basename "$r")")
done

[[ -f "$PHENO" ]] || { echo "missing updated phenotype table: $PHENO" >&2; exit 2; }
[[ -f "$SPLIT" ]] || { echo "missing split file: $SPLIT" >&2; exit 2; }

sub() {                       # sub <mem> <walltime> <job-name> <python args...>
  local mem="$1" tlim="$2" name="$3"; shift 3
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  local cmd=(sbatch -p gpu --gres=gpu:1 --constraint=vram23 --mem="$mem" -t "$tlim"
             --nice="$NICE" "${dep[@]}" --job-name="$name"
             --export="ALL,ABR_PHENOTYPE_CSV=$PHENO" job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

df() {                        # df <job-name> <run> <extra args...>
  local name="$1" run="$2"; shift 2
  sub 48G "${TLIM:-16:00:00}" "$name" python -m models.drugfusion.train --drugs all --extra-drugs \
    --split-file "$SPLIT" --out "$HERE/results/$run" --arm A3 --no-distance \
    --drug-repr genes_dense --device cuda "$@"
}

probe() {                     # probe <job-name> <out subdir> <extra args...>
  local name="$1" out="$2"; shift 2
  sub 48G 02:00:00 "$name" python -m models.drugfusion.vector_probe \
    --out "$HERE/results/$out" --device cuda "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

case "$STAGE" in
probe)
  # Trains nothing: the exchange matrix and the block knockouts on the
  # eleven-drug checkpoints. No --phenotype-csv, because those runs were
  # trained on the ORIGINAL table and their token cache is keyed on it.
  probe "dg_probe_old_L${L}" "probe" --runs "${OLD_RUNS[@]}"
  ;;
canary)
  TLIM=01:00:00               # 8 epochs on one fold; the canary before 2026-11-19 took 3:46
  # One short job per NEW code path, on real data, before anything long:
  # block dropout in training, the all-three ablation (u_d constant), and
  # --train-extra. dg_base / dg_shuf use flags that already have runs behind
  # them (dtd_canary2_L2 and df_I_SHUF_A2_L2).
  df "dg_can_drop_L${L}"  "canary_drop_L${L}"  --drug-block-dropout 0.3 "${SHORT[@]}"
  df "dg_can_blind_L${L}" "canary_blind_L${L}" --drug-block-ablate genes,class,chem "${SHORT[@]}"
  df "dg_can_wide_L${L}"  "canary_wide_L${L}"  --train-extra "${WIDE_TRAIN[@]}" "${SHORT[@]}"
  ;;
main)
  # No dg_base arm: `df_TESTDRUGS_L2` (job 2009610) is the same configuration and
  # `models/drugfusion/make_results.py` reads it BY NAME, so a second copy would
  # burn 16 GPU-hours and give the arms a baseline the main read-out cannot see.
  # Submit it with models/drugfusion/auto/submit_test_drugs.sh if it is missing.
  df "dg_shuf_L${L}"      "dg_shuf_L${L}"      --shuffle-features 0
  df "dg_abl_class_L${L}" "dg_abl_class_L${L}" --drug-block-ablate class
  df "dg_abl_chem_L${L}"  "dg_abl_chem_L${L}"  --drug-block-ablate chem
  df "dg_abl_genes_L${L}" "dg_abl_genes_L${L}" --drug-block-ablate genes
  df "dg_blind_L${L}"     "dg_blind_L${L}"     --drug-block-ablate genes,class,chem
  df "dg_drop_L${L}"      "dg_drop_L${L}"      --drug-block-dropout 0.3
  df "dg_wide_L${L}"      "dg_wide_L${L}"      --train-extra "${WIDE_TRAIN[@]}"
  ;;
probe-new)
  # This folder's own runs, which DID train on the updated table.
  probe "dg_probe_new_L${L}" "probe_new" --runs "${NEW_RUNS[@]}" \
    --weights-dir outputs/model_weights_df --phenotype-csv "$PHENO"
  ;;
rotate)
  # --rotate-holdout K: each epoch K of the eleven trained drugs leave the
  # loss, in turn, so no drug has an uninterrupted identity gradient. Its own
  # stage so the eight arms above are not resubmitted. Baseline is the shared
  # df_TESTDRUGS_L2, exactly as for the other arms. K=1 is `dg_rotate_L2`;
  # any other K is `dg_rotate<K>_L2`.
  for k in ${ROTATE_K:-1}; do
    sfx=""; [[ "$k" != "1" ]] && sfx="$k"
    if [[ "${CANARY:-1}" == "1" ]]; then
      TLIM=01:00:00
      # 8 epochs with K=1 sits 8 of the 11 drugs out once each
      df "dg_can_rot${sfx}_L${L}" "canary_rotate${sfx}_L${L}" --rotate-holdout "$k" "${SHORT[@]}"
    else
      df "dg_rotate${sfx}_L${L}" "dg_rotate${sfx}_L${L}" --rotate-holdout "$k"
    fi
  done
  ;;
*)
  echo "usage: bash $0 {probe|canary|main|probe-new|rotate} [lineage]" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
