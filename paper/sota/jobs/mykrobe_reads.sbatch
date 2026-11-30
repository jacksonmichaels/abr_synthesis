#!/bin/bash
# DRAFT, NOT SUBMITTED, BLOCKED: Mykrobe genotypes from sequencing READS (k-mers).
# No reads or BAMs exist on the cluster (see ../SOTA_SETUP.md, "Raw inputs"). It runs only
# after the user approves fetching FASTQs from ENA for the TEST isolates (run accessions in
# Sai's vcf_data/notebooks/20240320_biosample_search.csv). Nothing here downloads or installs.
#
# Inputs: READS_DIR/<New_ID>/*.fastq.gz on /scratch (HPC workspace), one chunk file of
# New_IDs per array task, as in tbprofiler_vcf.sbatch.
#
#   sbatch --array=0 paper/sota/jobs/mykrobe_reads.sbatch        # canary
#
#SBATCH --account=pi_annagreen_umass_edu
#SBATCH --job-name=sota_mykrobe
#SBATCH --output=outputs/logs/%x-%A_%a.out
#SBATCH --error=outputs/logs/%x-%A_%a.err
#SBATCH -p cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 02:00:00
set -euo pipefail
echo "host $(hostname)  $(date)  job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-}"
cd "${SLURM_SUBMIT_DIR:-.}"
module list 2>&1 || true

MYK="${MYK:-mykrobe}"
command -v ${MYK%% *} >/dev/null || { echo "FAILED: mykrobe not available (set MYK); no install here"; exit 1; }
$MYK --version || true

READS_DIR="${READS_DIR:?set READS_DIR to the staged FASTQ root on /scratch}"
CHUNK_DIR="${CHUNK_DIR:-paper/sota/mykrobe/chunks}"
OUT="${OUT:-paper/sota/mykrobe/results}"
mkdir -p "$OUT"
CHUNK=$(printf "%s/ids_%02d" "$CHUNK_DIR" "${SLURM_ARRAY_TASK_ID:-0}")

n_fail=0
while read -r ID; do
  [ -z "$ID" ] && continue
  [ -s "$OUT/${ID}.json" ] && continue
  shopt -s nullglob; FQ=("$READS_DIR/$ID"/*.fastq.gz); shopt -u nullglob
  [ "${#FQ[@]}" -gt 0 ] || { echo "MISSING $ID"; n_fail=$((n_fail+1)); continue; }
  $MYK predict --sample "$ID" --species tb --format json \
      --seq "${FQ[@]}" --threads "${SLURM_CPUS_PER_TASK:-1}" \
      --tmp "${TMPDIR:-/tmp}/myk_${ID}" --output "$OUT/${ID}.json" \
    || { echo "FAILED $ID"; n_fail=$((n_fail+1)); }
done < "$CHUNK"
echo "failed=$n_fail  $(date)"
[ "$n_fail" -eq 0 ] || exit 1
