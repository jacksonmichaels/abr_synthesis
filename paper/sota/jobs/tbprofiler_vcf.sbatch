#!/bin/bash
# DRAFT, NOT SUBMITTED. TB-Profiler from the existing per-isolate Pilon VCFs (no reads needed).
#
# Prerequisites (user decisions; nothing here installs or downloads):
#   1. A tb-profiler binary: either a conda env the user creates
#      (`conda create -n tbprofiler -c bioconda -c conda-forge tb-profiler`) or an
#      apptainer image pulled by the user (docker://quay.io/biocontainers/tb-profiler:<tag>).
#      Set TBP to the command, e.g. TBP="apptainer exec $IMG tb-profiler".
#   2. Its database. The default tbdb names the chromosome "Chromosome"; our VCFs use
#      NC_000962.3. This script renames the contig per VCF (bcftools annotate --rename-chrs).
#   3. ID list: one New_ID per line (e.g. every TEST + train isolate of heldout_2/4 MULTIDRUG.csv).
#      Split into chunks of ~200 IDs: split -l 200 -d ids.txt chunks/ids_
#
# Canary first: --array=0 on a chunk of ONE id, read the JSON, then the full array.
#
#   sbatch --array=0 paper/sota/jobs/tbprofiler_vcf.sbatch            # canary
#   sbatch --array=0-89%10 paper/sota/jobs/tbprofiler_vcf.sbatch      # ~17.9k isolates / 200
#
#SBATCH --account=pi_annagreen_umass_edu
#SBATCH --job-name=sota_tbprofiler_vcf
#SBATCH --output=outputs/logs/%x-%A_%a.out
#SBATCH --error=outputs/logs/%x-%A_%a.err
#SBATCH -p cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 02:00:00
set -euo pipefail
echo "host $(hostname)  $(date)  job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-}"
cd "${SLURM_SUBMIT_DIR:-.}"

module load bcftools/1.19 samtools/1.19.2   # bgzip/tabix come with htslib via these
module list 2>&1 || true

TBP="${TBP:-tb-profiler}"
command -v ${TBP%% *} >/dev/null || { echo "FAILED: tb-profiler not available (set TBP); no install here"; exit 1; }
$TBP version || true

VCF_DIR="${VCF_DIR:-/project/pi_annagreen_umass_edu/anna/BIG-TB_v2/isolates/BIG-TB_download_2025_07_01}"
CHUNK_DIR="${CHUNK_DIR:-paper/sota/tbprofiler/chunks}"
OUT="${OUT:-paper/sota/tbprofiler/results}"          # small JSON per isolate; keep under the repo
WORK="${TMPDIR:-/tmp}/tbp_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"   # staging off /project
mkdir -p "$OUT" "$WORK"
trap 'rm -rf "$WORK"' EXIT

echo "NC_000962.3 Chromosome" > "$WORK/chr.map"
CHUNK=$(printf "%s/ids_%02d" "$CHUNK_DIR" "${SLURM_ARRAY_TASK_ID:-0}")
test -s "$CHUNK" || { echo "FAILED: missing chunk $CHUNK"; exit 1; }

n_ok=0; n_fail=0
while read -r ID; do
  [ -z "$ID" ] && continue
  [ -s "$OUT/results/${ID}.results.json" ] && { n_ok=$((n_ok+1)); continue; }   # resumable
  SRC="$VCF_DIR/${ID}_variants.vcf"
  if ! timeout 60 test -s "$SRC"; then echo "MISSING $ID"; n_fail=$((n_fail+1)); continue; fi
  # PASS-only, drop symbolic <DUP>/IMPRECISE records, rename contig, bgzip + index
  timeout 120 bcftools view -f PASS -e 'ALT~"<"' "$SRC" \
    | bcftools annotate --rename-chrs "$WORK/chr.map" -Oz -o "$WORK/${ID}.vcf.gz"
  tabix -p vcf "$WORK/${ID}.vcf.gz"
  if $TBP profile --vcf "$WORK/${ID}.vcf.gz" -p "$ID" --dir "$OUT" --txt \
        --threads "${SLURM_CPUS_PER_TASK:-1}"; then
    n_ok=$((n_ok+1))
  else
    echo "FAILED $ID"; n_fail=$((n_fail+1))
  fi
  rm -f "$WORK/${ID}".vcf.gz*
done < "$CHUNK"

echo "ok=$n_ok failed=$n_fail  $(date)"
[ "$n_fail" -eq 0 ] || exit 1
