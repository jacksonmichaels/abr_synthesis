#!/bin/bash
# Lean ablations, lineage 2. See experiments/lean_ablations/README.md.
#
#   bash experiments/lean_ablations/submit.sh <stage> [lineage]
#
# DRY RUN BY DEFAULT: prints the sbatch lines and submits nothing. DRY=0 submits.
#
#   canary    the two NEW code paths, fold 0, 8 epochs                    (2 jobs)
#   codebook  lean + codebook, lean - locus_emb, and both                 (3 jobs)
#   stack     lean - stage 2, lean - drug-tower transformer, and both     (3 jobs)
#   genomepos lean + locus-level genome position after the FiLM           (1 job)
#   control   the same with the loci's positions permuted                 (1 job)
#   main      codebook + stack + genomepos                                (7 jobs)
#
# Every arm is the canonical model (df_Z_LEAN_L2: A3, no distance channels,
# shared locus encoder, no keyed summary norm) plus ONE change, on the same
# eleven drugs, split and protocol, so its (fold, drug) cells pair with it.
#
# DEPEND=<jobid>[:<jobid>...] chains a stage behind the canaries (afterok).
# NICE (default 2000) keeps these behind everything else already queued.
# Partition `gpu`, account pi_annagreen_umass_edu (job.sbatch).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

STAGE="${1:-}"
L="${2:-2}"
DRY="${DRY:-1}"
NICE="${NICE:-2000}"
HERE="experiments/lean_ablations"
SPLIT="outputs/results/splits/heldout_${L}"
#: the flags that ARE df_Z_LEAN_L2 (870,401 parameters, token width 49)
LEAN=(--arm A3 --no-distance --locus-encoder shared --summary-norm none)

[[ -d "$SPLIT" ]] || { echo "missing split dir: $SPLIT" >&2; exit 2; }

sub() {                       # sub <walltime> <job-name> <python args...>
  local tlim="$1" name="$2"; shift 2
  local -a dep=()
  [[ -n "${DEPEND:-}" ]] && dep=(--dependency="afterok:${DEPEND}")
  # the eleven-drug runs read the ORIGINAL phenotype table, as df_Z_LEAN_L2 did;
  # the token cache key hashes that path, so a shell left over from a 17-drug
  # experiment must not hand its ABR_PHENOTYPE_CSV to these jobs
  local cmd=(env -u ABR_PHENOTYPE_CSV sbatch -p gpu --gres=gpu:1 --constraint=vram23
             --mem=32G -t "$tlim" --nice="$NICE" "${dep[@]}" --job-name="$name"
             job.sbatch "$@")
  if [[ "$DRY" == "1" ]]; then echo "[dry] ${cmd[*]}"; else "${cmd[@]}"; fi
}

la() {                        # la <run> <extra args...>
  local run="$1"; shift
  sub "${TLIM:-12:00:00}" "${run}_L${L}" python -m models.drugfusion.train --drugs all \
    --split-dir "$SPLIT" --out "$HERE/results/${run}_L${L}" --drug-repr genes_dense \
    --device cuda "${LEAN[@]}" "$@"
}

SHORT=(--folds 0 --epochs 8 --min-epochs 2 --patience 4)

codebook() {
  la la_codebook          --null-token codebook
  la la_nolocemb          --locus-emb none
  la la_codebook_nolocemb --null-token codebook --locus-emb none
}
stack() {
  la la_nofuse            --fusion-layers 0
  la la_noenc             --drug-encoder 0
  la la_nofuse_noenc      --fusion-layers 0 --drug-encoder 0
}
genomepos() {
  la la_genomepos         --genome-pos post_film
}

case "$STAGE" in
canary)
  # One short job per NEW code path on real data. --null-token codebook,
  # --fusion-layers 0 and --drug-encoder 0 all have finished runs behind them.
  # The genome-position canary also proves the node can read the GenBank the
  # locus positions come from.
  TLIM=01:00:00
  la canary_nolocemb  --null-token codebook --locus-emb none "${SHORT[@]}"
  la canary_genomepos --genome-pos post_film "${SHORT[@]}"
  ;;
codebook)  codebook ;;
stack)     stack ;;
genomepos) genomepos ;;
control)
  # At 19 loci the position features have rank 19, so `post_film` can express
  # any per-locus vector. This arm has the same capacity and no true position.
  la la_genomepos_shuf    --genome-pos post_film_shuffled
  ;;
main)      codebook; stack; genomepos ;;
*)
  sed -n '2,22p' "$0" >&2
  exit 2
  ;;
esac

[[ "$DRY" == "1" ]] && echo "(dry run: nothing submitted; set DRY=0 to submit)" || true
