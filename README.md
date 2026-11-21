# ABR synthesis: training and evaluation code

This repo predicts antibiotic resistance (R/S, 11 drugs) in *M. tuberculosis* from
genotype. It holds the code for a full training and evaluation run of four models:

| model | entry point | input |
|---|---|---|
| Stacked CNN (MD-CNN topology) | `models/stacked_cnn/train.py`, `models/stacked_cnn/train_multidrug.py` | aligned loci as one-hot channels: DNA, protein, biophysical, regulatory |
| LocusFusion v5_fixed | `models/locusfusion/train.py` | variant tokens from the 19 loci + promoter windows + binding-site proximity |
| GenomeFusion | `models/genomefusion/train.py` | variant tokens over the whole genome (6,776 loci), from the VCFs |
| LASSO | `models/lasso/lasso.py` | L1-logistic on the one-hot alignment |

All four read the same split files and report the same metrics: CV AUC over 5
folds, and a TEST AUC from the best CV fold's model.

`AGENTS.md` lists the protocol facts and known gotchas (label encoding, which
locus sets work with Sai's data, run-to-run nondeterminism). Read it before
changing a runner.

## Data

Sai's curation folder is the source of record. `common/paths.py` points at it by
default: `/project/pi_annagreen_umass_edu/saishradha/project_data_curation`. It
supplies:

- the aligned gene MSAs (`genomic_data/aligned`, 64 loci including the curated 19)
- the phenotypes (`phenotype_data/master_resistance_table.csv`)
- the GenBank reference
- the lineage calls (`BIG_TB_isolates_with_lineages.csv` in her
  `Data-Curation-for-MTB__sm_lineage_aware_sdcnn`)

This repo adds only the inputs her folder doesn't cover:

| input | built by | lives in |
|---|---|---|
| regulatory promoter windows (WHO Table 22, start-codon anchored) | `modalities/regulatory/msa/build_promoter_coords.py` → `modalities/regulatory/msa/submit_msa.py` | `modalities/regulatory/msa/windows/` (tracked); FASTAs in `modalities/regulatory/aligned_atg/` (linked) |
| AlphaFold structures | `modalities/structure/fetch_af_structures.py` | `modalities/structure/alphafold/` (tracked) |
| binding-site distances (LocusFusion proximity channel) | `modalities/structure/binding_sites/build_distances.py` | `modalities/structure/binding_sites/` (tracked) |
| GenomeFusion references (RLC mask, essentiality, Mycobrowser) | `models/genomefusion/refs/fetch_refs.sh` | `models/genomefusion/refs/` (tracked) |
| GenomeFusion partition and token store | `models.genomefusion.partition`, `models.genomefusion.build_tokens` | `models/genomefusion/cache_v3/`, `models/genomefusion/tokens/` (linked) |
| held-out-lineage splits | `common/splits/build_holdout_splits.py` | `outputs/results/splits/` |

`/project` is not mounted on every compute node. To read from a local mirror of
her folder, set `ABR_SAI=<mirror>`. Every path in `common/paths.py` has an `ABR_*`
override.

Link the built inputs into a new clone from the shared workspace:

```bash
SRC=/scratch3/workspace/jacksonmicha_umass_edu-abr_synthesis
ln -s $SRC/data/regulatory_msa/aligned_atg modalities/regulatory/aligned_atg
ln -s $SRC/data/genomefusion_cache_v3 models/genomefusion/cache_v3
ln -s $SRC/data/genomefusion_tokens models/genomefusion/tokens
conda env create -f environment.yml          # abr_env
```

`outputs/` is not tracked, so a new clone has no splits yet. Build them with
`common/splits/build_holdout_splits.py` (below). It reads the lineage CSV from
`/project`, so it needs a node where that mount is available.

## Splits

The splits follow Sai's leave-one-major-lineage-out design. For held-out lineage
L (1–4):

- **test:** isolates whose lineage is exactly L
- **train:** every other isolate with a lineage call
- **excluded:** isolates with an R/S call but no entry in her lineage table
  (3,911 of 21,346 for INH; 4,229 in `MULTIDRUG.csv`)

A (drug, L) cell exists only when train and test each have at least 50 R and 50 S.
Lineages 2 and 4 qualify for 10 drugs; lineages 1 and 3 qualify only for EMB,
INH, PZA, RIF and STR. LEVOFLOXACIN has no feasible cell.

Train is cut into 5 stratified CV folds (seed 42), because the networks early-stop
on a validation fold.

```bash
python common/splits/build_holdout_splits.py      # -> outputs/results/splits/heldout_{1..4}/{DRUG}.csv, MULTIDRUG.csv, summary.csv
```

## Running

Run from the repo root, through SLURM. `job.sbatch` wraps any command: it
activates `abr_env` and logs to `outputs/logs/`. Pass resources on the `sbatch` line.

```bash
mkdir -p outputs/logs
S=outputs/results/splits/heldout_2
GPU="-p gpu --gres=gpu:1 --constraint=vram23 -c 4"

# Stacked CNN: one drug, all four modalities, 19 loci. Paper protocol: 300/30/50.
sbatch $GPU --mem=128G -t 36:00:00 job.sbatch python models/stacked_cnn/train.py --drugs PYRAZINAMIDE \
    --modalities all --split-dir $S --epochs 300 --patience 30 --min-epochs 50 \
    --run-name cnn_L2/sd19 --loci eis embA embB embC ethA ethR fabG1 gid gyrA gyrB inhA katG pncA rpoB rpoC rpsL rrl rrs tlyA
#   per-drug loci: drop --loci.  Locus sets: --locus-set lab64 | who_t12_sai
#   multi-drug: models/stacked_cnn/train_multidrug.py --drugs all --split-file $S/MULTIDRUG.csv ...

# LocusFusion v5_fixed: builds its token cache on first use
sbatch $GPU --mem=32G -t 12:00:00 job.sbatch python -m models.locusfusion.train --drugs PYRAZINAMIDE \
    --split-dir $S --run v5_fixed_L2
sbatch $GPU --mem=48G -t 24:00:00 job.sbatch python -m models.locusfusion.train --drugs all \
    --split-dir $S --run md_v5_fixed_L2

# GenomeFusion. The locus-set arms are listed in models/genomefusion/train.py; --max-hours is required by convention.
sbatch $GPU --mem=48G -t 24:00:00 job.sbatch python -m models.genomefusion.train --drugs PYRAZINAMIDE \
    --split-dir $S --locus-set 19r --max-hours 20 --out outputs/results/genomefusion/gf19r_L2

# LASSO (CPU). --locus-set perdrug | all (the 19) | lab64 | who_t12_sai
sbatch -c 2 --mem=64G -t 12:00:00 job.sbatch python -m models.lasso.lasso --drugs PYRAZINAMIDE \
    --locus-set all --split-dir $S --out outputs/results/lasso/onehot_all_L2
```

DrugFusion is built but untrained, so it is not in the table above and has no
results. Its sweep is staged in `models/drugfusion/submit.sh`, one stage at a
time and a dry run by default (`DRY=1`; `DRY=0` submits). Its tests are CPU-only
and seconds long, so they are safe on a login node, and they run without pytest
because `abr_env` has none — 16 test functions, 24 cases (two run over all five
arms):

```bash
python models/drugfusion/tests/test_drugfusion.py
python -m models.drugfusion.features            # the drug table + collision audit
bash models/drugfusion/submit.sh canary 2       # prints the sbatch lines, submits nothing
```

Notes:

- A drug with no split file for L (see `outputs/results/splits/summary.csv`) has no cell
  for that held-out lineage.
- The whole-genome GenomeFusion arm sits near chance for its first ~20 epochs.
  Keep `--min-epochs` at 50 or more and `--max-hours` generous.
- GenomeFusion inputs, built once and from the VCFs, on CPU:
  - `python -m models.genomefusion.partition`
  - `python -m models.genomefusion.build_tokens --shard $SLURM_ARRAY_TASK_ID --n-shards 16`, as a 16-task array
  - then `--merge --n-shards 16`

## Outputs

| what | where |
|---|---|
| per-drug JSON (CV folds, TEST, config) + `summary.csv` | `outputs/results/<run>/` (CNN), `outputs/results/locusfusion/<run>/`, `outputs/results/genomefusion/<arm>/`, `--out` (LASSO) |
| weights | `outputs/model_weights_{cnn,lf,gf}/` |
| LocusFusion token cache | `outputs/token_cache_lf/` |
| job logs | `outputs/logs/` |

## Layout

```
README.md  AGENTS.md  environment.yml  job.sbatch  .gitignore
common/        shared by every model
  paths.py       every input and output location (each has an ABR_* override)
  bigtb.py       BIG-TB helpers copied verbatim (alpha weights, threshold, DRUG_TO_LOCI)
  paper_style.py figure palette
  training/      CV protocol, early stopping, metrics, checkpoints
  splits/        held-out-lineage split builder
models/        one folder per model: network.py + its runner and model-specific inputs
  stacked_cnn/   network, train (single drug), train_multidrug
  locusfusion/   network, layout, tokenizer, train
  genomefusion/  network, layout, tokenizer, partition, reference, data, build_tokens, train;
                 refs/ (RLC, essentiality, Mycobrowser), cache_v3 and tokens (linked)
  lasso/         lasso
  drugfusion/    features (the 64-dim drug vector), network (drug tower + the five
                 insertion arms A0-A4), train (CV, single-task, held-out-drug and
                 frozen-tower modes), tests, submit.sh, design.md and its notebook.
                 Built; nothing trained or measured yet.
modalities/    one folder per input modality: its loader (modality.py), builders, data and notebook
  loader.py, multidrug.py, base.py, sequences.py, cds.py, biochem.py, who_catalogue.py   shared
  dna/ protein/ biophysical/ regulatory/      the four loader modalities
  regulatory/msa/  promoter-window extraction; aligned_atg (linked)
  structure/       AlphaFold structures + binding_sites/ (LocusFusion proximity channel)
  gene_interaction/  GI parser
  drug/            the drug vector's notebook; the builder is models/drugfusion/features.py
  pathway/ phylogenetics/   notebook-only, not in any model yet
outputs/       everything a run writes (untracked): results/, logs/, model_weights_*/, caches
```

The top-level files: `README.md` and `AGENTS.md` are the entry points,
`environment.yml` defines `abr_env`, `job.sbatch` is submitted from the repo root,
and `.gitignore` has to sit at the root.

## Where things stand right now

```bash
./status.sh                      # in flight, results not yet read, read-out freshness, problems
./status.sh --all --days 14      # include runs whose read-out is already current
watch -c -n 60 './status.sh --color always'
```

Login-node safe: `squeue`, `sacct`, the tail of each job's log and the small
result JSONs. `common/status.py` has the detail; the ETA column extrapolates
from folds that have finished, so early stopping makes it an estimate.
