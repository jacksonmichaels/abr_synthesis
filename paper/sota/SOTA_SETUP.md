# SOTA comparison: setup and feasibility (2026-11-30)

This scopes PAPER_PLAN.md section 3, "Beat SOTA". Everything below was read rather than run: no jobs, installs or downloads.
`SAI` = `/project/pi_annagreen_umass_edu/saishradha/project_data_curation`.
`LAWARE` = `/project/pi_annagreen_umass_edu/saishradha/Data-Curation-for-MTB__sm_lineage_aware_sdcnn` (Sai's BIG-TB repo checkout with the lineage analysis).

## Summary table

| method | inputs | available? | same split as ours? | effort | blocker |
|---|---|---|---|---|---|
| **WHO catalogue rule** (Sai's `heuristic_predictions/`) | per-isolate catalogue match from the VCFs, 2023 2nd ed. | **yes, already computed** for 17,941 isolates | **no training, so any split works.** Covers 100% of L2 and L4 TEST | trivial (done as a check, below) | none. Indels may be unmapped (lower bound) |
| **TB-Profiler** | FASTQ, BAM, FASTA **or VCF** (`profile --vcf`, confirmed in source) | not on the cluster (no module, no env) | no training, so any split works | small: ~18k VCFs, seconds each, CPU array | user must create a conda env or pull a container; one-VCF canary |
| **Mykrobe** | sequencing reads, k-mer genotyping (VCF input **not** confirmed in its docs) | not on the cluster | no training, so any split works | medium, plus a read download | **no reads on the cluster** |
| **MTB++** (Serajian et al., Bioinformatics 2024; Boucher lab, UF) | genome **assembly** (SPAdes). Pretrained RF/LASSO on CRyPTIC 31-mers | code + trained classifiers on GitHub (GPL-3) | pretrained: its own CRyPTIC split. Retraining on ours needs a ~1.2 TB feature matrix and 12-16 nodes of 120-200 GB | high (reads → SPAdes → inference). Retraining is very high | no reads/assemblies. Drug list lacks PZA, STR, CAP |
| **LLMTB** (Testagrose et al., Bioinformatics 2025; **also Boucher lab**) | assemblies → Prokka → 273 genes + intergenic tokens | code on GitHub; weights not stated | pretrained on CRyPTIC. Retraining takes 3×A100 and 128 GB | high | no assemblies. Drug list lacks PZA, STR, CAP |
| **GeneBac** (Wiatrak et al. 2024) | per-gene DNA with variants written in (ref + variant matrix), 100 bp upstream, ≤2,560 bp per gene. Predicts MIC or binary | code + checkpoints at github.com/macwiatrak/GeneBac (per the PDF) | pretrained on CRyPTIC. **Retrainable on our splits from our VCFs/MSAs** | medium: build inputs from VCFs, train binary heads on our folds (GPU) | none hard, only porting effort |
| **Chen 2019 WDNN** (Farhat lab) | binary variant-presence matrix over candidate loci | code location not verified (believed farhat-lab GitHub) | retrainable on our splits | medium: variant matrix from VCFs plus a small MLP | code location unverified |
| **In-lab, BIG-TB DNA** (`SAI/benchmarking/`: Regression_l2, MTB-CNN, SD-CNN, DNABERT_S, Evo2) | Sai's MSAs | yes, aggregate CSVs + saved models | **no: random 80/20 split** | rerun on our splits | no per-isolate predictions saved |
| **In-lab, BIG-TB protein, lineage** (`LAWARE/protein-tasks/...`) | protein one-hot / ESM | aggregate per-split AUC + bootstrap CI | **same held-out lineages** (identical R/S counts for L2, L4) | free to cite as unpaired TEST | protein models only. No per-isolate predictions |

## Recommended shortlist

1. **WHO catalogue rule.** Pair it per isolate with LF now, using Sai's existing calls. Zero compute.
2. **TB-Profiler from VCF.** This is the standard external catalogue tool, and it needs no reads. It also gives a second, better-maintained catalogue implementation (indels, LoF rules) to set beside (1).
3. **In-lab baselines rerun on our holdouts:** L2-regularised logistic regression and SD-CNN, using Sai's code or our stacked CNN/LASSO, which already exist on L2. Her saved runs are on a random split and cannot be paired.
4. **GeneBac retrained on our folds.** This is the one external deep model that can be trained on our isolates and splits without reads. Optional; WDNN is the cheaper alternative of the same kind.
5. **Defer** MTB++, LLMTB and Mykrobe until the user decides on a read download (assemblies needed). If they run, report them as pretrained tools that did not see our splits, with the CRyPTIC overlap stated (below).

## Q1. Sai's `benchmarking/`: which split?

**The DNA benchmarks are a random 80/20 split, not our lineage holdouts.** They cannot be paired.

No saved test-ID file was found, so a direct isolate-ID comparison against `heldout_2` could not be run. The evidence is the code, the counts and the dates:
- **Regression_l2:** `model_training/run_logreg_l2.py:65` is `train_test_split(all_indices, test_size=0.2, random_state=42, stratify=...)`, then `KFold(5, random_state=42)`. Its test AMIKACIN N = 741 (`training_output/updated_results_logreg_1000/merged_test_set_accuracy.csv`); our heldout_2 AMIKACIN TEST N = 1,221. Per drug it saves only `XVal_accuracy.csv`, `test_set_accuracy.csv` and `saved_models/*.model`. There are **no per-isolate predictions**.
- **MTB-CNN** (the MD-CNN): `model_training/run_MDCNN_ccp_crossval.py:201`, `train_test_split(..., random_state=42)`. Outputs are `auc.csv`, `cv_split_*_auc.csv`, `history_*`, `test_set_auc_cv_*.csv` and saved models.
- **SD-CNN:** `model_training/run_SDCNN_ccp_crossval_tf.py:121`, the same random split.
- **DNABERT_S:** `train/transfer_learn/dataloader/dataloader.py:213` and `resistance_classification_*.py`, `StratifiedShuffleSplit(test_size=0.2, random_state=42)`.
- **Evo2:** incomplete. Only AMI/CAP/KAN/STR exist, as fold histories under `training_output/zero_shot/classification_results/evo2/token/`, and the code reuses DNABERT's random split.
- **Heuristics/:** the WHO catalogue rule plus metric notebooks. The rule itself needs no split.
- Dates: almost everything is from 2025, before our lineage splits (2026-10).

**Lineage holdouts in Sai's work exist only for PROTEIN models.** Her DNA tasks (`LAWARE/dna-tasks/{SD-CNN,MDCNN,Regression,DNABERT-2}`) contain no lineage code. The file `LAWARE/protein-tasks/data/latest/lineage_ood_all_train/combined/lineage_holdout_per_split_results.csv` holds aggregate AUC and bootstrap CI per (drug, model, held-out lineage) for cnn/esm/lasso/logreg/ridge/transformer. Its train/test R/S counts match `outputs/results/splits/summary.csv` exactly. For example, isoniazid L2 has train 3867 R / 10111 S and test 1958 R / 1499 S, and amikacin L4 has test 308 R / 1948 S. So it is the same holdout design and cohort. Two differences remain:
- She trains on all of train, with no validation fold.
- There are no per-isolate predictions.

These rows can be cited as an unpaired TEST comparison of protein models only.

Making the in-lab baselines pair with LF means a rerun on `heldout_L/{DRUG}.csv`. Our own stacked CNN and LASSO already do this.

## Q2. `heuristic_predictions/`: the WHO catalogue rule

**Files.** `SAI/heuristic_predictions/isolate_level_mapping.csv` holds R/S letters and `_bin.csv` holds 1/0. They have 17,941 rows, keyed `<New_ID>_variants`, with columns for the 11 drugs. They are built by `SAI/make_vcf-who_map/vcf_who_mapping/` (`mutation_level_mapper.py`, `isolate_level_mapper.py`) against the WHO 2023 catalogue, 2nd edition. Each variant is labelled R (groups 1-2), N/A (group 3) or S (groups 4-5). An isolate's cell is R if any variant is R; otherwise S if any variant is S; otherwise N/A if any is group 3; otherwise blank (no catalogued variant).

**Scoring rule used here:** R if any group 1-2 variant, else not-R. Blank and N/A count as susceptible, which is the standard catalogue rule. Scoring only the cells marked R or S would silently drop isolates that carry no catalogued variant: 55% of L4 isoniazid TEST is blank or N/A.

**Coverage:** every L2 and L4 TEST isolate has a row (0 absent).

**Feasibility check** (not a frozen score). These are TEST AUCs of the binary call (equal to balanced accuracy):

| drug | L2 WHO | L2 LF v5_fixed_match | L4 WHO |
|---|---|---|---|
| AMIKACIN | 0.883 | 0.902 | 0.784 |
| CAPREOMYCIN | 0.865 | 0.899 | 0.797 |
| ETHAMBUTOL | 0.839 | 0.887 | 0.836 |
| ETHIONAMIDE | 0.703 | 0.698 | 0.765 |
| ISONIAZID | 0.949 | 0.970 | 0.934 |
| KANAMYCIN | 0.936 | 0.962 | 0.869 |
| MOXIFLOXACIN | 0.852 | 0.885 | 0.756 |
| PYRAZINAMIDE | 0.857 | 0.905 | 0.896 |
| RIFAMPICIN | 0.956 | 0.970 | 0.957 |
| STREPTOMYCIN | 0.920 | 0.945 | 0.732 |
| macro (10) | **0.876** | **0.902** | 0.832 |

How the comparison was made:
- The LF predictions are from `outputs/results/locusfusion/v5_fixed_match_L2/*_test_predictions.csv`. All TEST isolates joined 1:1, and the labels agreed with the split file (`R = 1 - y`).
- **This pairs per (drug, isolate) already.** Use a paired bootstrap or DeLong.
- A binary call's AUC handicaps the rule against a continuous score, so also report sensitivity and specificity, with LF at its own threshold.

Caveats:
- Sai's `make_vcf-who_map/NOTES.txt` has a TODO "Add who-map code for processing INDELS!", and pooled `<gene>_LoF` rules are not applied. The rule is therefore probably a **lower bound** on the catalogue, which is the case for adding TB-Profiler.
- The catalogue was graded on public isolates that overlap ours, so it is not an out-of-sample baseline in the strict sense. This is standard, but worth one sentence.

## Q3. Raw inputs

- **VCFs are whole-genome.** One raw VCF per isolate is in `/project/pi_annagreen_umass_edu/anna/BIG-TB_v2/isolates/BIG-TB_download_2025_07_01/<New_ID>_variants.vcf`, listed in `SAI/vcf_data/raw_vcf_list.txt` (17,944 lines). Sample: `SAI/vcf_data/test/SAMEA104394579_variants.vcf`.
  - Pilon 1.24 on H37Rv, contig `NC_000962.3`, length 4,411,532.
  - The 1,611 records span positions 1,197–4,404,832.
  - It holds **variant records only**: `bcftools view --types snps,indels,mnps,other` of the Farhat-lab `_full.vcf.gz`. Reference and no-coverage sites are therefore indistinguishable.
  - FORMAT is GT only. There are non-PASS filters (LowCov/Amb/Del) and symbolic `<DUP>` alleles.
- `SAI/vcf_data/big-TB/` and `big-TB_v2/` hold derived `_combinedCodons.vcf` files, which are codon-merged. Use the raw ones for tools. Note that `ls` on `big-TB/` times out because the directory is huge; do not list it.
- **CRyPTIC VCFs:** `SAI/vcf_data/isolate_vcf_cryptic_paths.txt` lists 7,786 files, archived in `isolate_vcf_cryptic.zst`. Only 247 of them match an L2 isolate (220 train, 27 TEST) and 247 an L4 isolate (205 train, 42 TEST), by BioSample ID. They are largely a separate cohort, which matters for the pretrained tools below. ID-namespace matching may undercount.
- **No FASTQ, BAM or assembly was found in the paths inspected.** The VCF headers point at BAMs on Harvard O2 (`/n/data1/hms/dbmi/farhat/rollingDB/...`), which is off-cluster. Sequencing-run accessions exist in `SAI/vcf_data/notebooks/20240320_biosample_search.csv` (BioSample→SRA Run, 26,694 rows), so reads could be fetched from ENA. That is a large download (~0.1–0.5 GB per isolate) and the user's decision.

The consequences for the tools:
- TB-Profiler: **runs from VCF**.
- Mykrobe: **needs reads**.
- MTB++ and LLMTB: **need assemblies**, so reads, then SPAdes at roughly 1 CPU-h per isolate.
- GeneBac and WDNN: **run from VCF.**

## Q4. Tool availability on Unity (checked 2026-11-30)

- `module avail`: **no** tb-profiler, mykrobe, spades, minimap2, kmc or sra-tools. **Present:** `bwa/0.7.17`, `samtools/1.19.2`, `bcftools/1.19`, `gatk/4.5.0.0`, `apptainer` 1.5.5 (`/usr/bin/apptainer`), and conda (miniforge 24.7.1).
- `conda env list`: abr_env, body_mts, make_msa, torch_env, tsgm_env. None contains tb-profiler or mykrobe.
- Getting a tool means either `conda create -n tbprofiler -c bioconda tb-profiler` or `apptainer pull docker://quay.io/biocontainers/tb-profiler:<tag>`. **Either is an install or download for the user to approve.**

## Q5. External candidates in detail

- **TB-Profiler** (GPL-3). Facts:
  - `tb-profiler profile` has a mutually exclusive, required input group: `--read1/-1`, `--bam/-a`, `--fasta/-f`, `--vcf/-v` (from the `tb-profiler` script on GitHub master).
  - The default tbdb names the chromosome `Chromosome`, so rename `NC_000962.3` (done in the skeleton) or rebuild the db with `--seqname`.
  - It gives lineage plus per-drug predictions over its WHO-catalogue-derived db. The db version is to be recorded.
  - No training.
  - Status: **feasible pending a one-VCF canary**. Open questions are how it treats Pilon `Del`/`<DUP>` records and the missing AF/AD fields (issue #345 was a KeyError on `AF`). The skeleton PASS-filters and drops symbolic alleles.
- **Mykrobe.** Its README and wiki pages fetched here did not state the input formats. It is a k-mer genotyper on reads (bioconda/Docker/Singularity). No training. **Blocked on reads.**
- **MTB++.**
  - Authors: Serajian, Marini, Alanko, Noyes, Prosperi, **Boucher** (corresponding author, CISE, University of Florida). **So "Boucher lab" and "MTB++" are one entry**, as PAPER_PLAN assumed.
  - Inference takes an assembly FASTA, runs in under 200 MB and seconds per isolate, and pretrained classifiers are released (GPL-3).
  - Training needed 12–16 nodes at 120–200 GB each and a feature matrix over 1.2 TB. **Retraining on our splits is not realistic.**
  - It was trained on CRyPTIC (6,224 isolates, 13 drugs: AMI, BDQ, CFZ, DLM, EMB, ETO, INH, KAN, LEV, LZD, MXF, RIF, RFB). That covers 7 of our 10 drugs; **no PZA, STR or CAP**.
- **LLMTB.** Testagrose, Pandey, Serajian, Marini, Prosperi, **Boucher**, Bioinformatics 2025: a second Boucher-lab tool. It runs SPAdes assemblies through Prokka to get 273 genes plus intergenic tokens, was trained on CRyPTIC, and covers the same 13 drugs (no PZA/STR/CAP). Inference takes 26 min, 3 GB RAM and 6 GB VRAM. Code is at github.com/ctestagrose/LLMTB; whether the weights are released is not stated. **Blocked on assemblies.**
- **GeneBac** (Wiatrak et al. 2024, `docs/reference_docs/2024.01.03.574022v1.full.pdf`). It writes CRyPTIC variant-matrix variants into the H37Rv gene sequences (100 bp upstream, max 2,560 bp), then applies a CNN plus a gene-interaction GNN. It predicts MIC, with a binary option. Code and checkpoints are at github.com/macwiatrak/GeneBac. **It can be retrained on our splits from our VCFs or Sai's MSAs.** This is the cleanest external deep baseline, but it costs real porting work and GPU time.
- **Chen 2019 WDNN** (EBioMedicine 43:356; Farhat lab). It is a wide-and-deep MLP on binary variant presence over candidate loci (3,601 isolates). It can be retrained on our splits from a VCF variant matrix. The code location was not verified. It is the stacked CNN's own predecessor from the same lab, so its added value over our stacked CNN is modest.
- **Only the catalogue tools (WHO rule, TB-Profiler, Mykrobe) need no training.** Pretrained MTB++ and LLMTB also need no training, but they ignore our holdouts: their TEST AUC on our L2/L4 TEST measures a model trained on CRyPTIC, not one trained on our training lineages. The overlap is small (27/3,619 L2 TEST, 42/9,584 L4 TEST by BioSample ID), so leakage is minor; the protocol mismatch is the issue.

## Q6. BIG-TB Task 2 (Recall@k): definition and an LF-compatible version

**From the paper** (Tasmin et al., sections 2.2.2, 3.2.2 and H.4, Table 5):
- **Unit:** sites, meaning residue or alignment position. For DNA models this is one column of the gapped MSA per gene, `gene_pos` (`map_mar_new.py:create_mutations_column`).
- **Score per site:** per-isolate attributions aggregated over a "explained" pool.
  - The pool is a deduplicated train ∪ test set minus a 10% background capped at 150–160. It is **not** a held-out set.
  - The paper text (H.4) says **max |SHAP| across explained isolates**. The DNA code (`SAI/benchmarking/MTB-CNN/interpretability/utils.py:get_imp_features_by_summary`, `correct_shap_value_shape`) sums |SHAP| over the 5 bases and then takes the **mean |SHAP| across isolates**. **The paper and code disagree;** ask Sai which produced Table 5.
- **Ranking:** global per drug, across all of that drug's loci: one ranked list `important_features_ranked`. It is **not per isolate**.
- **Gold set:** WHO **2023 catalogue (2nd ed.)**, grades **1 (Assoc w R) and 2 (Assoc w R – Interim)**, restricted to variants **observed in the cohort** ("intersectional"). It is built from the VCF→WHO mapping (`compute_true_causal_variant_set`, rows with drug == "R").
- **Metric:** `SAI/benchmarking/SD-CNN/interpretability/map_mar_new.py`.
  - Recall@k = hits in the top k / |relevant variants|. For example, AMI is 3/4 = 0.75, KAN 1/8 = 0.125 and CAP 1/16 = 0.063, which reproduces Table 5.
  - Note that the code's saved column `MAR@k` uses hits / min(k, |relevant|), a different normalisation. The denominator counts unique *variant strings* while hits count *positions*.
  - Primary k is 10. k ∈ {1, 5, 10} is in the code.

**Does it require gradient attribution?**
- BIG-TB's implementation uses DeepSHAP for nonlinear models and LinearExplainer for LR.
- **The metric itself only needs one importance score per site per drug.** Any ranking can be scored, but the result is then "Recall@k under method X", not BIG-TB's number.
- Table 5 values cannot be placed beside ours in any case, because their split and their models differ.

**Proposal for LF (raw outputs from saved weights, no SHAP):**
1. Use the per-drug LF v5_fixed checkpoints. Pool the TRAIN ∪ TEST isolates of the holdout, deduplicated, to mirror BIG-TB's explained set; also report TEST-only.
2. **Reversion effect.** For each isolate and each observed non-reference site, revert that site to H37Rv, re-tokenise, and rescore. The effect is Δ = |logit(P_S) − logit(P_S | site reverted)|. This reuses the `experiments/insilico_who` harness (`models/locusfusion/edit.py`, `insilico.py`, `modalities/who_cells.py`), which already writes edits and splices at catalogue positions.
3. Score each site with max Δ over isolates, and also mean Δ, to match both readings of BIG-TB. Rank globally per drug over the drug's loci.
4. Compute the gold set from `modalities/who_variants.py` (`load_variants(edition="2023_2nd")`, grades 1–2), restricted to sites observed in the pool. Join by genome position, never gene name (fabG1/inhA). Report Recall@10 with BIG-TB's denominator, plus Precision@10.
5. **Use the same ranking for every baseline** (stacked CNN, LASSO, any retrained external model), so the comparison is like for like.
   - For LASSO the same reversion effect applies, or the |coefficient|.
   - The WHO rule and TB-Profiler have no per-site score. They are excluded from Recall@k, or shown as an oracle row (recall 1 by construction).

Cost: the number of observed sites per isolate in 19 loci is small (tens), so this is about (isolates × sites) forward passes per drug. It is a GPU batch job of the same order as `insilico_who`.

## Draft job scripts (not submitted)

- `jobs/tbprofiler_vcf.sbatch` runs a per-chunk array over New_IDs. The steps are PASS-filter, drop symbolic alleles, rename the contig, bgzip/tabix in `$TMPDIR`, then `tb-profiler profile --vcf`. It is resumable, and it exits non-zero on any failure, so a failure does not show as a silent COMPLETED. It runs on 2 CPU, 8 GB, 2 h, and the array is capped at `%10`. Run the canary (`--array=0`, one ID) first.
- `jobs/mykrobe_reads.sbatch` has the same shape on FASTQs and is **BLOCKED** until reads are staged.
- No MTB++/LLMTB skeleton: both need assemblies, which need the read download first. If approved, the chain is ENA fetch → SPAdes (4 CPU / 16 GB / ~1 h per isolate) → `Mtb++.py -f contigs.fa`.

## Needs the user

1. Approve creating a `tbprofiler` conda env or pulling its container. That is the only step between us and an external catalogue tool.
2. Decide whether reads should be downloaded for the TEST isolates (needed for Mykrobe, MTB++ and LLMTB). L2 TEST alone is 3,619 isolates, roughly 0.5–1.5 TB of FASTQ.
3. Ask Sai which aggregator (max or mean |SHAP|) and which Recall denominator produced BIG-TB Table 5. Also ask whether she has per-isolate predictions for the protein lineage runs.
4. Decide whether a GeneBac retrain (or WDNN) is worth the porting time.
5. Housekeeping: `SAI/benchmarking/DNABERT_S/NOTES.txt` contains a plaintext Hugging Face access token in a group-readable file. Tell Sai to revoke it. It is not copied anywhere here.
