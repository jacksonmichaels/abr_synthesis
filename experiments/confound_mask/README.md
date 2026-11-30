# confound_mask

**Question.** How much of each model's score comes from reading the resistance
loci of a *different* drug? Resistance is correlated across drugs through
treatment history, so a model can score rifampicin from `katG`. Hide those loci
and see what is left, for GenomeFusion (19 loci and whole genome) and
LocusFusion as per-drug specialists, and for DrugFusion as one model for all
drugs, under the same rule.

## The rule (`modalities/confound.py`)

A locus is hidden from drug *d* when it is a known resistance gene for another
drug and not for *d*.

- **Known resistance gene** = Big-TB `DRUG_TO_LOCI` ∪ WHO 2023 Table 21 tier 1+2.
  Nothing is learned from the phenotypes.
- **Another drug** = the other modelled drugs plus every further Table-21 drug
  (bedaquiline, linezolid, clofazimine, delamanid).
- On the genome partition a hidden gene takes with it the loci that carry its
  WHO Table-22 regulatory region, unless that locus is also the drug's own
  (`models.genomefusion.train.confound_loci`).

What it leaves, measured on the real partition (`cache_v3`):

| drug | kept of the 19 | 19r kept (of 44) | genome hidden (of 6,776) |
|---|---|---|---|
| ISONIAZID | fabG1 inhA katG | 8 | 122 |
| RIFAMPICIN | rpoB rpoC | 4 | 127 |
| ETHAMBUTOL | embA embB embC | 7 | 132 |
| PYRAZINAMIDE | pncA | 3 | 136 |
| STREPTOMYCIN | gid rpsL rrs | 7 | 136 |
| KANAMYCIN | eis rrs | 5 | 139 |
| AMIKACIN | eis rrs | 5 | 139 |
| CAPREOMYCIN | rrl rrs tlyA | 9 | 136 |
| LEVOFLOXACIN | gyrA gyrB | 4 | 139 |
| MOXIFLOXACIN | gyrA gyrB | 4 | 139 |
| ETHIONAMIDE | ethA ethR fabG1 inhA | 7 | 139 |

Every one of the 19 is some drug's resistance gene, so the masked 19 is the
drug's own loci. PPE35 (pyrazinamide tier 2) is inside the RLC mask and has no
locus.

## How each model applies it

| model | how | flag |
|---|---|---|
| LocusFusion v5_fixed, one model per drug | the hidden loci are dropped from the locus axis (tokens and promoter window) | `models.locusfusion.train --mask-confounders` |
| GenomeFusion, one model per drug | the hidden loci are removed from the locus set | `models.genomefusion.train --mask-confounders` |
| DrugFusion, one model for all drugs | a `(drug, locus)` mask: the hidden loci are removed as attention keys from the across-locus stage and the readout (A3), or from the latent read (A6), separately for each drug | `models.drugfusion.train[_genome] --mask-confounders` |

DrugFusion's within-locus stage is shared and runs once per isolate; a hidden
locus still serves the drugs that own it, and cannot move the logit of a drug
it is hidden from (tested on both towers,
`models/drugfusion/tests/test_confound_mask.py`).

## Arms (lineage 2 held out)

Specialists train on `heldout_2/MULTIDRUG.csv`, as `v5_fixed_match_L2` does, so
their folds are DrugFusion's.

| run | model | locus set | mask | status |
|---|---|---|---|---|
| `outputs/results/locusfusion/v5_fixed_match_L2` | LocusFusion × 11 | 19 | no | exists |
| `lf_mask_L2` | LocusFusion × 11 | 19 | yes | to run |
| `outputs/results/drugfusion/df_Z_NODIST_L2` | DrugFusion A3, LF tower | 19 | no | exists |
| `df_mask_A3_L2` | DrugFusion A3, LF tower | 19 | yes | to run |
| `gf19r_L2` | GenomeFusion × 11 | 19r | no | to run |
| `gf19r_mask_L2` | GenomeFusion × 11 | 19r | yes | to run |
| `drug_latent_read/results/gf19r_{A3,A6}_L2` | DrugFusion A3 / A6, GF tower | 19r | no | exists |
| `dfg19r_mask_{A3,A6}_L2` | DrugFusion A3 / A6, GF tower | 19r | yes | to run |
| `gf_genome_L2` | GenomeFusion × 11 | genome | no | to run |
| `gf_genome_mask_L2` | GenomeFusion × 11 | genome | yes | to run |
| `dfg_genome_A6_L2` | DrugFusion A6, GF tower | genome | no | to run (existing run is fold 0 only) |
| `dfg_genome_mask_A6_L2` | DrugFusion A6, GF tower | genome | yes | to run |

63 jobs with the canaries. Rough cost from the earlier runs: ~200 GPU-h for the
22 whole-genome specialists (the earlier 11-drug genome grid was 103 GPU-h),
~40 GPU-h for the two whole-genome DrugFusion runs (150 s/epoch on fold 0),
~25 GPU-h for everything at 19 loci.

## Decided before running

- **Cells.** (drug, fold) cells, LEVOFLOXACIN excluded, exact paired Wilcoxon,
  Hodges-Lehmann, Holm; |HL| under ~0.002 is run-to-run drift. Runs pair on
  (drug, fold) when their split files agree. `val_ids_sha1` is reported as a
  count of matching cells, not required: a specialist's hash covers the
  isolates labelled for its drug and DrugFusion's the whole fold, so across the
  two kinds the hashes differ by construction.
- **Cost of the mask**, per model: masked − unmasked. This is the size of the
  confounded signal that model was using.
- **GenomeFusion against DrugFusion under the mask**, at a matched locus set:
  `gf19r_mask` against `dfg19r_mask_A3` / `_A6`, and `gf_genome_mask` against
  `dfg_genome_mask_A6`. The LocusFusion-tower pair (`lf_mask` against
  `df_mask_A3`) is the same comparison on the dense 19-locus input.
- **Whole-genome runs are not judged before epoch 30**, and a run cut by
  `--max-hours` (`complete: false`) is reported as incomplete, not pooled.

## What the mask does not remove

- Cross-resistance through a shared gene: `rrs` stays for all four injectables,
  `inhA`/`fabG1` for isoniazid and ethionamide, and the two fluoroquinolones
  share one mask.
- Lineage and other genome-wide markers of co-resistance. The whole-genome
  input still has ~6,640 loci that are nobody's catalogued resistance gene.
- Promoters of a hidden gene that WHO Table 22 does not delimit; only
  catalogued regulatory loci follow their gene.
- At 19r the masked input is 3-9 loci, so the mask and "fewer loci" are the same
  intervention there.

## Running it

```bash
python models/drugfusion/tests/test_confound_mask.py      # CPU, synthetic
bash experiments/confound_mask/submit.sh canary 2         # dry run; DRY=0 submits
DEPEND=<canary ids, colon-separated> DRY=0 bash experiments/confound_mask/submit.sh lf 2
# then: df, gf19r, genome
```

Results land in `results/<run>/<DRUG or MULTIDRUG>.json` (+ test predictions);
weights in `outputs/model_weights_{lf,gf,df}/<run>/`.

Read-out: `readout.py` (frames + statistics), `figures.py`, and
`make_notebook.py` -> `results.ipynb`, which is safe to re-execute as jobs land:

```bash
python experiments/confound_mask/make_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace \
    experiments/confound_mask/results.ipynb
```

## Submitted 2026-11-19

All under `pi_annagreen_umass_edu`, partition `gpu`, `--nice=2000`.

| jobs | stage | depends on (afterok) |
|---|---|---|
| 2007803 | canary, LocusFusion masked (PZA) | |
| 2007804 | canary, DrugFusion A3 masked | |
| 2007805 | canary, GenomeFusion genome masked (PZA) | |
| 2007806 | canary, DrugFusion A6 genome masked | |
| 2007809-2007819 | `lf_mask_L2` | 2007803 |
| 2007820 | `df_mask_A3_L2` | 2007804 |
| 2007821-2007842 | `gf19r_L2` (odd ids) / `gf19r_mask_L2` (even ids) | 2007805, 2007806 |
| 2007843, 2007844 | `dfg19r_mask_A3_L2`, `dfg19r_mask_A6_L2` | 2007805, 2007806 |
| 2007845-2007866 | `gf_genome_L2` (odd ids) / `gf_genome_mask_L2` (even ids) | 2007805, 2007806 |
| 2007867, 2007868 | `dfg_genome_A6_L2`, `dfg_genome_mask_A6_L2` | 2007805, 2007806 |

If a canary fails its dependents stay pending (`DependencyNeverSatisfied`) and
must be cancelled by id and resubmitted after the fix.

## Submitted 2026-11-22: TEST from every fold (`foldtest`)

TEST was scored by one model per run (the best CV fold), and the whole-genome
GenomeFusion runs lost TEST AUC under the mask (macro −0.053) while CV and
DrugFusion A6 gained. One model per drug cannot separate a bad draw from an
effect of the mask, and only the best fold's weights were saved. So the four
whole-genome runs are retrained with `--test-every-fold` (new flag on both
genome runners: `cv_folds[k].test`, `<tag>_test_predictions_fold<k>.csv`,
`fold<k>.pt`), same commands and seed, into `*_ft_L2`. The question:
masked − unmasked TEST AUC paired on (drug, fold), exact Wilcoxon over 50 cells,
LEVO excluded, for GF ×11 and for DF A6, and the difference between the two.

| jobs | stage | depends on (afterok) |
|---|---|---|
| 2093484, 2093485 | `ft-canary` (GF PZA masked, DF A6 masked; folds 0 1, 8 epochs) | |
| 2093486-2093507 | `gf_genome_ft_L2` / `gf_genome_mask_ft_L2` (alternating) | both canaries |
| 2093508, 2093509 | `dfg_genome_A6_ft_L2`, `dfg_genome_mask_A6_ft_L2` | both canaries |

~256 GPU-h, as the original genome stage.

**Re-canaried 2026-11-22** after `genomefusion.data.Labels` was flipped to the repo's
R=0/S=1 (see `AGENTS.md`). The first canaries (2093484-85) passed but ran pre-flip code,
so the 24 jobs were held, repointed to fresh canaries **2096836-2096837** and released.
These runs therefore write `label_convention: R=0/S=1`, unlike the four `gf*_L2` runs
above, whose CSVs are the complement on both `y` and `P_S`. AUC is unaffected either way;
anything else read off a GF CSV must go through `data.to_repo_convention`.
