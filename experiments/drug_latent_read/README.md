# drug_latent_read

**Question.** DrugFusion's canonical arm (A3) re-runs the across-locus
transformer once per drug. On the 19 loci that stage is a 19-token sequence and
costs nothing. On GenomeFusion's whole-genome input it is a ~700-token sequence
per isolate, and attention is quadratic in it, so the per-drug stage becomes the
dominant cost. Can the across-locus stage be removed, with the drug reading the
locus vectors directly through a few queries, without losing performance?

## The design (arm A6, `models/drugfusion/network.py`)

1. **Stage 1, unchanged.** The tower's within-locus encoder runs once per
   isolate and gives one vector per locus (LocusFusion tower: the 19; GenomeFusion
   tower: the isolate's active loci plus a reference token).
2. **Drug FiLM on the locus vectors**, as in A3. Elementwise, so linear in the
   number of loci.
3. **Drug-latent read.** The drug vector is projected to a query; `n_latents`
   (8) learned offsets turn it into 8 queries, which cross-attend over the locus
   vectors. This replaces the across-locus stage.
4. **Latent mixing.** `latent_layers` (1) of self-attention over the 8 latents,
   mean, then the tower's existing readout head.

Cross-locus interaction happens between latents that have each read loci, not
between the loci. Per isolate and attention layer, with L locus slots and 11
drugs: A3 costs 11·L², A2 costs L², A6 costs 11·8·L.

Code added for this experiment, all behind defaults that reproduce old runs:

| where | what |
|---|---|
| `models/locusfusion/network.py` | `fuse` passes through when `fusion_layers=0`; `attend` / `score` expose the two halves of `readout` |
| `models/genomefusion/network.py` | `forward` split into `encode_loci` / `fuse` / `attend` / `score` / `readout` (tested bit-identical to the old forward) |
| `models/drugfusion/network.py` | arm `A6`; `tower=` accepts a GenomeFusionNet (arms A0, A2, A3, A6) |
| `models/drugfusion/genome.py` | `GenomeData`: the GenomeFusion token store behind DrugFusion's data interface |
| `models/drugfusion/train_genome.py` | the runner for the GenomeFusion tower |
| `models/drugfusion/tests/test_genome_tower.py` | 17 synthetic CPU tests |

## Arms (lineage 2 held out, 11 drugs, one model each)

| run | tower | locus set | arm | folds |
|---|---|---|---|---|
| `df_Z_NODIST_L2` (existing, canonical) | LocusFusion | 19 | A3 | 5 |
| `lf_nofuse_A3_L2` | LocusFusion | 19 | A3, `--fusion-layers 0` | 5 |
| `lf_A6_L2` | LocusFusion | 19 | A6 | 5 |
| `gf19r_A2_L2` | GenomeFusion | 19r (44 loci) | A2 | 5 |
| `gf19r_A3_L2` | GenomeFusion | 19r | A3 | 5 |
| `gf19r_A6_L2` | GenomeFusion | 19r | A6 | 5 |
| `gf_genome_A2_L2` | GenomeFusion | genome (6,776 loci) | A2 | fold 0 |
| `gf_genome_A6_L2` | GenomeFusion | genome | A6 | fold 0 |

`lf_nofuse_A3_L2` is the canonical model with stage 2 deleted and nothing put in
its place; it is A6 with one latent and no mixing, up to one learned offset
(tested). So the 19-locus rungs are: canonical → no stage 2 → latent read.

## Decided before running

- **Tie** means: paired Wilcoxon over the 50 (drug, fold) cells (LEVOFLOXACIN
  excluded, it has no feasible lineage-2 cell) not significant after Holm, and
  |Hodges-Lehmann| inside the ~0.002 run-to-run drift.
- **19 loci.** If `lf_A6_L2` ties the canonical model, the across-locus stage is
  dispensable at 19 loci and A6 is the arm to carry to the genome. If
  `lf_nofuse_A3_L2` loses and `lf_A6_L2` does not, the latent mixing is what
  recovers it. If both lose, the size of the loss is the price of the scaling.
- **19r, GenomeFusion tower.** The comparison that matters is within the tower:
  `gf19r_A6` against `gf19r_A3`. `gf19r_A3` against the canonical model is a
  tower swap (VCF tokens, 57 channels against 49, feature-predicted locus
  identity, batch size 32), reported only if every fold's `val_ids_sha1`
  matches; the two token stores hold slightly different cohorts.
- **Genome.** One fold per arm is a cost measurement and an anecdote, not an
  estimate. What it settles is seconds per epoch for one across-locus pass (A2)
  against the latent read (A6). A3 at the genome is deliberately not run.
- **Not judged before epoch 30.** The whole-genome input sits near chance for
  ~20 epochs.

## Not in this experiment

Held-out drugs, the shuffled-feature control, the hard top-k locus selection,
arms A4/A5 on the GenomeFusion tower (they are indexed by a fixed locus list),
feature-only locus identity (`--residual-scale 0`), and a GenomeFusion
11-output baseline on these splits.

## Running it

```bash
bash experiments/drug_latent_read/submit.sh lf 2        # dry run; DRY=0 submits
python models/drugfusion/tests/test_genome_tower.py     # CPU, ~1 minute
python experiments/drug_latent_read/make_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace \
    experiments/drug_latent_read/results.ipynb
```

Results land in `results/<run>/MULTIDRUG.json` (+ test predictions); weights in
`outputs/model_weights_df/<run>/`. Figures the notebook draws are saved to
`figures/`.

## Submitted 2026-11-19

All under `pi_annagreen_umass_edu`, partition `gpu`, `--nice=2000`.

| job | run | depends on |
|---|---|---|
| 1989756 | `lf_nofuse_A3_L2` | |
| 1989757 | `lf_A6_L2` | |
| 1989758 | `canary_gf19r_A6_L2` (fold 0, 8 epochs) | |
| 1989759 | `gf19r_A2_L2` | canary |
| 1989760 | `gf19r_A3_L2` | canary |
| 1989761 | `gf19r_A6_L2` | canary |
| 1989762 | `gf_genome_A2_L2` | canary |
| 1989763 | `gf_genome_A6_L2` | canary |
