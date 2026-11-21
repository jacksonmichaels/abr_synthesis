# Abstract models

Three alternatives to DrugFusion, grouped because they answer the same question
and share no architecture: **can the drug change how genotype features are
extracted, rather than how a fixed genotype summary is read out?**

DrugFusion as built does not. On lineage 2 its best arm A3 reaches CV 0.9180,
but the shuffled-feature control I-SHUF scores 0.9135 against A2's 0.9136 — the
drug features are read as an identifier. Every arm A0–A5 joins a fixed genotype
summary to a drug vector late, so that outcome follows from the shape of the
model. These three move the join earlier, by three different mechanisms.

**Nothing here is trained yet.** The code is built and tested; no job has been
submitted.

| model | `--model` | mechanism | parameters |
|---|---|---|---|
| Hypernet Effect Field | `effectfield` | the drug generates the weights of a per-site scorer; hazards add over an isolate's changed sites | ~7.7k |
| Mechanism Graph | `graph` | the drug is a node in a gene / annotation / Kresse-GI graph; 3 rounds of messages, readout at the drug node | ~21k |
| Conditional Metric | `metric` | the drug sets the weights of a genotype similarity; prediction is a weighted vote of training pairs | **145** |

For comparison, DrugFusion A3 is 881,537 parameters and LocusFusion v5_fixed is
655,617.

## Exactly what goes in

All three start from the **same cached TokenSet** as LocusFusion and
DrugFusion — `feat` (N, 19, 16, 49), `coord`, `valid`, `site_pos`, `n_occ`,
`kept`, `Y` — and reduce it differently. A "site" is one changed column:
synonymous changes are already dropped by the tokenizer, and there are at most
16 per locus.

**Genotype side**

| model | grain | fields |
|---|---|---|
| `effectfield` | per **site**, 32 numbers | 15 continuous (`syn`, `missense`, `nonsense`, `other`, `d_mw`, `d_pi`, `d_hydro`, `phase0..2`, `is_regulatory`, `is_coding`, `log_coord` *(signed)*, `occ_frac`, `log_n_occ`) · identity 29 → 6 (23 residue one-hot + 6 nucleotide) · gene annotation 39 → 8 · **drug-dependent 3** (`proximity`, `is_target`, `is_activator`) |
| `graph` | per **gene**, 8 numbers, drug-independent | `n_missense`, `n_nonsense`, `n_other`, `max_d_bio`, `mean_d_bio`, `log_n_occ`, `occ_frac`, `n_regulatory` — plus the graph itself (target / proximity / membership / interaction edges) |
| `metric` | per **isolate**, a binary vector over ≤4096 events | an event is (locus, reference column, residue the codon now reads — or the nucleotide, where there is no residue). Each event also carries 12 annotation fields |

**Drug side — the same 54 numbers for all three**: 39 gene annotation (EC 1/2/3,
Mycobrowser functional category, DeJesus essentiality, averaged over the drug's
targets) + 8 class + 6 PubChem chemistry (z-scored on the trained drugs) + 1
prodrug flag. The `metric` model reduces this to 12 for its bilinear form.

**What is deliberately not read**: `bio` (the absolute residue properties — only
`d_bio`, the change from H37Rv, is used), `is_null` (the models have no
summary token), and WHO variant grades or any other curated resistance
knowledge. Gene *identity* is not fed as a 19-way one-hot anywhere: a drug
whose target no trained drug shares has to generalise through EC class and
functional category, which is the whole argument for these designs.

## What they share, and what they must not

They share their **input** and their **protocol**, deliberately: the same
TokenSet, the same `Data` class, the same split files, the same alpha weights,
the same early stopping, the same metrics and `val_ids_sha1`. A difference
between them is therefore a difference of architecture and not of what they
were told.

They share **no model component**. `effectfield.py`, `graph.py` and `metric.py`
import nothing from each other and nothing from `models/drugfusion/network.py`
or `models/locusfusion/network.py`. The two shared modules are data plumbing:

- `drugfields.py` — the drug as 54 numbers (39 annotation + 8 class + 6
  chemistry + 1 prodrug). Each model owns its own encoder of them.
- `inputs.py` — three views of the same tokens (site / burden / event).

What *is* reused from DrugFusion is **data tables, not architecture**: the
PubChem chemistry literals, the drug→class map and `gene_annotation()`. Those
carry provenance that was checked once (the capreomycin IA/IB convention, the
kanamycin A caveat) and should not be retyped.

## Running

```bash
# always dry-run first; this prints sbatch lines and submits nothing
bash models/abstract/submit.sh canary 2
DRY=0 bash models/abstract/submit.sh canary 2

# one cell by hand
python -m models.abstract.train --model effectfield --drugs all \
    --split-dir outputs/results/splits/heldout_2 --run ab_effectfield_L2
```

Results land in `outputs/results/abstract/<run>/`, weights in
`outputs/model_weights_ab/`, in the same JSON schema as every other model here,
so cells pair against existing results on `val_ids_sha1`.

Tests run without pytest (`abr_env` has none) and are CPU-only and synthetic,
so both are safe on a login node:

```bash
python models/abstract/tests/test_abstract.py   # the three networks, 48 checks
python models/abstract/tests/test_runner.py     # the fold loop end to end, 32 checks
```

## The gate, decided before running

1. **Single-task equivalence.** PZA and ETO rows only, within ~0.002 of
   v5_fixed (0.9573 / 0.8376 at lineage 2). DrugFusion passed this at
   0.9587 / 0.8381.
2. **Beat your own shuffled fields.** `--shuffle-fields 0` permutes whole drug
   rows across drugs. A model must beat its own shuffled control by more than
   the ~0.002 run-to-run drift, on exact paired Wilcoxon over folds. **This is
   the gate DrugFusion fails and the reason these models exist.** Submit the
   control in the same batch as the real arm.
3. **Co-resistance, on every arm.** Per-drug AUC restricted to isolates
   susceptible to the other drugs of the class, reported whether or not the arm
   wins. Capreomycin read 0.43 under that restriction in DrugFusion — below
   chance.

Order by **scientific** cost — how much a result changes what we do next —
not by compute: `metric` first, then `effectfield`, and `graph` only once one
of the others has cleared gate 2. If none clears it, the ceiling is in the data
rather than the architecture — the genotype-group oracle already puts the
per-drug ceiling about 0.04 above where the models sit.

## Compute: parameter count is not cost

All three take a GPU, and the one that needs it most is the one with 145
parameters. Being non-parametric is exactly what makes the metric model
expensive: it has no compressed representation, so every training step
multiplies the batch against the whole bank (~10,700 rows x 4,096 events x 11
drugs). Measured on 4 CPU threads at realistic per-fold shapes:

| model | params | dominant op, per batch | full 5-fold run on CPU |
|---|---|---|---|
| `metric` | 145 | 12.0 s | **~27 hours** |
| `graph` | 20,577 | 67 ms | ~2.3 hours |
| `effectfield` | 7,683 | 3.8 ms | ~0.4 hours |

So `metric` must have a GPU; `effectfield` and `graph` would both survive on
`-p cpu -c 8` (`CPUONLY=1 bash models/abstract/submit.sh ...`) if the GPU queue
is long. The CPU column is an upper bound — early stopping usually cuts well
below the 300-epoch ceiling. If the metric model is still too slow, its knobs
are `--bank-sample` (cap the bank rows per training step; evaluation always
uses all of them) and `--max-events`.

## Things that will bite

- **The effect field's hazards add.** Its output bias starts at
  `SCORE_BIAS = -4.0` because `softplus(0) = 0.69` per site times ~45 sites is
  Λ = 27, i.e. `P(S) = 1e-12` for every isolate, a flat loss and no gradient.
  A test pins the initial band. If the site count per isolate changes a lot
  (whole genome), re-check it.
- **The effect field's drug code gets no gradient at step 0**, because `hyper`
  and `base_hazard` are both zero-initialised. It bootstraps after one step.
  Do not "fix" it with a random init — that starts the model with 11 arbitrary
  per-drug scorers, which is the failure this design avoids.
- **The graph's gene nodes carry 8 numbers.** That is the design's bet against
  LocusFusion's single-codon resolution (katG's summary token put 0.966 of its
  attention on S315T). If it misses v5_fixed on RIF and INH specifically, the
  summary is the cause and the design is wrong as specified.
- **GI covers 15 of 19 loci** — `eis`, `ethR`, `rrl`, `rrs` are absent, so
  amikacin and kanamycin get no interaction edges and the graph reduces toward
  the no-GI case for them. `locus_bias()` returns its own locus order; the
  runner reorders it to the token set's and would otherwise wire every edge to
  the wrong gene.
- **The metric's vocabulary is refit per fold** on that fold's training rows,
  so no event only the validation rows carry can enter. Events in a single
  training isolate are dropped: they cannot affect any pair's similarity.
- **The metric is the one most exposed to co-resistance** (an MDR isolate's
  neighbours are MDR isolates) and to the lineage split (the test lineage has
  few near neighbours). Both are informative failures, not bugs.
