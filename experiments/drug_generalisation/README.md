# drug_generalisation

**Question.** Does a drug vector carry anything a *new* drug can be scored
through, and can a training-time change make it carry more?

Three results say it currently does not, and they do not share an architecture:

- DrugFusion A2 ties its own shuffled drug fields (HL +0.0001, p = 0.833 over
  50 (fold, drug) cells). `effectfield` (+0.0005, p = 0.57) and `graph`
  (+0.0013, p = 0.14) tie theirs too — `experiments/abstract_models/`. Three
  designs sharing no components fail the same gate, so "the drug joins too
  late" is a weak explanation.
- Of ten drugs held out one at a time, 7 of 10 beat a substituted classmate's
  vector but the mean delta is **−0.0060**; amikacin's own vector scores 0.7425
  against capreomycin's 0.9183 (`models/drugfusion/HANDOFF.md` §3).
- The six-new-drug canary (`dtd_canary2_L2`, fold 0, 8 epochs) put own features
  within noise of the substitute on five of six: OFX 0.7913/0.7887,
  PTH 0.6317/0.6436, PAS 0.6406/0.6189, CYS 0.7255/0.7115, AMX 0.6597/0.5813,
  RFB 0.8906/0.9122.

A fourth result says part of what *is* being read is the wrong thing: with
other drugs' resistance loci hidden, LocusFusion's eleven specialists lose
**−0.0279 (HL −0.0239, p = 1.4e-12)**, and the loss is concentrated on the
label-scarce drugs where DrugFusion's gain over the 11-output model lives
(`experiments/confound_mask/`).

So the experiment is not "which arm scores highest". It is: **what in the drug
vector is read at all, and what makes a never-trained drug scorable.**

## The two things this folder adds

**A scoring-time probe** (`models/drugfusion/vector_probe.py`), which trains
nothing and runs on checkpoints that already exist:

- *the exchange matrix* — one forward pass gives a logit column per drug the
  model knows, so AUC(column *j*, drug *d*'s labels) for every (d, j) says how
  well drug *j*'s vector scores drug *d*'s phenotype. The held-out drugs are
  the informative rows: if drug *d*'s own column is not better than the others,
  nothing drug-specific was read.
- *block knockout* — the dense drug vector is a sum of three blocks (gene
  annotation, the learned drug class, six chemistry descriptors). Zeroing each
  subset at scoring time, weights untouched, gives the AUC without it. Zeroing
  all three makes `u_d` constant, so the model produces ONE score for every
  drug: the **drug-blind floor** every per-drug AUC should be read against.

**Three gates on those blocks** (`models/drugfusion/network.py`), one
mechanism, old behaviour the default:

| flag | when | what it is for |
|---|---|---|
| `--drug-block-ablate genes,class,chem` | train and eval | an ablation arm: the model adapts to the missing block |
| `--drug-block-dropout P` | training only | no single block is a reliable identity key |
| `net.drug_tower.block_ablate = ...` | scoring | the probe's knockout on a trained checkpoint |

Ablating at training time and knocking out at scoring time are different
measurements, and the read-out must not pool them: the first lets the rest of
the model adapt, the second does not.

## Arms

Every run: lineage 2 held out, arm **A3**, `--no-distance`, `--drug-repr
genes_dense`, 17 drugs (the eleven plus the six of
`models/drugfusion/extra_drugs.py`), the same `heldout_2/MULTIDRUG.csv` split.
The six extra drugs are masked out of the loss and out of early stopping, so
they contribute no training signal. The baseline arm is **not** duplicated
here: the five-fold `df_TESTDRUGS_L2` (job 2009610, submitted
2026-11-19T16:56 from `models/drugfusion/auto/submit_test_drugs.sh`) is that
configuration, and `make_results.py` reads it by name, so this folder reads
the shared run.

| run | flags beyond the common set | what it answers |
|---|---|---|
| `df_TESTDRUGS_L2` (**shared**, in `outputs/results/drugfusion/`) | — | the generalisation baseline: six never-trained drugs, own vector against the nearest trained substitute. It is NOT re-run here — `models/drugfusion/make_results.py` reads this run by name (`NEW_FULL`), so one copy serves both this experiment and the main read-out, and every arm below is paired against the same baseline rather than against a second training run with its own ~0.002 drift |
| `dg_shuf_L2` | `--shuffle-features 0` | **the gate.** Every drug is handed another drug's vector, at training and at scoring. Identity stays learnable for the eleven; the feature→drug mapping is destroyed for the six. If the six do not fall, the features carry nothing a new drug can use |
| `dg_abl_class_L2` | `--drug-block-ablate class` | four of the eleven trained drugs are the only member of their class, so for them the class vector is a per-drug identifier — and a new drug of an unseen class gets an untrained one |
| `dg_abl_chem_L2` | `--drug-block-ablate chem` | chemistry is the only block separating two drugs with the same targets (LEVO/MOXI, and OFX, whose descriptors are identical to LEVO's) |
| `dg_abl_genes_L2` | `--drug-block-ablate genes` | gene annotation is the only block an unseen *target* can share with a trained one |
| `dg_blind_L2` | `--drug-block-ablate genes,class,chem` | the drug-blind floor, trained: `u_d` is constant, so one score serves all 17 drugs. How much of each per-drug AUC is a shared resistance score |
| `dg_drop_L2` | `--drug-block-dropout 0.3` | training-time fix: with each block dropped 30% of the time, no one of them is a reliable key, and a drug with an empty gene list (PAS, cycloserine, amoxicillin) stops being out of distribution |
| `dg_wide_L2` | `--train-extra PARA-AMINOSALICYLIC_ACID CYCLOSERINE AMOXICILLIN` | 14 trained / 3 held out. A wider drug axis makes identity lookup more expensive and target-sharing more informative. The three trained extras have no target inside the 19 loci, so they add label volume without handing over the FQ, RIF or ETO rows; the three held out (OFX, PTH, RFB) are the ones whose class is informative, and they are held out in every other arm too, so the comparison is paired |
| `dg_rotate_L2` (stage `rotate`, added 2026-11-20) | `--rotate-holdout 1` | training-time fix, the more invasive sibling of `dg_drop_L2`: each epoch one of the eleven trained drugs has its loss column zeroed, cycling in drug order, so every drug sits out one epoch in eleven. Validation and early stopping still score all eleven, so the stopping rule is the baseline's. Judged by the same gate on the six never-trained drugs. `ROTATE_K="1 3"` adds `dg_rotate3_L2`, three drugs out per epoch |

The probe runs over the ten existing one-at-a-time held-out checkpoints
(`df_H_*_A3_L2`), the canonical `df_Z_LEAN_L2` and `df_Z_NODIST_L2`, and then
over the runs above once they land.

## Decided before running

- **The unit for a held-out drug is the isolate, not the fold.** A held-out
  drug has one score — the best fold's model on TEST — so a paired Wilcoxon
  over (fold, drug) cells does not apply to it. Held-out comparisons use a
  2,000-resample paired bootstrap over the isolates labelled for that drug,
  always on the same isolates, and report the 95% CI of the difference.
- **Trained-drug CV is read the repo's way**: exact paired Wilcoxon over the 50
  scorable (fold, drug) cells against `df_Z_NODIST_L2`, Hodges-Lehmann CI, Holm
  across this family, LEVOFLOXACIN excluded, |HL| under ~0.002 is run-to-run
  drift.
- **Trained-drug CV is not the criterion for these arms.** The shuffled control
  already ties on trained drugs, so a trained-drug gain is consistent with pure
  identity memorisation. An arm is judged on the six (or three) held-out drugs.
- **Nothing is called a success against the substitute alone.** An arm must
  beat *both* the nearest-classmate substitute and the same drug's score in
  `dg_shuf_L2`, and must beat the drug-blind floor from `dg_blind_L2`.
- **`dg_blind_L2` gives one score for every drug by construction.** Its
  per-drug AUCs are that single score read against each drug's labels, and its
  macro CV is not comparable to an arm with eleven distinguishable queries.
- **The 17-drug token cache is keyed on the phenotype table.** Every run here
  exports `ABR_PHENOTYPE_CSV=<updated table>`; a run without it would silently
  build and read an 11-drug cache. The probe takes the same path through
  `--phenotype-csv`.
- **OFLOXACIN and LEVOFLOXACIN have identical drug vectors** (levofloxacin is
  the S-enantiomer: same WHO genes, same class, identical PubChem descriptors).
  The model must score them identically. That is a property of the test — OFX
  has 1,387 labelled test isolates against LEVO's 343 — not a bug.
- **LEVOFLOXACIN is excluded from every trained-drug comparison**, as
  everywhere else in the repo: it trains but has no feasible lineage-2 test
  cell.

## Running it

```bash
python models/drugfusion/tests/test_drug_blocks.py        # CPU, synthetic, ~1 min
bash experiments/drug_generalisation/submit.sh probe 2    # dry run; DRY=0 submits
bash experiments/drug_generalisation/submit.sh canary 2
DRY=0 DEPEND=<canary ids> bash experiments/drug_generalisation/submit.sh main 2
DRY=0 bash experiments/drug_generalisation/submit.sh probe-new 2   # after the arms land
bash experiments/drug_generalisation/submit.sh rotate 2              # canary; CANARY=0 is the arm
python models/drugfusion/tests/test_rotate_holdout.py               # CPU, synthetic
```

Results land in `results/<run>/MULTIDRUG.json` (+ test predictions), the probe
in `results/probe/` (one JSON per run plus `probe.csv`, the long form of every
(run, knockout, target drug, vector) AUC). Weights go to
`outputs/model_weights_df/<run>/`, which is untracked.

The read-out (`readout.py`, `results.ipynb`) is written when the first arms
land; `probe.csv` is readable on its own and is the first thing to look at.

## Submitted 2026-11-19

All under `pi_annagreen_umass_edu`, partition `gpu`, `--nice=3000` so this
stays behind the 53 confound-mask jobs already queued.

| job | run | stage | depends on (afterok) |
|---|---|---|---|
| 2009800 | `dg_probe_old_L2` | probe, 12 existing checkpoints | |
| 2009801 | `canary_drop_L2` | canary, block dropout | |
| 2009802 | `canary_blind_L2` | canary, all three ablated | |
| 2009803 | `canary_wide_L2` | canary, `--train-extra` | |
| ~~2009806~~ | ~~`dg_base_L2`~~ | **cancelled**: duplicated `df_TESTDRUGS_L2` (2009610), which `make_results.py` reads by name | |
| 2009610 | `df_TESTDRUGS_L2` | the baseline, submitted outside this folder | |
| 2010628 | `dg_probe_old_L2` | probe, resubmitted after the `hold_out`-as-string fix | |
| 2009807 | `dg_shuf_L2` | main | " |
| 2009808 | `dg_abl_class_L2` | main | " |
| 2009809 | `dg_abl_chem_L2` | main | " |
| 2009810 | `dg_abl_genes_L2` | main | " |
| 2009811 | `dg_blind_L2` | main | " |
| 2009812 | `dg_drop_L2` | main | " |
| 2009813 | `dg_wide_L2` | main | " |

`dg_rotate_L2` (stage `rotate`, built 2026-11-20) is **not submitted**. One
caveat decided before running it: this model has no drug-identity embedding, so
a rotated-out drug is not "scored only through its features" in any sense the
other epochs are not -- the rotation removes one drug's label gradient for one
epoch in eleven and nothing else. Read it as label-column dropout on the drug
axis, a weak intervention at K = 1; a null here does not close the idea of
making identity unreliable, only this dose of it.

`probe-new` is not submitted: it needs the eight arms to have written
checkpoints. Run it once they have.

If a canary fails, all eight dependents stay `DependencyNeverSatisfied` and
must be cancelled by id and resubmitted after the fix.

Tests before submission, all on the login node and all passing:
`test_drug_blocks.py` (21 new cases), `test_drugfusion.py` (71),
`test_confound_mask.py`, `test_genome_tower.py`. The 71 includes six that were
failing before this experiment for an unrelated reason:
`test_dense_drug_token_tower_survives_a_drug_with_no_genes` called
`ft.enable_extra_drugs()` and never put the eleven-drug table back, and tests
run in name order, so every later test that reads `ft.DRUGS` saw 17 drugs.
Fixed with the `extra_drugs_enabled()` context manager in that file.
