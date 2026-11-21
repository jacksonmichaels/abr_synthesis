# confound_augment

**Question.** `experiments/confound_mask/` removed each drug's confounding loci
permanently and scored the model without them, to *measure* how much of the
score came from another drug's resistance genes (LocusFusion loses **0.0279**
over 50 (drug, fold) cells, DrugFusion **0.0255**). This folder asks the other
question: if a *random subset* of those loci is hidden on each training step and
the model is then scored with **every** locus present, does the unmasked score
hold up?

Those are different questions and they do not share a pass condition.

- **Measurement** (done): how much was the confounded signal worth? A fall is
  the result.
- **Regularisation** (here): does making the co-resistant neighbour unreliable
  during training give a *better or equal* model at test time, while leaning on
  that neighbour less? **The unmasked score must not fall.** A fall is a
  failure, not a finding.

Nothing here re-opens the measurement. `experiments/confound_mask/` is finished
and is not touched by this folder.

## The grid, and which cells exist

Train regime down, eval regime across. "Masked" means the hidden loci are
unreadable when the score is taken; "unmasked" means every locus is present.

| train | eval: masked | eval: unmasked |
|---|---|---|
| **full** (no mask) | **new, free** — the same weights read with the mask on (`score_checkpoints.py`) | **done** — `v5_fixed_match_L2`, `df_Z_NODIST_L2` |
| **fixed mask, locus axis dropped** (`--mask-confounders`, LF/GF) | **done** — `lf_mask_L2`, `gf*_mask_L2` | **undefined** — the loci are not in the model |
| **fixed mask, in the forward pass** (`--mask-mode forward --mask-p 1`, LF; every DrugFusion masked run) | LF: new (11 jobs). DF: **done**, `df_mask_A3_L2` | LF: same run, same checkpoint. DF: **new, free** from the existing checkpoint |
| **stochastic** (`--mask-p 0.5`) | new, same run | new, same run — the cell the idea is about |

The asymmetry that decides all of this:

- **DrugFusion**'s `locus_mask` masks attention keys and the readout. The model
  still *has* every locus and the mask holds **no parameters**, so one
  checkpoint can be scored with the mask on or off, and `df_mask_A3_L2`'s
  unmasked score needs no retraining — only forward passes.
- **LocusFusion** and **GenomeFusion** under `--mask-confounders` physically
  lack the loci: `models/locusfusion/train.py` subsets the locus axis before
  `Data`, `models/genomefusion/train.py` removes them from the locus set before
  `BatchBuilder`. `outputs/model_weights_lf/lf_mask_L2/PYRAZINAMIDE/best.pt` is
  a 1-locus model. There is no unmasked score for it and no way to compute one;
  the row is not "unmeasured", it is undefined.
- The honest analogue for LocusFusion is the new `--mask-mode forward`: the full
  19-locus axis is kept and the hidden loci are removed as attention keys
  instead, exactly as DrugFusion does it. That model *can* be scored both ways,
  and the stochastic arm needs it anyway (a locus hidden on only some steps has
  to be in the model). It is a different model from `lf_mask_L2` — same
  information at p = 1, more parameters (656,897 against 643,841–645,377) and
  the full stage-1 cost — so `lf_fwdmask_L2` is run as the p = 1 control
  rather than assumed equal to `lf_mask_L2`.
- **GenomeFusion is not implemented and not recommended.** A stochastic mask
  there needs the mask inside the batching path, its mask-cost row is still
  partial (three whole-genome jobs were still running on 2026-11-20), and the
  grid would cost ~200 GPU-h to ask a question LocusFusion answers for ~14.
  Parked in `IDEAS.md`.

## Four quantities, kept apart

| name | definition | what it is |
|---|---|---|
| **A retrained-mask cost** | fixed-mask-trained, masked − full-trained, unmasked | done: −0.0279 (LF), −0.0255 (DF). Conflates two changes: the model never learned the loci *and* the score cannot see them |
| **B scoring-time mask cost** | one full-trained checkpoint, masked − unmasked | free. The confounds taken away from a model that learned to use them. A − B is how much retraining recovered |
| **C pass condition** | stochastic-trained, unmasked − full-trained, unmasked | the point of this folder. Must not fall |
| **D reliance** | one checkpoint, masked − unmasked | per model. D(stochastic) closer to 0 than D(full) is "leans on the neighbour less" |

C and D are the pair that makes the claim: C says the augmentation costs
nothing, D says it bought something. Either alone is not the claim. Neither is
a measurement of what the confounds were worth — that is A, and it is already
measured.

## The mechanism (`modalities/confound.py`)

The catalogue rule is unchanged: a locus is hidden from drug *d* when it is a
known resistance gene (Big-TB `DRUG_TO_LOCI` ∪ WHO 2023 Table 21 tier 1+2) of
another drug and not of *d*. **That catalogue choice has never been confirmed**
— it was the assistant's — so it stays a parameter (`known_genes`) and not an
assumption. `MaskPolicy` decides only *when* the mask applies.

- **Granularity: per step, per drug, per locus; the subset is drawn by
  dropping each confounding locus independently with probability p.** Not a
  uniform subset of fixed size: independent Bernoulli reduces to the fixed mask
  at p = 1 and to no mask at p = 0, so the two anchors are limits of one knob
  and no extra size parameter is needed. It is the shape
  `--drug-block-dropout` already has in this repo ("training only, per drug per
  step, nothing rescaled"), and the draw is shared across the isolates of a
  batch for the same reason: what is being made unreliable is a *drug's* access
  to a locus, not an isolate's genotype.
- **p is fixed, not annealed.** An annealed p moves the early-stopping monitor
  (val AUC, patience 30) for schedule reasons as well as fit reasons, and the
  monitored quantity stops being stationary. One number per arm; the p axis is
  measured by running another arm. Annealing is parked in `IDEAS.md`.
- **Nothing is rescaled.** As with `--drug-block-dropout`: the eval-time pass is
  one of the two regimes, not an average over draws.
- **Off in `eval()`, like dropout.** A `p < 1` model scored in `eval()` has
  *nothing* hidden — that is the model the augmentation exists to improve, and
  it is what `--mask-eval`'s primary regime reports. `p = 1` keeps the mask in
  eval, which is what every existing masked run did.
- **Safety.** A draw is always a *subset* of the fixed mask, so a mask that
  leaves one readable locus still does after sampling: the stochastic mask
  cannot create the all-hidden row that makes the readout's softmax NaN.
- **Seeding.** The mask has its own `torch.Generator`, not the global RNG, so
  switching it on does not move the dropout draws. The trainers reseed it per
  fold with `--mask-seed + fold`.
- **Old behaviour is the default everywhere.** `p = 1` returns the mask buffer
  itself and draws no random numbers; the new config keys appear only when a
  mask exists; `secondary_eval` appears in a result JSON only under
  `--mask-eval both`. A run that passes none of the new flags writes what it
  always wrote.

Both regimes of one run land in one JSON (`--mask-eval both`): the primary keys
hold the as-trained regime (what early stopping and the best-fold choice used)
and `secondary_eval` holds the same weights read the other way, so the pair
cannot drift. The best fold is **not** re-chosen on the secondary regime; that
would make the pair two different estimators.

Tests: `python models/drugfusion/tests/test_confound_augment.py` (35, CPU,
synthetic) — p = 1 is the fixed mask bit for bit, p = 0 is no mask, the mask is
off in eval, the draws are seeded, a hidden locus cannot move the logit under
the fixed regime and can under the off regime, and the unmasked config is
unchanged. The finished experiment's tests
(`models/drugfusion/tests/test_confound_mask.py`) still pass unchanged.

## Arms (lineage 2 held out)

Specialists train on `heldout_2/MULTIDRUG.csv`, as `v5_fixed_match_L2` does, so
their folds are DrugFusion's and every cell pairs on (drug, fold) with the
existing runs.

| run | model | train regime | eval recorded | status |
|---|---|---|---|---|
| `outputs/results/locusfusion/v5_fixed_match_L2` | LocusFusion × 11 | full | unmasked | exists |
| `outputs/results/drugfusion/df_Z_NODIST_L2` | DrugFusion A3 | full | unmasked | exists |
| `confound_mask/results/lf_mask_L2` | LocusFusion × 11 | fixed, dropped axis | masked | exists |
| `confound_mask/results/df_mask_A3_L2` | DrugFusion A3 | fixed, forward | masked | exists |
| `rescore_lf_full_L2` | the 11 `v5_fixed_match_L2` checkpoints | — | masked **and** unmasked | to run (forward passes) |
| `rescore_df_full_L2` | the `df_Z_NODIST_L2` checkpoint | — | masked **and** unmasked | to run (forward passes) |
| `rescore_df_mask_L2` | the `df_mask_A3_L2` checkpoint | — | masked **and** unmasked | to run (forward passes) |
| `lf_fwdmask_L2` | LocusFusion × 11 | fixed, forward (p = 1) | both | to run |
| `lf_aug50_L2` | LocusFusion × 11 | stochastic p = 0.5 | both | to run |
| `df_aug50_A3_L2` | DrugFusion A3 | stochastic p = 0.5 | both | to run |
| `lf_aug_p0.25_L2` | LocusFusion × 11 | stochastic p = 0.25 | both | **only if p = 0.5 shows something** |

A re-score reads the only weights that were saved — the best fold's — so it
yields (drug, best fold) cells plus TEST, about 10 paired cells, not 50. That is
a usable exact Wilcoxon (n = 10 reaches p = 0.002 at best) and it costs minutes;
it is not a substitute for a training arm.

## Decided before running

- **Cells.** (drug, fold) cells, LEVOFLOXACIN excluded as unscorable, exact
  paired Wilcoxon, Hodges-Lehmann estimate with a distribution-free CI, Holm
  within a family (`common.multiplicity.adjust`, `DEFAULT = "holm"`).
  **|HL| under ~0.002 is run-to-run drift** (`AGENTS.md`: the first CV fold of
  a process is not bit-reproducible), so an |HL| that small is reported as "no
  change" whatever its p-value.
- **Three small families, corrected separately, stated now.** A 2×2 over three
  models invites a family of a dozen; the correct response is to correct within
  a reference, not across everything.
  - **Family C — the pass condition, m = 2.** `lf_aug50` unmasked vs
    `v5_fixed_match_L2`; `df_aug50_A3` unmasked vs `df_Z_NODIST_L2`.
  - **Family D — reliance, m = 2.** The paired difference of within-checkpoint
    drops: D(aug) − D(full), per model. One Wilcoxon per model over the same
    cells, so the interaction is tested directly and not by comparing two
    p-values.
  - **Family M — the mechanism control, m = 1.** `lf_fwdmask` masked vs
    `lf_mask_L2` masked: does the forward mask reproduce the dropped axis?
  Nothing is corrected across C, D and M: they are three questions, and a p
  from one is never read against the family of another. Any further cell is
  descriptive and says so.
- **The pass condition is read off the CI, not from a new test.** "Did not
  fall" = the Hodges-Lehmann CI's lower bound above −0.002. The repo's
  significance rule is the two-sided exact Wilcoxon and that is what is run; no
  equivalence or non-inferiority test is introduced (that remains the advisor's
  call, as in `IDEAS.md`).
- **Direction.** Every delta in the read-out is *a − b* with the arm first and
  the reference second, so a positive number is the arm winning.
- **One p first.** p = 0.5 on both models. A second p runs only if p = 0.5
  moves something; each extra p is another 11 LocusFusion jobs for one point on
  a curve nobody has asked for yet.
- **A run cut short** (`complete: false`, or fewer than 5 folds) is reported as
  incomplete and not pooled.

## Cost

Measured from the existing runs' own `seconds` (lineage 2, one A100-class GPU):
`v5_fixed_match_L2` 6.6 GPU-h for 11 drugs, `lf_mask_L2` 1.9 (fewer loci, earlier
stopping), `df_Z_NODIST_L2` 2.25 for the one job, `df_mask_A3_L2` 2.11.

| stage | jobs | GPU-h | note |
|---|---|---|---|
| `rescore` | 3 | ~0.3 | forward passes only; the 11 LF checkpoints are one job |
| `canary` | 3 | ~0.2 | fold 0, 8 epochs, the three new training paths |
| `lf` | 22 | ~14 | `lf_aug50` + `lf_fwdmask`, full 19-locus stage 1 in both |
| `df` | 1 | ~2.5 | A3 lean, one model for all drugs |
| **recommended first pass** | **29** | **~17** | |
| `lf_p` (second p) | 11 | ~7 | held back until p = 0.5 is read |
| *not recommended* | | | GenomeFusion 19r/genome arms (~200 GPU-h), the whole-genome DrugFusion arms (~40), any third p |

The full grid over three models is roughly 250 GPU-h for a question whose cheap
cells cost 17. If only one thing is run, run `rescore`: it is free and it
decomposes the 0.0279 that is already on the table.

## How this could mislead

- **An unmasked score that holds up is not a clean win.** Hiding loci at random
  is also plain input dropout: a gain may be regularisation that has nothing to
  do with co-resistance. The control that separates them is a stochastic mask
  over a *random* set of loci of the same size — not in this grid, and parked.
- **At 19 loci the mask is most of the input.** A drug keeps 1–4 of 19, so
  p = 0.5 hides ~7–9 of the 19 loci per step. That is a severe augmentation,
  closer to "train on a random quarter of the genotype" than to a nudge. A high
  p and a low p are not the same intervention in kind.
- **The two fluoroquinolones share one mask and `rrs` is shared by four
  injectables**, so cross-resistance inside a class is not touched by any arm
  here. "Leans on the neighbour less" means the catalogued neighbours of
  *other* drugs only.
- **Scoring a masked-trained model unmasked is a distribution shift.** The
  model never learned to read those keys; a fall there is not evidence that the
  loci are useless, and a rise is not evidence they are.
- **The catalogue is unconfirmed.** Every number here inherits the choice of
  Big-TB ∪ WHO tier 1+2. A different catalogue moves every cell.
- **Ten cells is ten cells.** The re-score comparisons rest on the best fold
  only, and the best fold was chosen on the primary regime. Do not quote them
  beside a 50-cell result without saying which is which.
- **p = 1 forward is not `lf_mask_L2`.** Same information, different model
  (more parameters, full stage-1 cost). Family M exists because that difference
  is an empirical question, not a formality.

## Running it

```bash
python models/drugfusion/tests/test_confound_augment.py   # CPU, synthetic, 35 checks
python models/drugfusion/tests/test_confound_mask.py      # the finished experiment, unchanged
bash experiments/confound_augment/submit.sh rescore 2     # dry run; DRY=0 submits
bash experiments/confound_augment/submit.sh canary 2
DEPEND=<canary ids, colon-separated> DRY=0 bash experiments/confound_augment/submit.sh lf 2
# then: df
```

Results land in `results/<run>/<DRUG or MULTIDRUG>.json` (+ test predictions
for each regime); weights in `outputs/model_weights_{lf,df}/<run>/`. The
read-out is `readout.py` (frames + statistics, the four quantities above); the
notebook comes with the results, not before them.

`score_checkpoints.py` has never been run against a real checkpoint — the
`rescore` stage is its canary, and it is ordered first for that reason.
