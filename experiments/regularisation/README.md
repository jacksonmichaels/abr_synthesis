# Regularisation: does the lean model's over-fitting cost it AUC?

**Question.** The canonical model (`df_Z_LEAN_L2`: A3, no distance channels,
shared locus encoder, no keyed summary norm; 870,401 parameters) over-fits in
every fold. Does more regularisation — dropout or weight decay, both existing
flags — raise the validation AUC it is selected at?

Built 2026-11-20. Nothing here changes model code; every arm is existing flags.
Companion to `experiments/capacity/`, which tests the opposite reading (more
parameters) on the same reference.

## The over-fitting, measured

From `df_Z_LEAN_L2`'s own per-fold history (`cv_folds[].history`, job 1986409).
Validation AUC is the macro over trained drugs that early stopping monitors.

| fold | epochs run | best epoch | peak val AUC | final val AUC | drop | train loss, epoch 1 | at best | at final |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 79 | 34 | 0.9120 | 0.8931 | 0.0189 | 0.1279 | 0.0462 | 0.0322 |
| 1 | 90 | 60 | 0.9151 | 0.9030 | 0.0122 | 0.1296 | 0.0369 | 0.0303 |
| 2 | 79 | 47 | 0.9210 | 0.9076 | 0.0134 | 0.1278 | 0.0412 | 0.0322 |
| 3 | 92 | 62 | 0.9307 | 0.9227 | 0.0080 | 0.1318 | 0.0396 | 0.0329 |
| 4 | 88 | 58 | 0.9152 | 0.9017 | 0.0134 | 0.1296 | 0.0402 | 0.0317 |
| mean | 85.6 | 52.2 | 0.9188 | 0.9056 | 0.0132 ± 0.0039 | | 0.0408 | 0.0319 |

Training loss falls by a further 22% after the best epoch while validation AUC
falls 0.013. (Capacity's README quotes 0.012 for the same runs; that is peak
minus the mean of the last five epochs, this is peak minus the final epoch.)

## What a regulariser can buy under this protocol

Early stopping on validation AUC is already on, and every run is scored at its
best epoch, not its last. So the 0.013 drop is **not** AUC waiting to be
recovered: the reported 0.9188 is the peak. A regulariser helps here only if it
**raises the peak** — if slower over-fitting lets the model keep learning
useful structure for longer before memorisation wins. A flatter curve with the
same peak is a tie. The curve table is in the read-out to show *why* an arm
moved or did not, not as the outcome.

## Which knobs are live (verified on CPU, 2026-11-20)

Built from the canonical checkpoint's config with one override each and every
dropout site listed:

| flag | default | reaches | does not reach |
|---|---:|---|---|
| `--dropout` | 0.1 | 17 sites: both transformer stages (attention + two residual + feed-forward dropout per layer, 2 layers each) and the pooling attention of the readout | token input, FiLM, the head (`fc1`/`fc_out` have no dropout layer), the drug tower |
| `--drug-dropout` | 0.1 | 4 sites: the drug tower's one transformer layer | everything else |
| `--weight-decay` | 0 | `build_optimizer` switches Adam -> AdamW over **all** parameters (biases, norms, embeddings included) | — |

None is inert at A3 with `genes_dense`. There is no flag for head dropout,
input/token dropout, label smoothing or stochastic depth.

**Weight-decay dose.** AdamW shrinks a weight by `lr x wd` per step. With
lr = exp(−9) = 1.23e-4 and ~90 steps per epoch, the ~4,700 steps to the best
epoch give a cumulative pull of 0.6% at wd = 0.01, 5.6% at 0.1 and 44% at 1.0.
The textbook 0.01 is therefore inert at this learning rate and is not run; the
doses are 0.1 and 1.0.

## Arms

Each is the canonical flags plus one change, except the last.

| run | change | flags |
|---|---|---|
| `reg_drop0_L2` | tower dropout 0.1 -> 0 | `--dropout 0.0` |
| `reg_drop20_L2` | tower dropout 0.1 -> 0.2 | `--dropout 0.2` |
| `reg_drop30_L2` | tower dropout 0.1 -> 0.3 | `--dropout 0.3` |
| `reg_ddrop30_L2` | drug-tower dropout 0.1 -> 0.3 | `--drug-dropout 0.3` |
| `reg_wd01_L2` | AdamW, weight decay 0.1 | `--weight-decay 0.1` |
| `reg_wd1_L2` | AdamW, weight decay 1.0 | `--weight-decay 1.0` |
| `reg_drop20_wd1_L2` | combined | `--dropout 0.2 --weight-decay 1.0` |

Why these: tower dropout covers 61% of the parameters and is the main knob, so
it gets three doses including **0** — the anchor that says whether the dropout
already there does anything (if 0 ties 0.1, expecting 0.2 to help is
optimistic). Drug-tower dropout is separate because the tower is the one module
whose shrinking cost AUC and whose capacity lets `u_d` become an 11-drug lookup.
Weight decay acts on what dropout cannot reach (token input, FiLM, head). The
combined arm takes the moderate dropout with the strong decay; it is fixed
before running, not chosen from the winners.

Parameter count is 870,401 in every arm. Reference:
`outputs/results/drugfusion/df_Z_LEAN_L2` (job 1986409), not re-run.

## Decided before running

- **Unit and test.** Exact paired Wilcoxon over the 50 (drug, fold) validation
  cells against `df_Z_LEAN_L2`, Hodges-Lehmann estimate and CI, **Holm over the
  seven rows**. Pairing is refused if `val_ids_sha1` differs.
- **An arm "helps"** only if its Holm-adjusted p < 0.05 with HL > 0 **and**
  its TEST difference (bootstrap over test isolates, same resamples for both
  runs) does not have a CI wholly below zero. Identical runs drift ~0.002 CV in
  the first fold of a process, so a significant delta of that size is not
  adopted on one seed either.
- **A smaller peak-to-final drop is not a gain.** Only the paired AUC at the
  selected epoch counts.
- **A tie is the result.** If all seven tie, the entry closes as "over-fitting
  after the peak is real but costs nothing under early stopping", together
  with whatever `capacity/` says.
- **If one helps**, the follow-up is that knob at a second value and a second
  lineage. `reg_drop0_L2` significantly *worse* is also a finding (the existing
  dropout earns its place) and changes nothing.
- **Protocol is the lean model's, unchanged:** 300 epochs, patience 30,
  min-epochs 50, lr exp(−9), batch 128. Lean stops at 79-92 epochs, so there is
  room for a slower-converging arm; a fold that reaches epoch 300 was cut off
  by the ceiling, is flagged (`hit_ceiling`), and that arm is then re-run with
  a higher ceiling before it is read.
- `check_knobs` in the read-out compares each run's recorded dropout / weight
  decay with its arm; a mismatch means a flag did not arrive and the run is
  not read.
- Error bars: CV = sd across folds; TEST = bootstrap over isolates. Never on
  the same axis.

## Cost

Lean took 16.3 s/epoch and 1.94 GPU-hours for five folds (428 epochs). No arm
changes the cost of an epoch; a regularised arm can only run more of them.
Every arm gets 8 h, which covers all five folds running to the 300-epoch
ceiling (1,500 epochs = 6.8 h). The canary is one job, fold 0, 8 epochs, with
dropout 0.3, drug dropout 0.3 and weight decay 1.0 together — the AdamW branch
and dropout above 0.1 have never been exercised by a finished DrugFusion run.

```
bash experiments/regularisation/submit.sh canary          # DRY=1 by default
DRY=0 bash experiments/regularisation/submit.sh canary
DEPEND=<canary job> DRY=0 bash experiments/regularisation/submit.sh main
python experiments/regularisation/make_notebook.py        # then nbconvert via job.sbatch
```

## Files

`submit.sh`, `readout.py` (imports the statistics from
`experiments/capacity/readout.py`; adds the curve tables and `check_knobs`),
`figures.py`, `make_notebook.py`, `results.ipynb`.

## Not here

- Dropout on the head, the token input or the FiLM path (no dropout layer
  exists there; each would be a model change).
- Label smoothing, stochastic depth, mixup-style augmentation.
- A learning-rate or patience change alongside the regulariser.
- Held-out drugs: regularising the drug tower is most interesting for the six
  never-trained drugs, which is `experiments/drug_generalisation/`'s setting.
