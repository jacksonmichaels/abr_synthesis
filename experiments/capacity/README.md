# Capacity: where could the lean DrugFusion model use more parameters?

**Question.** Is there a module of the canonical model (`df_Z_LEAN_L2`: A3,
no distance channels, shared locus encoder, no keyed summary norm; 870,401
parameters) where more parameters buy validation AUC, with **no new input and
no new module** — only a wider or deeper version of what is there?

Built 2026-11-20. Nothing here changes model code; every arm is existing flags.

## Where the parameters are

`python -m experiments.capacity.param_table` (CPU, no data) builds each model
from the canonical checkpoint's config and counts by module.

| module | parameters | share | knob (flag) |
|---|---:|---:|---|
| token input: `tok_proj` (49 -> 128), `pos_proj`, `null_proj`, `locus_emb`, `null_emb`, norm | 16,128 | 1.9% | `--d-model` only |
| stage 1, per-locus encoder (2 layers, shared across loci) | 264,960 | 30.4% | `--enc-layers`, `--enc-dim-ff`, `--d-model`, `--nhead` |
| drug tower (5 field embeddings, class + chemistry context, 1 layer, `out`) | 173,824 | 20.0% | `--drug-d` (width), `--drug-encoder` 0/1; **depth has no flag** |
| drug -> genotype: `film` (33,024) + `q_proj` (16,512) | 49,536 | 5.7% | `--d-model` only |
| stage 2, across-locus encoder (2 layers) | 264,960 | 30.4% | `--fusion-layers`, `--fusion-dim-ff`, `--d-model` |
| readout: pooling attention + norm (+ 1,408 unused `drug_queries`) | 67,712 | 7.8% | `--d-model` only |
| head: `fc1` (128 -> 256) + `fc_out` | 33,281 | 3.8% | `--hidden` |

`--head-hidden`, `--drug-hidden` and `--d-block` exist as flags but configure
arm A1 and the flat-vector tower; at A3 with `genes_dense` they change nothing.
The feed-forward width is 2 x `d_model` in every transformer layer (the usual
ratio is 4).

## What the finished runs already say

All on lineage 2, eleven drugs. Paired numbers are over 50 (drug, fold) cells
(LEVOFLOXACIN out); `ΔTEST` is one difference of macro TEST AUC, no interval.

| removed | Δ params | paired Δ CV | HL [95% CI] | p (50 cells) | ΔTEST |
|---|---:|---:|---|---:|---:|
| drug tower's transformer layer (`df_X_NOENC_A3_L2` vs `df_I_A3_L2`) | −132,480 | −0.0018 | −0.0022 [−0.0043, −0.0001] | 0.035 | +0.0030 |
| drug tower to width 32, no layer, 5 fields fewer (`df_X_MIN32_A3_L2`) | −166,912 | −0.0067 | −0.0052 [−0.0078, −0.0033] | 1e-5 | −0.0130 |
| per-locus FiLM adapter (`df_Z_SHAREDENC_L2`) | −4,864 | −0.0006 | −0.0008 [−0.0034, +0.0019] | 0.51 | −0.0037 |
| keyed summary norm (`df_Z_NOKEYNORM_L2`) | −4,864 | −0.0002 | −0.0007 [−0.0034, +0.0024] | 0.59 | −0.0101 |
| the whole across-locus stage (`lf_nofuse_A3_L2` vs `df_Z_NODIST_L2`) | −264,960 | +0.0009 | +0.0014 [−0.0007, +0.0034] | 0.15 | −0.0140 |

Three further observations, none of them a test:

- **The lean model over-fits; it is not short of capacity to fit.** In every
  fold validation AUC peaks early (best epochs 34, 60, 47, 62, 58) while
  training loss is still falling, and by the time patience ends it has dropped
  0.012 below its peak (mean over 5 folds). Every
  eleven-drug DrugFusion run on disk shows the same drop (0.007-0.016).
- **Size has not tracked AUC anywhere in the range we have.** 615k (no stage 2)
  to 881k parameters all sit at CV 0.915-0.920; `effectfield` reaches CV 0.910
  with 7,719.
- **The drug tower is the only module that has ever cost anything to shrink**,
  and its TEST moved the other way for the layer alone. MIN32 changes width,
  layer and fields at once, so it does not isolate width.

The weak drugs are the label-scarce ones (ETHIONAMIDE CV 0.838, MOXIFLOXACIN
0.874, CAPREOMYCIN 0.882, AMIKACIN 0.889, against INH/RIF above 0.97), which is
where more parameters are least likely to help.

**Read before running: capacity is probably not the bottleneck.** The expected
outcome of this experiment is six ties. It is run because that expectation
rests on removals and on training curves, not on one direct test, and a clean
null closes the question.

## Arms

Each is the canonical flags plus one change. Ordered by how much prior evidence
points at the module.

| run | change | flags | parameters | x lean |
|---|---|---|---:|---:|
| `cap_drug256_L2` | drug tower width 128 -> 256 | `--drug-d 256` | 1,339,009 | 1.54 |
| `cap_enc4_L2` | stage 1 depth 2 -> 4 | `--enc-layers 4` | 1,135,361 | 1.30 |
| `cap_ff512_L2` | feed-forward 256 -> 512, both stages | `--enc-dim-ff 512 --fusion-dim-ff 512` | 1,133,569 | 1.30 |
| `cap_fuse4_L2` | stage 2 depth 2 -> 4 | `--fusion-layers 4` | 1,135,361 | 1.30 |
| `cap_head512_L2` | head hidden 256 -> 512 | `--hidden 512` | 903,681 | 1.04 |
| `cap_wide256_L2` | every width doubled | `--d-model 256 --enc-dim-ff 512 --fusion-dim-ff 512 --hidden 512` | 3,411,969 | 3.92 |

Why these: the drug tower is the one module with a measured cost to shrinking;
stage 1 is the only place variants are read, so it is where extra depth could
extract something new; a feed-forward ratio of 2 is the one unusually small
width in the model; stage 2 is included because it is 30% of the model even
though removing it ties (expected null); the head is the cheapest possible
answer; `d_model` is the only knob that reaches the token input, FiLM and the
readout, and is the "all of the above" arm.

Reference: `outputs/results/drugfusion/df_Z_LEAN_L2` (job 1986409), not re-run.

## Decided before running

- **Unit and test.** Exact paired Wilcoxon over the 50 (drug, fold) validation
  cells against `df_Z_LEAN_L2`, Hodges-Lehmann estimate and CI, **Holm over the
  six rows**. Pairing is refused if `val_ids_sha1` differs.
- **An arm "helps"** only if its Holm-adjusted p < 0.05 with HL > 0 **and**
  its TEST difference (bootstrap over test isolates, same resamples for both
  runs) does not have a CI wholly below zero. Identical runs drift ~0.002 CV in
  the first fold of a process, so a significant delta of that size is not
  adopted on one seed either.
- **A tie is the result**, not a reason to try a bigger version. If all six
  tie, the entry closes as "capacity is not the bottleneck at 19 loci".
- **If one helps**, the follow-up is that one knob at a second value and a
  second lineage, not a combination of arms.
- Error bars: CV = sd across folds; TEST = bootstrap over isolates. Never on
  the same axis.

## Cost

Lean took 16.3 s/epoch and 1.94 GPU-hours for five folds (428 epochs). The
1.3x arms get 6 h, `cap_wide256_L2` 12 h. Stage 1 runs over 19 loci x 17 tokens
per isolate at batch 128, so memory at width 256 is far inside 23 GB; the
canary (fold 0, 8 epochs of the widest arm) measures both before `main` goes.

```
bash experiments/capacity/submit.sh canary          # DRY=1 by default
DRY=0 bash experiments/capacity/submit.sh canary
DEPEND=<canary job> DRY=0 bash experiments/capacity/submit.sh main
python experiments/capacity/make_notebook.py        # then nbconvert via job.sbatch
```

## Not here (each needs a flag that does not exist)

- **A deeper drug tower.** `DenseDrugTokenTower` hard-codes one layer
  (`nn.TransformerEncoder(..., 1, ...)` in `models/drugfusion/network.py`); a
  `drug_layers` entry in `DF_DEFAULTS` passed to that call would do it.
- **Drug-tower feed-forward width**, fixed at `2 * d` in the same call.
- **A deeper head** (one more `Linear(hidden, hidden)` between `fc1` and
  `fc_out` in `models/locusfusion/network.py`).
- **More capacity in the FiLM generator** (`film` is one `Linear(128, 256)`; a
  hidden layer there is the "drug conditions extraction" path).
- Regularisation instead of capacity (`--dropout`, `--weight-decay` exist) is
  the other reading of the over-fitting signal and is a different experiment.
