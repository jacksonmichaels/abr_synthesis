# DrugFusion — handoff, 2026-11-19 (updated 16:10 UTC)

Brief for an agent taking over monitoring and experiment management.

Repo: `/scratch3/workspace/jacksonmicha_umass_edu-abr_synthesis/slim` (run
everything from there). Read `AGENTS.md` first. Python:
`/home/jacksonmicha_umass_edu/.conda/envs/abr_env/bin/python`. SLURM account
`pi_annagreen_umass_edu` via the `job.sbatch` wrapper. The repo is
**intentionally uncommitted** — do not commit.

---

## 1. What the model is

`P(susceptible | isolate, drug) = sigmoid(f(genotype, u_d))` — one logit per
(isolate, drug) pair, with the drug as an **input** rather than an output column,
so a drug absent from training can still be scored. The genotype tower is
LocusFusion v5_fixed, unchanged, reused through `encode_loci` / `fuse` /
`readout`.

Six insertion arms A0–A5 differ only in where the drug vector `u_d` joins.
**A3 (FiLM) is the user's chosen arm.**

## 2. The headline result — done, audited, quotable

| | CV | TEST |
|---|---|---|
| LocusFusion v5_fixed, 11 specialists (one per drug) | per-drug | per-drug |
| LocusFusion v5_fixed, one model, 11 drugs | 0.9038 ± 0.0066 | 0.8827 |
| DrugFusion A3, 11 distance channels (`df_I_A3_L2`) | 0.9180 ± 0.0041 | 0.9074 |
| DrugFusion A3, no distance (`df_Z_NODIST_L2`) | 0.9183 ± 0.0027 | 0.9098 |
| **DrugFusion A3 lean (`df_Z_LEAN_L2`, canonical)** | **0.9188 ± 0.0066** | **0.9048** |

DrugFusion vs the 11-drug model: **+0.0093 over 50 paired (fold, drug) cells,
p = 0.0051**, concentrated on the label-scarce drugs (ethionamide +0.0397,
moxifloxacin +0.0260, amikacin +0.0150); the four well-determined drugs are flat.
Reproduced 2026-11-19: +0.0093, p = 0.005072 for A3; +0.0082, p = 0.004912 for
the no-distance run that replaced it.

The single-drug gate ties: PZA 0.9587 vs 0.9573 (p = 0.31), ETO 0.8381 vs 0.8376
(p = 1.0).

**DrugFusion does NOT tie the eleven specialists — it loses to them.** Over the
same 50 paired cells (counts verified identical in all 55 (fold, drug) cells,
so the pairing is sound):

| DrugFusion run | vs 11-drug LF | vs 11 specialists |
|---|---|---|
| `df_I_A3_L2` | +0.0093, p = 0.0051 | **−0.0062, HL −0.0052, p = 2.4e-04, wins 12/50** |
| `df_Z_NODIST_L2` | +0.0082, p = 0.0049 | **−0.0073, HL −0.0059, p = 4.0e-05, wins 14/50** |

Macro CV: specialists 0.9238, DrugFusion 0.9183. This predates the no-distance
switch — A3 already lost by this margin. The defensible claim is "one model with
the drug as an input beats one model with eleven output columns", not "it matches
eleven separate models". The *gate* ties (single-task, one drug's rows); the
eleven-specialist comparison does not. Do not write "ties the specialists".

**Input parity was audited and is clean.** The audit was done on the 60-channel
families: 19 loci, 17 promoter windows, 11 proximity channels, the same
`MULTIDRUG.csv` split, identical capacity and identical training protocol.
DrugFusion and the 11-drug model have identical `val_ids_sha1` on all 5 folds;
each specialist's fold *k* is that same fold restricted to isolates with its
drug's label (verified: per-drug per-fold counts agree on all 55 cells, and every
specialist test set is exactly the labelled subset of the shared 3,619).
Two residual differences, both inherent: early stopping monitors macro AUC for
DrugFusion vs a single drug for a specialist; and DrugFusion has 881,537
parameters vs 658,177.

The canonical no-distance model is a deliberate **departure** from that parity:
it reads 49 of the 60 channels, dropping the eleven `site_proximity:*` ones. That
is the point of the run, not a defect — but it means "all three families get the
same 60 channels" is now true of `df_I_A3_L2` and not of the canonical model.

## 3. Held-out drugs — done, 10/10

7 of 10 beat their nearest-trained-classmate substitute; mean delta −0.0060.
Best: ethambutol +0.0714, isoniazid +0.0597, ethionamide +0.0477. Worst:
**amikacin −0.1758**.

**The amikacin finding matters and should be in any write-up.** Substituting
capreomycin's vector gives 0.9183, which equals amikacin's *trained* score of
0.9180 to four decimals — so the trained model's amikacin prediction carries
essentially no amikacin-specific information. Its own features give 0.7425 with
sens 0.943 / spec 0.361, i.e. saturated rather than discriminating. Mechanism:
amikacin's distinguishing target is `eis`, which no other drug targets, so with
amikacin held out nothing in training links `eis` to resistance.

General statement: **a held-out drug can only be scored through targets it shares
with trained drugs; the features that make it distinctive are the ones training
gave no signal to interpret.**

## 4. The canonical model — DECIDED 2026-11-19

`CANONICAL` in `make_results.py` is now **`df_Z_LEAN_L2`** — A3 with all
three free simplifications stacked: no distance channels (token width 49), a
shared locus encoder instead of the per-locus FiLM adapter, and no keyed
summary norm. **870,401 parameters**, 11,136 fewer than full A3.

It is canonical because it is **simpler at equal accuracy, not because it is
better**. CV 0.9188 ± 0.0066, TEST 0.9048. Against A3: +0.0004, p = 0.47.
Against the previous canonical `df_Z_NODIST_L2`: +0.0014, HL −0.0003, p = 0.69
over 50 cells — a tie — and it is **0.0050 WORSE on TEST** (0.9048 vs 0.9098)
with a **2.4× wider fold spread** (sd 0.0066 vs 0.0027; those are the JSON's
ddof=0 figures — the repo's error-bar estimator `make_results.fold_sd` is
ddof=1 and gives 0.0074 vs 0.0031, so the claim holds either way). The claim it supports
is "three mechanisms turn out to be unnecessary", not an accuracy gain.

Against the eleven specialists it is −0.0058, p = 0.0035 (A3 was −0.0062,
no-distance −0.0073): still a significant loss, see §2.

The previous canonical, for the record, was **`df_Z_NODIST_L2`** (A3, no distance
channels). The tie was confirmed: CV 0.9183 ± 0.0027 vs A3's 0.9180 ± 0.0041,
TEST 0.9098 vs 0.9074, paired over 50 cells mean −0.0011, HL −0.0013, p = 0.226,
`val_ids_sha1` identical on all 5 folds, no FAILED in the log. |HL| is inside
the documented ~0.002 drift, and the no-distance run has the tighter fold sd and
the better TEST.

Note the macro CV moved **+0.0003** while the paired cell mean moved **−0.0011**:
`cv_auc_mean` is macro over all 11 trained drugs *including* LEVOFLOXACIN, while
the Wilcoxon cells exclude it. The two disagree in sign only because of the drug
that cannot be tested.

`1978655` (single-distance, 5 folds) was left running rather than cancelled, to
turn the distance ablation into three measured points (11 channels / 1 / none)
instead of two. **It finished 2026-11-19T11:01:38, and it is the best of the
four**: CV 0.9221, TEST 0.9139, 880,385 parameters. Against canonical LEAN it is
+0.0037 mean, HL +0.0026, p = 0.037 over the 50 paired cells (hashes match) —
the only simplification comparison so far that comes out nominally significant,
though p is uncorrected and |HL| is only just outside the ~0.002 drift.

The price is wall clock and generality, not parameters: a drug-indexed channel
in the genotype token forces stage 1 to run per (isolate, drug) rather than once
per isolate, measured at **114.7 s/epoch against LEAN's 16.3**, 12.6 h against
1.9 h for the same 5 folds. It also means an unseen drug needs a new channel,
which breaks the held-out-drug setting in §3.

**Decision as of 2026-11-19: canonical stays `df_Z_LEAN_L2` for now, with a
likely move to single-distance pending a conversation with the user's labmate.**
Do not repoint `CANONICAL` without that decision.

### The original note, kept for the reasoning

The user has fixed the canonical configuration as **A3 + a single distance
channel** (`--prox-mode single`, token width 51). That re-run is in flight. But
a **no-distance** variant (token width 49) is being tested and, if it ties, the
user has already authorised promoting it instead — see §5.

Why no-distance would win: the genotype token then carries nothing indexed by the
drug set, so stage 1 is drug-independent and runs once per isolate (single-
distance makes it run per (isolate, drug), ~6× slower), and an unseen drug needs
no new channel. Evidence it should be harmless: only **25 of 209** (drug, locus)
pairs have any binding-site distance, and there are only **9 distinct distance
rows** across 11 drugs (AMK=KAN, LEVO=MOXI).

## 5. ACTION — DONE 2026-11-19

Carried out: `CANONICAL` repointed, `results.ipynb` regenerated and executed,
the two no-distance architecture figures are the canonical pair. `1978655` was
kept (see §4). The original instruction was:

1. Compare to `df_I_A3_L2` (CV 0.9180) with a paired Wilcoxon over the
   (fold, drug) cells, excluding LEVOFLOXACIN.
2. **If it ties** (within ~0.002, the documented run-to-run drift):
   - `scancel 1978655` — the 24-hour single-distance run becomes pointless
   - submit A3-no-distance as the canonical run
   - re-run `results.ipynb` so the three-way figure swaps its DrugFusion series
   - the two no-distance architecture figures become the canonical ones
3. **If it loses meaningfully**, keep `1978655`; single-distance is the middle
   ground.

Last reading before handoff: fold 3 of 5, epoch 61, val AUC 0.9170 — tracking.

## 6. The sweep, as it finished

| job | run | what | state |
|---|---|---|---|
| 1980471 | `df_Z_NODIST_L2` | A3, no distance channels — the decision run | done; was canonical, superseded by LEAN |
| 1980472 | `df_Z_SHAREDENC_L2` | `--locus-encoder shared` (drops the per-locus FiLM adapter) | **done, ties** |
| 1978654 | `df_A3_1dist_canary_L2` | A3 single-distance, 2 folds | **done** |
| 1978655 | `df_A3_1dist_L2` | A3 single-distance, 5 folds, 24 h | **done 11:01, CV 0.9221 / TEST 0.9139 — beats LEAN, see §4** |
| 1981036 | `df_Z_CODEBOOK_L2` | `--null-token codebook` | **done, borderline** |
| 1986403 | `df_A5_ec_L2` | arm A5, the locus prior — the co-resistance attack | **done, FAILS** — CV 0.8938, −0.0300, p = 3e-13 |
| 1986409 | `df_Z_LEAN_L2` | A3 + no-distance + shared encoder + no keyed norm, stacked | **done, NOW CANONICAL** — 870,401 params, width 49 |

`df_Z_LEAN_L2` is the cell §7 says was missing: it tests whether the three
individually-free simplifications are still free *in combination*. Its parameter
count confirms all three flags took effect — 881,537 − 1,408 − 4,864 − 4,864 =
870,401, and the width is 49, so the savings are additive even if the AUC is not.

Not DrugFusion, but in the same queue and **not mentioned in the original
handoff**: the `models/abstract/` sweep has started. `1980788` (`abc_ef_L2`,
effectfield canary) finished — CV 0.8853, TEST 0.8735, 7,719 parameters, fold 0
only. Pending: `1980792` graph canary, `1981002`/`1981006` the full effectfield
and graph runs, `1981004`/`1981007` their **shuffle** stages, which AGENTS.md
calls the gate that matters and the one DrugFusion fails.

## 7. Simplification results so far (all at A3, vs `df_I_A3_L2`)

| run | CV | Δ | p | Δ params |
|---|---|---|---|---|
| `df_Z_NOKEYNORM_L2` (no keyed summary norm) | 0.9171 | −0.0002 | 0.59 | −4,864 |
| `df_Z_SHAREDENC_L2` (shared locus encoder) | 0.9159 | −0.0006 | 0.51 | −4,864 |
| `df_Z_NODIST_L2` (no distance channels) | 0.9183 | −0.0011 | 0.23 | −1,408 |
| `df_Z_CODEBOOK_L2` (explicit per-locus codebook) | 0.9158 | −0.0023 | 0.12 | ±0 |
| **`df_Z_LEAN_L2`** (nodist + shared enc + no keynorm) | **0.9188** | **+0.0004** | **0.47** | **−11,136** |
| `df_X_NOENC_A3_L2` (drug tower without its transformer) | 0.9148 | −0.0018 | 0.035 | −132,480 |
| `df_X_MIN_A3_L2` (`genes_min`, 5 fields dropped) | 0.9144 | −0.0022 | 0.24 | −1,792 |
| `df_X_MINF_A3_L2` (`genes_min_frac`, no encoder, width 32) | 0.9098 | −0.0067 | 0.001 | −166,880 |
| `df_X_MIN32_A3_L2` (`genes_min`, no encoder, width 32) | 0.9108 | −0.0067 | 1.3e-5 | −166,912 |
| `df_A3_1dist_L2` (one distance channel, not eleven) | 0.9239 | +0.0040 | 0.047 | −1,152 |

Δ is the mean over the 50 paired (fold, drug) cells, so it can disagree in sign
with the macro CV column (LEVOFLOXACIN is in one and not the other). Holm within
the Z family is in the notebook; nothing in the Z family is significant. The
`df_A3_1dist_L2` row is NOT in the Z family — it is the third point of the
distance ablation, and at +0.0040, HL +0.0023, p = 0.047 (50 cells, hashes
match) it is the one row here that is nominally significant, uncorrected.

`df_Z_LEAN_L2` is the stacked cell: the three ties above, applied together.
It ties A3 (+0.0004, p = 0.47), so the three are jointly free, and it is now
canonical. The four single-piece runs remain single changes against
`df_I_A3_L2`, the 60-channel baseline, and **do not stack with each other** —
codebook in particular was never combined with anything. Verified
from the models themselves: NOKEYNORM/SHAREDENC/CODEBOOK all report token width
60, CODEBOOK at 881,537 parameters, identical to A3 (`--null-token codebook` is
parameter-neutral), while NODIST is the only one of those four at width 49 (`df_Z_LEAN_L2` is
the other width-49 run). So "the keyed norm
and the adapter are free to remove" is established against A3-with-distance, not
against the new canonical model. Three ties do not imply the combination ties;
if you want to adopt any of them on top of no-distance, that cell has to be run.

Read: the **keyed summary norm, the per-locus FiLM adapter and the distance
channels are all free to remove** — three ties, none approaching significance.
**Codebook is the one borderline case**: p = 0.12 is not significant, but it is
the largest Z delta, the sign is negative in 9 of 10 drugs, its TEST is 0.8976
against 0.9074, and it saves no parameters. It is a restructuring, so adopt it
for the structure if you want it, not for cost — the measurement does not pay
for it. Dropping the drug tower's
transformer costs ~0.002 for 132,480 parameters (76% of that tower) — a good
trade under the user's principle. Narrowing to width 32 costs real performance;
do not take MIN32.

Caution on `genes_min`: dropping both distance fields collapses the 24 gene
tokens from 20 distinct to 12, because `prox_closest` and `frac_within_8A` were
the only fields separating embA/embB/embC, gyrA/gyrB, rpoB/rpoC, rrs/rrl and
eis/tlyA. `genes_min_frac` (keeps `frac_within_8A`) exists but was never
submitted.

## 8. Never submitted, deliberately parked

- ~~the **A5** cell~~ — **submitted 2026-11-19 as job 1986403** (`df_A5_ec_L2`,
  `SCOPE=ec`, `FLOOR=0`). Arm A5 masks out loci outside the drug's own biology at
  both fusion and the readout and adds zero parameters over A2; it is the direct
  attack on the co-resistance confound in §9.
- ~~the `genes_min_frac` simplify cell~~ — **it was submitted and finished**
  as `df_X_MINF_A3_L2`: CV 0.9098, TEST 0.9009, 714,657 parameters. It is
  **not** the single change its name implies — its config is `drug_d=32,
  drug_encoder=0`, so it is MIN32 *plus* the restored `frac_within_8A` field,
  three changes from A3. Its delta (−0.0067, HL −0.0050) is indistinguishable
  from MIN32's (−0.0067, HL −0.0052) for 32 more parameters, so restoring
  `frac_within_8A` buys nothing measurable at width 32. The clean one-field
  test against A3 was never run.
- the `locus_emb` removal (needs a new flag in `models/locusfusion/network.py`) —
  the fourth rung of the user's codebook idea
- ~~the class-embedding ablation~~ — **built and submitted 2026-11-19** as one
  mechanism over the three blocks of a dense drug vector
  (`DenseDrugTokenTower.BLOCKS` = genes, class, chem): `--drug-block-ablate`
  (permanent), `--drug-block-dropout` (training only), and the same gate at
  scoring time in `models/drugfusion/vector_probe.py`. With `--train-extra`
  (train on some of the six extra drugs rather than holding all six out) these
  are the eight arms of `experiments/drug_generalisation/`, jobs
  2009800-2009813. **The gate there is the six never-trained drugs, not
  trained-drug CV**, and an arm has to beat the substitute, the shuffled run
  AND the drug-blind floor
- the `features` stage — **superseded** by `simplify`, do not run it

## 9. The co-resistance problem (the main open scientific issue)

Per-drug AUC restricted to isolates susceptible to the drug's classmates:
capreomycin **0.43** (below chance), ethambutol 0.66, pyrazinamide 0.73,
amikacin `nan` (n=97, one class empty). Isoniazid and rifampicin hold at ~0.92.
No insertion arm changes this. A5 is the proposed fix.

## 10. Conventions you must follow

- **Figures**: titles name the SUBJECT, never a conclusion. No explanatory asides
  drawn inside an image (no "note that", "see text"). Use
  `common/paper_style.py`. Save `.png` and `.pdf`, `pdf.fonttype 42`. Render and
  LOOK at the PNG before declaring done.
- **Error bars on every results plot where computable.** CV = ±1 sd across the 5
  folds; TEST = 95% bootstrap over isolates from `<TAG>_test_predictions.csv`.
  Never mix the two on one bar. Helpers: `auc_ci`, `test_ci`, `fold_sd`, `yerr`
  in `make_results.py`.
- **Significance**: exact paired Wilcoxon over (fold, drug) cells, Hodges-Lehmann
  CI, Holm correction. Run-to-run drift is ~0.002.
- **LEVOFLOXACIN has no feasible test cell** in lineage 2 (24 resistant). It
  trains but must never be scored; the notebooks blank it automatically.
- **Simplification style the user wants**: keep functionality, reduce how it is
  applied — one explicit per-locus codebook instead of four overlapping
  identity paths; localise where information enters. Add each change as a flag
  with the old behaviour as default; test rungs one at a time.
- **Cluster**: never train or load the token cache on the login node. The test
  suite (65 cases, ~7 min, CPU) is fine there:
  `python -m models.drugfusion.tests.test_drugfusion`.

## 11. Where things live

| what | where |
|---|---|
| results notebook | `models/drugfusion/results.ipynb`, generated by `make_results.py` |
| run inventory | `models/drugfusion/run_summary.ipynb`, generated by `make_run_summary.py` |
| architecture notebook | `models/drugfusion/architecture.ipynb`, generated by `make_architecture.py` |
| architecture figures | `models/drugfusion/arch/`, one module per group, contract in `arch/CONTRACT.md` |
| render + verify everything | `bash models/drugfusion/arch/render.sh`, as a `-p cpu` job |
| poster matrix map | `arch_matrix_map.png` (46 x 101.8 in, 43 matrices) + `_preview.png`, from `arch/fig_map.py` on the `common/matrix_map/` library |
| simplification figure | `fig_sel_simplify.png`/`.pdf`, notebook "Selection 4" |
| architecture figure descriptions | `models/drugfusion/FIGURES.md` |
| design doc | `models/drugfusion/design.md` |
| drug-generalisation arms + the vector probe | `experiments/drug_generalisation/` |
| sweep launcher | `models/drugfusion/submit.sh` (DRY=1 by default) |

All three notebooks are regenerated by their `make_*.py` and then executed with
`jupyter nbconvert --to notebook --execute --inplace`. **Do not set
`MPLBACKEND=Agg`** — it makes `plt.show()` a no-op and strips embedded figures.

**Checking that a notebook executed is not checking that it is right.**
`arch/verify.py` checks the executed notebook *contains* what it should: cells
that raised, cells never executed, `show()` cells that embedded no image,
`[FAILED]` lines in stdout, and figure stems with no file on disk.
`architecture.ipynb` has twice executed with zero errors and zero embedded
figures. `make_architecture.py` also compiles every generated code cell before
it will write the notebook.

**Use `-p cpu` for renders.** `cpu-preempt` advertises idle nodes but does not
schedule them: six renders sat 40 minutes on Priority there while the same jobs
backfilled on `cpu` in under a minute.

## 12. Gotchas

- **The architecture figures were rebuilt from scratch on 2026-11-19** around
  `df_Z_LEAN_L2`, every one from the trained checkpoint on real isolate
  `SAMEA1118476`. Six modules were deleted; `FIGURES.md` gives each reason.
  The one that matters: `fig_matrices.py` ignored the `.npy` header's
  `fortran_order` and `Y.npy` is column-major, so **every figure it drew
  carried a different isolate's phenotype labels.**
- **A `--no-distance` run's JSON misreports its own input.** `train.py:419`
  computes `token_width` as `C_BASE + len(drugs)` unconditionally, so
  `df_Z_NODIST_L2` records `token_width` 60, a `channels` list containing all
  eleven `site_proximity:*` entries, a populated `distance` block and
  `capacity.prox_mode = "per_drug"` — none of which it used. The model really
  is the no-distance one: `n_params` is 880,129 against A3's 881,537, a
  difference of exactly 11 × 128 = 1,408, the input projection shedding the
  eleven channels. (An earlier version of this note cited `FIGURES.md` for the
  880,129 figure; `FIGURES.md` documents 870,401, the lean model, not this one.) The **training log is correct** — it prints
  `880,129 parameters ..., token width 49` — so the discrepancy is purely in the
  JSON serialisation at `train.py:419`. **Anyone auditing input parity from the
  JSON alone will wrongly conclude the no-distance run used distance channels.**
  Cross-check against the log line or `n_params`, or fix the recording (not yet
  done — it changes the output schema, so it needs the user's call).
- **The stacked CNN was matched on everything but promoter windows.**
  `modalities/loader.py` gives a single-drug run only that drug's WHO
  regulatory set (1-3 regions) while a multi-drug run gets the union (17), so
  the `cnn19all_L2` cells saw 1-3 promoters against LocusFusion's 17. Split,
  folds (`val_ids_sha1` identical in 55/55), test set, protocol and all 19 loci
  of DNA/protein/biophysical input DO match. The gap handicaps the CNN, so the
  measured tie (DrugFusion +0.0018, p = 0.35 over 50 cells) stands, but no
  "DrugFusion beats the CNN" claim can rest on those runs. Closed by
  `--regulatory-union` (new flag, default off) and the `cnn19reg_L2` re-run.
- **The I-SHUF p-value has two values in circulation.** `AGENTS.md` says the
  shuffled-feature control ties A2 at **p = 0.99**; recomputed the repo's
  standard way (`variants.paired("df_I_SHUF_A2_L2", base="df_I_A2_L2")`, exact
  paired Wilcoxon over the 50 scorable (fold, drug) cells, LEVOFLOXACIN
  excluded) it is **p = 0.833**, delta -0.0007, HL -0.0004. The conclusion is
  the same either way -- the shuffled control is indistinguishable from the arm
  it shuffles, so the drug vectors are read largely as an identifier rather
  than as chemistry -- but the two numbers are different statistics, most
  likely 5 folds of macro AUC versus 50 (fold, drug) cells. Quote one and name
  its unit; `arch/fig_drug.facts()["shuffled_control"]` carries the 0.833
  version with its method stated.
- Arm A4 produced all-NaN logits until 2026-11-18. Cause: torch's native
  TransformerEncoder fast path coerces a float additive `mask=` to boolean, so a
  live bias masked every key. Fixed with a `reference_attention()` context
  manager around A4's and A5's loops. **Any A4 result older than that fix is
  invalid.**
- The GI matrix covers 15 of 19 loci; `eis`, `ethR`, `rrl`, `rrs` are absent, so
  AMIKACIN and KANAMYCIN get an all-zero GI row and A4 reduces to A3 for them.
- `representations.build()` defaults to `"genes"` while `train.py` defaults to
  `genes_dense` — a real behaviour difference, not a doc bug.
- Ethionamide rides the known `ethA` MSA insertion bug in Sai's data; all models
  share it equally, so comparisons are fair but an ETO number is partly an
  input artefact.
