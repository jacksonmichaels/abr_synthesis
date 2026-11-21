# drug_arbitrary

**Question.** Can **binding-site distance alone** serve as the entire drug
representation — the only drug input that is content rather than identity, and
the only one computable for a drug never seen in training?

The motivation is the user's goal of a model taking an arbitrary drug and an
arbitrary genome. The drug half is currently blocked, by four results that
share no architecture:

- Scoring-time block knockout on existing checkpoints
  (`experiments/drug_generalisation/results/probe/probe.csv`, 11,616 rows):
  knocking out `genes` costs **−0.0667** trained / **−0.0380** held-out;
  `class` −0.0033 / −0.0003; `chem` −0.0093 trained but **+0.0185 held-out** —
  removing chemistry *helps* an unseen drug.
- The shuffled-feature control **ties** (HL −0.0007, p = 0.63 over 50 cells):
  every drug feature is read as an **identifier**, not as content.
- `effectfield` and `graph` tie their own shuffles too
  (`experiments/abstract_models/`).
- No arm passes the held-out-drug gate.

The one exception on record is **`df_A3_1dist_L2`** (`--prox-mode single`),
CV 0.9239 / TEST 0.9139 (11-drug macro), +0.0040 over `df_Z_LEAN_L2`
(p = 0.047 uncorrected, would not survive Holm). It is the best DrugFusion
number recorded and the only arm where a drug-indexed channel in the
**genotype** token makes stage 1 run per (isolate, drug) — i.e. where the drug
actually modulates genotype feature extraction. It was shelved partly because
"an unseen drug needs a new channel", which for a structure-derived channel is
false: given a new drug's structure you can compute per-residue distances
without having trained on it.

So the arm is: **drug input = distance only.** No gene list, no class block, no
chemistry.

---

## 1. The feasibility finding, before anything was built

### 1a. Structure coverage is 19-locus only. The genome axis is blocked.

`modalities/structure/alphafold/` holds **17 AlphaFold models**
(+ `manifest.json`), every one of them a locus of `LOCI_19`.
`modalities/structure/binding_sites/distances.npz` has **25 (drug, locus) rows
out of 11 × 19 = 209**, over **13 of the 19 loci** (eis, embB, ethR, gid,
gyrA, gyrB, inhA, katG, pncA, rpoB, rpsL, rrl, rrs).

Two coverage facts worth separating. First, `distances.npz` is the only copy of
the numbers that exists inside `slim`: the four drug-bound ribosome mmCIFs that
`build_distances` reads for STR / KAN / AMK / CAP live in
`archive/2026-11-17/structures/ribosome`, and `paths` has no entry pointing
there, so **`build_distances.build()` cannot be re-run from `slim` as it
stands**. Adding a new drug's *ribosome* row needs that directory restored.
Adding a new drug's *protein-site* row does not — `sites.json` plus the
AlphaFold models are both present.

There is **nothing** for the other 6,757 GenomeFusion loci. `paths.GF_REFS` is
the RLC mask, DeJesus essentiality and Mycobrowser — no structures. So:

> **The drug axis and the genome axis cannot be combined in one arm today.**
> A whole-genome distance-only arm would have an all-missing distance channel on
> >99% of its loci, which is a drug-blind run wearing a distance label.

This experiment is therefore scoped to the **19-locus LocusFusion tower**, and
the genome combination is recorded as **blocked on structures**, not tried and
failed. Unblocking it needs per-locus structures (or a per-locus "no structure"
channel that is honest about it) for the genome partition, which is a modelling
project of its own.

Nothing here substitutes zeros for a missing distance. `DIST_MISSING = −1` and,
under `--prox-mode single`, the channel is split into a **value and an explicit
`site_proximity_known` flag**, so "we do not know" is stated rather than encoded
as a number (`models/locusfusion/network.py:tokens`).

### 1b. The distance is a property of the LOCUS, not of the drug, for 10 of 25 rows

`sites.json` defines a protein site by **its residues on a locus**, and
`build_distances.build()` caches `site_cache[locus]` and assigns *the same array*
to every drug binding that site. Measured, per locus, over the drugs that have a
row there:

| locus | drugs | distinct rows |
|---|---|---|
| eis | AMK, KAN | **1** |
| gyrA | LEVO, MOXI | **1** |
| gyrB | LEVO, MOXI | **1** |
| inhA | INH, ETO | **1** |
| embB, ethR, gid, katG, pncA, rpoB | 1 each | 1 |
| rpsL | STR, KAN, AMK, CAP | 4 |
| rrl | KAN, AMK, CAP | 3 |
| rrs | STR, KAN, AMK, CAP | 4 |

Only the ribosome rows are genuinely per-drug, because they are measured to the
**drug's own atoms** in a drug-bound structure. Everything else is per-locus
geometry, drug-selected. So a distance-only drug representation is, for 10 of
the 25 rows, a lossy re-encoding of the **target-gene list** — the `genes` block,
whose knockout is the expensive one.

Over the 11 modelled drugs the whole table has **10 distinct rows** (LEVO = MOXI
exactly). It is still a near-perfect drug identifier, which is why the shuffle
control below is non-negotiable.

### 1c. On the six never-trained drugs the arm is pinned to a baseline it must beat

As the code stands, `proximity_table` leaves a drug with no entry at
`DIST_MISSING` everywhere, so **all six never-trained drugs have an all-missing
distance row** and share it:

```
11 distinct rows over 17 drugs
  ... RIFAMPICIN | ISONIAZID | PYRAZINAMIDE | ETHAMBUTOL | STREPTOMYCIN
  LEVOFLOXACIN, MOXIFLOXACIN | AMIKACIN | KANAMYCIN | CAPREOMYCIN | ETHIONAMIDE
  ALL-MISSING  OFLOXACIN, PROTHIONAMIDE, PAS, CYCLOSERINE, AMOXICILLIN, RIFABUTIN
```

Filling in every row we can legitimately derive (`--extra-drug-sites`, from the
same `sites.json` residue lists) gives the **best possible** distance-only
representation of those six:

```
RIFAMPICIN, RIFABUTIN | LEVOFLOXACIN, MOXIFLOXACIN, OFLOXACIN |
ETHIONAMIDE, PROTHIONAMIDE | ... | ALL-MISSING  PAS, CYCLOSERINE, AMOXICILLIN
```

- **OFLOXACIN ≡ LEVOFLOXACIN**, **RIFABUTIN ≡ RIFAMPICIN**, **PROTHIONAMIDE ≡
  ETHIONAMIDE**, *bit-identical*. Ofloxacin is the racemate whose S-enantiomer
  is levofloxacin; rifabutin binds the same rifamycin pocket of RpoB;
  prothionamide is activated by EthA to the same InhA–NAD adduct. This is not an
  approximation we chose — it is what the site definition is.
- **PAS, cycloserine and amoxicillin** have no target inside the 19 loci, so
  there is nothing to measure a distance to. Their channel is "no distance
  anywhere", which is the drug-blind input.

Identical input ⇒ identical logits for **any** weights, trained or not. So on
the six never-trained drugs:

| drug | distance-only input | consequence for the gate |
|---|---|---|
| OFX | = LEVOFLOXACIN's | Δ vs the nearest-trained-classmate substitute is **exactly 0** |
| RFB | = RIFAMPICIN's | Δ vs substitute **exactly 0** |
| PTH | = ETHIONAMIDE's | Δ vs substitute **exactly 0** |
| PAS, CYS, AMX | no distance at all | drug-blind: Δ vs the floor is 0 by construction |

**The never-trained-drug gate is therefore degenerate for this arm.** Every one
of the six is pinned, as an identity, to one of the two references the gate
requires it to beat. It cannot be passed, and failing it would carry no
information. That is proved without training, in
`models/drugfusion/tests/test_distance_only.py`
(`test_a_never_trained_drug_gets_its_classmates_logits_exactly`,
`test_the_three_drugs_with_no_site_are_drug_blind_under_distance_only`).

The reason is not an implementation gap. The six were selected by label count
(≥100 lineage-2 TEST labels, `models/drugfusion/extra_drugs.py`), and **every
one of them is either a same-site analogue of a trained drug or has no target in
the 19 loci**. Docking would not change it: OFX and LEVO are the same molecule,
PTH and ETO converge on the same adduct. The drugs that would have a genuinely
novel site inside the 19 loci are linezolid and clarithromycin (both bind rrl at
sites no trained drug uses) — and they have **2 and 6 resistant isolates** in the
held-out lineage, so no AUC exists for them at any sample size.

### 1d. A by-product: `has_structure` is a "never trained" flag in every 17-drug run

`genes_dense` — the canonical drug representation — carries `has_structure`,
`prox_closest` and `frac_within_8A` per (drug, gene). Measured over the 17-drug
table: **all 11 trained drugs have `has_structure = 1` on at least one token;
all 6 never-trained drugs have it 0 on every token.** Those three fields are the
*only* thing separating OFLOXACIN's drug vector from LEVOFLOXACIN's (cosine
0.8965; `cat`, `mask`, `ctx_cat` and chemistry are all equal, `cont` is not), so
the recorded "OFX vs LFX vectors not identical" is **entirely an artefact of our
own structure coverage**, exactly as `extra_drugs.py` says it should not be.

This does not leak labels, but it does make the six systematically
out-of-distribution through a property of our pipeline. `genes_min` exists and
drops precisely those three fields (`representations.MIN_DROP`). Worth a
re-read of `experiments/drug_generalisation/` with `--drug-repr genes_min`;
recorded here, not acted on.

---

## 2. The mechanism, and what had to change

`--drug-block-ablate genes,class,chem` zeroes all three blocks, which makes
`u_d` **constant across drugs**. On its own that is the drug-blind floor. The
distance channels live in the **genotype** token, so they can survive it — but
only in one mode. Measured on logits (same isolates, 11 drugs, synthetic loci,
real distance table, untrained weights):

| configuration | `max abs(u_d − u_0)` | `max abs(logit_d − logit_0)` | verdict |
|---|---|---|---|
| `--prox-mode single` + all three ablated | 3.6e-07 | **9.8e-04** | **drug-conditioned** |
| `--prox-mode per_drug` + all three ablated | 3.6e-07 | 1.0e-07 | floor |
| `--no-distance` + all three ablated | 5.5e-07 | 2.1e-07 | floor |
| `--prox-mode single`, nothing ablated | 1.42 | 1.0e-03 | both inputs |

So **`--prox-mode single` is load-bearing**: under `per_drug` every drug's
channel sits in every token, the token is the same whichever drug is asked
about, and the run is a floor wearing a distance label. Under `single` the token
carries the queried drug's distance, `encode_loci` runs per (isolate, drug), and
the logit genuinely depends on the drug through the genotype path with `u_d`
constant. No existing flag needed changing to get the arm itself.

Three things were added. **Old behaviour is the default in every one.**

| change | where | why |
|---|---|---|
| `shuffle_proximity_rows(prox, seed, keep=())` + `proximity_groups(prox)` | `models/locusfusion/network.py` | the shuffle control. It permutes **groups of identical rows**, not rows, so drugs that shared a row still share one — otherwise the shuffle makes LEVO/MOXI distinguishable when the unshuffled arm cannot tell them apart, and the control would be measuring capacity. The permutation is a derangement over groups; `keep` slots (held-out drugs) are left alone and left out of the grouping, so a trained drug sharing a site with a held-out one is still shuffled. Own rng stream, so the global rng does not move. |
| `--shuffle-distance SEED` | `models/drugfusion/train.py` | exposes it. Refused with `--no-distance`. |
| `--extra-drug-sites` | `models/drugfusion/train.py`, `extra_drugs.EXTRA_DRUG_SITES` + `extra_drug_distances()` | gives OFX / RFB / PTH the per-residue distance of the site they bind, so a 17-drug distance-only run is not silently all-missing on all six. It **refuses** to copy a ribosome locus's array, where the distance really is per drug. Requires `--extra-drugs`; refused with `--no-distance`. |
| `drug_input` in the result JSON | `models/drugfusion/train.py:_drug_input` | **what the drug input actually was**, read off the trained model and the distance table, never off the command line: `blocks_live`, `drug_tower_is_a_drug_input`, `prox_mode`, `distance_is_a_drug_input`, `conditioned_by` (empty = a drug-blind floor however the run is named), and `distance_table` with the row groups, the drugs with no distance at all, the shuffle map and whether extra sites were filled. This also closes the pre-2026-11-20 gotcha: token width and channels already come from `layout.describe_input`, and now the *drug side* is recorded the same way. |

Tests: `python models/drugfusion/tests/test_distance_only.py` (CPU, no
training, real distance table, synthetic loci).

---

## 3. Arms

Common to every run: lineage 2 held out, arm **A3**, `--drug-repr genes_dense`,
`--drug-block-ablate genes,class,chem`, the shared
`heldout_2/MULTIDRUG.csv` split, 300 epochs / patience 30 / min 50.

### Stage `main` — 11 drugs, the question that can be answered

| run | flags beyond the common set | role |
|---|---|---|
| `da_dist_only_L2` | `--prox-mode single` | **the experiment**: distance is the whole drug input |
| `da_dist_shuf_L2` | `--prox-mode single --shuffle-distance 0` | **the control that matters**: the same table, rows permuted across drugs. Identity stays exactly as learnable; the drug → geometry correspondence is gone. If this ties, distance is read as identity too |
| `da_blind_floor_L2` | `--no-distance` | the floor every number is read against: `u_d` constant and no distance, so one score serves all 11 drugs |
| `df_A3_1dist_L2` | *exists, not re-run* | single distance **plus** the full drug vector. CV 0.9239 / TEST 0.9139 |
| `df_Z_LEAN_L2` | *exists, not re-run* | no distance, full drug vector; the canonical model. CV 0.9188 / TEST 0.9048 |

### Stage `heldout` — 17 drugs, staged but NOT recommended

| run | flags | role |
|---|---|---|
| `da_dist_only_17_L2` | `--extra-drugs --extra-drug-sites --prox-mode single` | **verification, not a test** (§1c): it must reproduce OFX = LEVO, RFB = RIF, PTH = ETO and PAS = CYS = AMX exactly |
| `da_dist_shuf_17_L2` | the same plus `--shuffle-distance 0` | its control |
| `dg_blind_L2` | *exists in `experiments/drug_generalisation/`, not re-run* | the 17-drug floor: the same flags as `da_blind_floor_L2` with `--extra-drugs` |

`heldout` is staged so the decision is explicit rather than forgotten, with the
recommendation **do not submit it**: ~38 GPU-h to confirm an equality that
`test_distance_only.py` already proves for arbitrary weights in under a minute
on a CPU. If it is run anyway, it is to measure *where* the pinned score lands,
not whether the gate passes.

Every 17-drug job exports `ABR_PHENOTYPE_CSV` (the token cache key hashes the
phenotype path), as `submit.sh` does for both stages.

---

## 4. The gate, decided before running

**The gate briefed for this arm — the six never-trained drugs against the
floor, the substitute and the shuffle — is degenerate here**, for the reason
proved in §1c, and no verdict will be read off it. What replaces it is stated
in full before any job is submitted:

1. **The primary question is read on trained drugs, and it is `da_dist_only`
   against `da_dist_shuf`, not against the floor.** Exact paired Wilcoxon over
   the 50 scorable (fold, drug) cells, Hodges-Lehmann CI, Holm across this
   family, LEVOFLOXACIN excluded as everywhere in the repo. `|HL| < ~0.002` is
   run-to-run drift and is a tie.
   - A permuted distance row is **still a unique per-drug key** — the shuffle is
     a bijection on row groups — so it preserves identity exactly and destroys
     only the drug ↔ geometry correspondence. That is what makes this the valid
     test: beating it cannot be identity memorisation.
2. **`da_dist_only` must also beat `da_blind_floor`.** If it does not, the
   distance channel carries nothing at all and question 1 is moot.
3. **Reading the three outcomes** (fixed now, so the result cannot be
   re-interpreted later):
   - `dist_only > shuf` and `dist_only > floor` → the architecture reads
     geometry as geometry. The blocker on "arbitrary drug" is then structure
     coverage, which is actionable: dock a drug with a distinct site in the 19
     loci and find a held-out drug with enough resistant isolates.
   - `dist_only ≈ shuf`, both `> floor` → distance is a fourth feature read as
     an identifier. Four mechanisms then fail the same gate, and **"arbitrary
     drug" should be dropped as a goal** for this data.
   - `dist_only ≈ floor` → the channel is not read at all; `df_A3_1dist_L2`'s
     +0.0040 came from its interaction with the drug tower, not from geometry.
4. **CV is the unit for trained drugs; the isolate is the unit for a held-out
   drug.** CV error bars are the sd across the five folds; TEST error bars are a
   bootstrap over the lineage-2 isolates. The two are never mixed. A held-out
   drug has one score (the best fold's model on TEST), so it gets the
   2,000-resample paired bootstrap of
   `experiments/drug_generalisation/readout.py` (`drug_bootstrap`), reused here
   rather than rewritten, and never the (fold, drug) Wilcoxon.
5. **Quote `test_macro_auc_scorable`**, never the 11-drug macro that includes
   LEVOFLOXACIN (24 R / 105 S on lineage-2 TEST). When a 17-drug run is compared
   to an 11-drug one, every number is recomputed over `trained_drugs`.
6. **Score groups are read from the predictions, not assumed.** Under
   distance-only conditioning the score columns of two drugs are identical
   exactly when their distance rows are, so:
   - 11 drugs: **LEVO and MOXI are one score** read against two label sets. The
     Wilcoxon cells already exclude LEVO, so the 50 cells are unaffected, but
     MOXI's number is a shared one and is labelled as such.
   - 17 drugs with `--extra-drug-sites`: four shared groups (§1c).
   - `score_groups` must be called with `tol=1e-6`, not the default `tol=0`.
     Re-measured on `dg_blind_L2`: its columns fall into **two** groups, not the
     three on record — the 14 drugs with gene tokens (pairwise max abs diff
     **2.1e-07**, i.e. float noise) and the 3 with an empty gene list (max abs
     diff **0.86**, a genuinely different constant, because a drug with no gene
     token takes the `out`-bias path in `DenseDrugTokenTower.forward`). The
     `HANDOFF.md` "three score groups" line should be corrected to two.
   - So the drug-blind floor has **two** constants, not one, and a per-drug
     comparison against it must use the constant for that drug's group.
7. **Distance-only changes the score groups relative to `dg_blind_L2`**: the
   floor's grouping is "has gene tokens / does not", the distance-only grouping
   is "shares a binding site / has none". It does not fix the PAS/CYS/AMX
   collapse — they have no site either — and it adds OFX→LEVO, RFB→RIF,
   PTH→ETO.

---

## 5. Cost

| stage | jobs | per job | total |
|---|---|---|---|
| `canary` | 3 | fold 0, 8 epochs; ≤1 h | **~0.8 GPU-h** |
| `main` | 3 | `da_dist_only` ~12.6 h, `da_dist_shuf` ~12.6 h, `da_blind_floor` ~1.9 h | **~27 GPU-h** |
| `heldout` (not recommended) | 2 | ~19 h each | ~38 GPU-h |

Scaled from measured runs: `df_A3_1dist_L2` took **12.59 h** for 5 folds at 11
drugs with `--prox-mode single` (114.7 s/epoch against `df_Z_LEAN_L2`'s 16.3 —
stage 1 runs per (isolate, drug) instead of once per isolate); `df_Z_LEAN_L2`
took 1.94 h; `df_TESTDRUGS_L2` took 2.89 h at 17 drugs with no distance, so the
17-drug single-distance arms scale to 12.59 × 2.89 / 1.94 ≈ 19 h. Walltime is
set to 24 h for `main` and 36 h for `heldout`; the `gpu` partition allows 5 days.

The canary is not optional here. `da_dist_only` is the first run in the repo
where the *only* drug input is two channels of 51 in the genotype token, and
whether it trains at all — rather than collapsing to the floor — is unknown.

---

## 6. Running it

```bash
# tests: CPU, no training, no pytest
sbatch -c 4 job.sbatch bash -c 'python models/drugfusion/tests/test_distance_only.py'

bash experiments/drug_arbitrary/submit.sh canary 2     # dry run; DRY=0 submits
DRY=0 bash experiments/drug_arbitrary/submit.sh canary 2
DRY=0 DEPEND=<canary ids> bash experiments/drug_arbitrary/submit.sh main 2
bash experiments/drug_arbitrary/submit.sh heldout 2    # staged; see §3
python experiments/drug_arbitrary/readout.py           # completion + the gate
```

Results land in `results/<run>/MULTIDRUG.json` plus test predictions; weights go
to `outputs/model_weights_df/<run>/`, untracked.

---

## 7. Caveats

- The whole experiment is scoped to 19 loci. The genome combination is blocked
  on structures (§1a), not measured.
- `da_dist_only` has a 51-channel token against the floor's 49. The two
  `site_proximity` channels *are* the intervention, so the widths differ by
  construction; the parameter difference is 2 × `d_model` = 256 in `tok_proj`.
- `--prox-mode single` makes stage 1 per (isolate, drug), so these runs are ~6×
  the wall clock of the canonical model for the same protocol. That is the price
  of a genotype input that does not name the training drug set.
- Only 25 of 209 (drug, locus) pairs have a distance at all, and 10 of the 25
  rows are per-locus rather than per-drug (§1b). "Distance-only" is a thin
  representation even where it exists.
- CV is not bit-reproducible in a process's first fold (AGENTS.md), so expect
  ~0.002 drift between identical runs; that is why the tie threshold is stated
  in §4 rather than chosen afterwards.
