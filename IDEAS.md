# Parked ideas and ablations

Small adjustments we talked about and did **not** move on. One entry each, so
they stop getting lost. This is a list of things not done; results live in the
experiment folders and `models/drugfusion/HANDOFF.md`.

**Adding an entry:** date, the idea in one or two sentences, why it came up,
what it would take to run, and where the discussion or evidence is. Add it the
moment an idea is set aside, even mid-conversation.

**When one is picked up:** move it to "Picked up or closed" with a pointer to
the experiment folder or run. Do not delete it.

Status words: `parked` (not started), `planned` (design agreed, nothing built),
`built, not run`, `half-done` (something exists, the clean test does not).

Entries dated before 2026-11-19 were collected from older notes on that day and
have not been re-checked against the current code.

---

## DrugFusion: architecture

### Genome position for the across-locus stage — PICKED UP 2026-11-20
Built as `--genome-pos post_film` and running as `la_genomepos_L2` in
`experiments/lean_ablations/`. See "Picked up or closed". Still parked: the same
flag on the whole-genome tower, which is the test that can actually show
position matters (see "Genome position on the GenomeFusion tower").

### Remove `locus_emb` (fourth rung of the codebook idea) — PICKED UP 2026-11-20
Now `--locus-emb none`; running as `la_nolocemb_L2` and
`la_codebook_nolocemb_L2` in `experiments/lean_ablations/`.

### Codebook on top of the lean model — PICKED UP 2026-11-20
Running as `la_codebook_L2` (and with `locus_emb` removed) in
`experiments/lean_ablations/`.

### Drug tower without its transformer, on the lean model — PICKED UP 2026-11-20
Running as `la_noenc_L2` in `experiments/lean_ablations/` (lean-stack family).

### Deeper or wider-FF drug tower — flag built, no arm, 2026-11-20
`--drug-layers` (default 1) and `--drug-ff-mult` (default 2) now exist
(`DF_DEFAULTS`, `genes_dense` tower only; test
`models/drugfusion/tests/test_drug_tower_depth.py`). No run.
- **Why:** the drug tower is the only module whose shrinking ever cost AUC
  (`df_X_NOENC_A3_L2` −0.0018, p = 0.035; MIN32 −0.0067).
- **Wait for:** `cap_drug256_L2`. If width ties, depth is unlikely to matter.
- **To run:** one arm in `experiments/capacity/`.

### Deeper head / hidden layer in the FiLM generator — parked, 2026-11-20
The head is `fc1` + `fc_out` (33k parameters) and `film` is a single
`Linear(128, 256)`; neither has a depth flag. Listed by the capacity survey as
needing a one-line change each. Low prior: `--hidden 512` (`cap_head512_L2`) is
the cheap version already running.

### Regularisation instead of capacity — PICKED UP 2026-11-20
Running as seven `reg_*_L2` arms in `experiments/regularisation/`. See "Picked
up or closed". No flag exists for head dropout, token dropout or label
smoothing; those stay parked here.

### Genome position on the GenomeFusion tower — parked, 2026-11-20
At 19 loci the 19x33 position features have rank 19, so `--genome-pos post_film`
has exactly the capacity of a free post-FiLM locus embedding and cannot show
that position itself matters. The whole-genome tower (6,776 loci, operons and
neighbours) is where it can. GenomeFusion has no locus-level position today (its
sinusoid is within-locus). Also parked: the before-FiLM placement, and
`la_genomepos_shuf_L2` (stage `control`, same capacity with positions permuted),
which is only worth running if `la_genomepos_L2` beats lean.

### Dead `drug_queries` parameters in DrugFusion — verified, parked, 2026-11-20
Verified for every arm A0-A6 on both towers: DrugFusion never calls the tower's
`forward`, so the tower's `drug_queries` (11 x 128 = 1,408 on LocusFusion; the
GenomeFusion tower has its own) are never read and every `n_params` is that
much too high. Removing them changes the state-dict.

### One-field test of `frac_within_8A` — half-done
`df_X_MINF_A3_L2` is not the single change its name implies (it is width 32, no
encoder, plus the field). The clean test, `genes_min_frac` against A3 at full
width, was never run. Source: `HANDOFF.md` §8.

### Drop `is_target` and `is_activator` from the gene token — built, not run, 2026-11-20
Remove the two role flags from `genes_dense`. `is_target` is constant 1 on every
real token (the token set IS the BIG-TB target list), so it is a second bias;
`is_activator` is non-zero on three tokens only (INH/katG, ETO/ethA, PZA/pncA).
Came up because `is_target` carries nothing as it stands. Built as
`--drug-repr genes_dense_norole` (`ROLE_DROP` in
`models/drugfusion/representations.py`); build check only: the 24 gene tokens
stay at 20 distinct, the other fields are identical to `genes_dense`. To run:
one arm on the canonical config against `genes_dense`, paired Wilcoxon over
folds; if it ties, make it the default (old checkpoints then need the old name
to load). Not done: `genes_min` still carries `is_target` as its only
continuous field, and the builder refuses a token with none, so removing it
there needs a small drug-tower change.

Set aside in favour of removal: making the two flags complementary roles
(`is_target` only for the gene product the drug binds, `is_activator` for the
activating enzyme, both 0 for e.g. ethR). That version carries information but
needs a hand-curated, cited direct-target table per drug.

### Does the class embedding earn its place? — PICKED UP 2026-11-19
Now `--drug-block-ablate class` and run as `dg_abl_class_L2` in
`experiments/drug_generalisation/`, together with the other two blocks and all
three at once. See "Picked up or closed".

### A6 extras on the GenomeFusion tower — parked, 2026-11-19
Not built in `experiments/drug_latent_read/`: arms A4/A5 on the GF tower,
held-out drugs and the shuffle control in the genome runner, hard top-k locus
selection, a GenomeFusion 11-output baseline.

## DrugFusion: evaluation and bookkeeping

### `--no-distance` runs misreport their input in the JSON — FIXED 2026-11-20
See "Picked up or closed". The LocusFusion trainer and the stale docstrings were
fixed the same day (LF trainer change is import-checked only, not yet run).

### A multiple-comparison adjustment other than Holm — parked, 2026-11-20
`common/multiplicity.py` now holds Holm, Hochberg, Benjamini-Hochberg,
Benjamini-Yekutieli, Bonferroni and unadjusted; every read-out still reports
`p_holm` and takes `methods=` to show the others. Whether any of them should
become the reported default is the advisor's call and is **not** taken.
- **Why it came up:** Holm is the most conservative FWER method the repo could
  be using and the WHO catalogue adjusts its own odds-ratio statistics with BH
  FDR, so BH has a precedent in this field.
- **What the alternatives actually change** (every family in the repo,
  re-run 2026-11-20, alpha = 0.05): nothing in the small families. Holm,
  Hochberg and BH agree row for row in `confound_mask` (m = 6 and 7),
  `drug_latent_read` (m = 7), `abstract_models` (m = 2), the DrugFusion
  baselines (m = 5), `SHUFFLE_GATE` (m = 3) and `SIMPLIFY_SIG` (m = 6). The one
  place the choice bites is the all-pairs arm table `SIG` (m = 78): 28 rows
  significant under Holm and Hochberg, 38 under BH, 31 under BY, 27 under
  Bonferroni. Two single-row flips elsewhere, both under the methods nobody is
  proposing (BY loses the whole-genome mask cost, p = 0.048, and the
  genome-vs-44-loci row of the meeting notebook, p = 0.0059).
- **The honest read:** no claim in the paper or in a meeting read-out turns on
  the adjustment. An all-pairs table of 78 comparisons is the wrong family
  shape, not an argument for a weaker adjustment.
- **To pick up:** one conversation with the advisor, then a one-line default
  change in `common/multiplicity.py` (`DEFAULT`) and a column rename in six
  read-outs. `docs/SIGNIFICANCE_TESTS.md` does not exist yet and would be the
  place to record it.

### `models/abstract` metric model — built, not run
The 145-parameter weighted-vote model needs a GPU and was never trained.
effectfield and graph both tie their own shuffled drug fields.

### Rotating held-out drug during training — PICKED UP 2026-11-20
Built as `--rotate-holdout K`; running as `dg_rotate_L2` (K=1) and
`dg_rotate3_L2` (K=3) in `experiments/drug_generalisation/`. See "Picked up or
closed" and the stronger form parked below.

### Rotation in blocks, or with a consistency loss — parked, 2026-11-20
`--rotate-holdout K` removes K trained drugs' label gradient for one epoch at a
time; at K=1 each drug still trains 10 epochs in 11 and can be re-memorised, so
a null is expected. Stronger forms, not built: hold a drug out for a block of
many epochs, or pair rotation with a loss tying the rotated-out drug's
prediction to its features. Wait for `dg_rotate_L2` / `dg_rotate3_L2`.

### Read-out for `experiments/drug_generalisation/` — BUILT 2026-11-20
`readout.py` / `make_notebook.py` / `results.ipynb` now exist; see the folder.

### Re-quote TEST macros on ten drugs — parked, 2026-11-20
Traced 2026-11-20: LEVOFLOXACIN IS scored on lineage-2 TEST (129 isolates, 24 R /
105 S). "No feasible cell" only means it fails the split builder's 50-per-class
rule, so no per-drug split exists, but the multi-drug trainer scores it and
every JSON `test_macro_auc` is an ELEVEN-drug macro. LEVO's TEST AUC is
0.937-0.989 across runs and moves the macro by 0.004-0.008, differently per
run (lean 0.9048 -> 0.8985 on ten drugs; codebook vs A3 −0.0098 -> −0.0075).
- **Done:** new result files also record `test_macro_auc_scorable` /
  `test_scorable_drugs`; the lean_ablations, capacity and regularisation
  read-outs compute the ten-drug macro themselves.
- **Not done:** every TEST number in `models/drugfusion/HANDOFF.md` and the
  `make_results.py` tables (lines ~134, 507, 614, 1230) is still the eleven-drug
  one. Orderings survive; gaps shift.

### The confound mask as training augmentation — PICKED UP 2026-11-20
Built and staged as `experiments/confound_augment/` (nothing submitted). The
mechanism is `modalities.confound.MaskPolicy`: `--mask-p P` on
`models.drugfusion.train` and `models.locusfusion.train --mask-mode forward`,
plus `--mask-eval both`, which records the masked and unmasked score of ONE
checkpoint in one JSON. See "Picked up or closed" for what was decided and the
three things it left parked.

### A random-locus control for the augmentation — parked, 2026-11-20
Hide a random subset of the SAME SIZE drawn from all 19 loci, ignoring the
catalogue. Without it, a gain from `--mask-p 0.5` cannot be told apart from
plain input dropout over loci, which is a real possibility at 19 loci where a
drug keeps 1-4 of them.
- **To run:** a mask matrix that is not `confound.hidden_matrix` (the net takes
  any bool array), one arm against `lf_aug50_L2`. No new model code.

### Annealing the mask probability — parked, 2026-11-20
Ramp p from 0 to its target over training, or the reverse. Set aside when the
mechanism was built: a schedule moves the early-stopping monitor (val AUC,
patience 30) for schedule reasons as well as fit reasons, so the monitored
quantity stops being stationary, and p is a knob worth measuring at two fixed
values before it becomes a curve. `MaskPolicy.p` is a plain attribute, so a
schedule is a few lines in `train_fold` plus a flag.

### Stochastic masking on GenomeFusion — parked, 2026-11-20
Not implemented. GenomeFusion hides loci by removing them from the locus set
before `BatchBuilder`, so a per-step mask would have to go into the batching
path (or into `GenomeFusionNet.encode_loci`'s pad), which is where the
whole-genome cost lives. The grid would be ~200 GPU-h to ask what LocusFusion
answers for ~14, and the whole-genome mask-cost row of
`experiments/confound_mask/` was still partial on 2026-11-20. Revisit only if
the 19-locus augmentation works.

### Save every fold's weights, not only the best fold's — parked, 2026-11-20
Every runner writes `<weights>/<run>/<TAG>/best.pt` for the best fold alone, so
any scoring-time probe of an existing run (the exchange matrix, the block
knockout, now the mask-regime re-score) is limited to that one fold: ~10 paired
cells instead of 50. Five checkpoints per run is five times the disk for an
untracked directory.
- **To run:** a flag on the three trainers; nothing else changes.

### The lean stack, below 615k parameters — PICKED UP 2026-11-20
Running as `la_nofuse_L2`, `la_noenc_L2`, `la_nofuse_noenc_L2` in
`experiments/lean_ablations/`. The sizes in the old entry were for the NODIST
model: on lean, no-fuse is 605,441 parameters and no-fuse + no-encoder 472,961.

### Single-distance as the canonical arm — a decision, not an experiment
`df_A3_1dist_L2` is the only simplification comparison that came out nominally
significant (+0.0040, HL +0.0023, p = 0.047, CV 0.9239 / TEST 0.9139), but a
drug-indexed genotype channel makes stage 1 run per (isolate, drug) — 114.7
s/epoch against LEAN's 16.3 — and an unseen drug needs a new channel, which
breaks the held-out-drug setting that is the point of the model. Recommendation
on the record: keep `df_Z_LEAN_L2` canonical and keep single-distance as the
third measured point of the distance ablation. The user's labmate conversation
is what the decision was waiting on (`HANDOFF.md` §4).

## Evaluation setting

### Lineage-4 holdout as a replication of the lineage-2 base setting — parked, 2026-11-20
The user asked whether to reconsider the fixed lineage-2 test set, for two
reasons: a lineage confound in the planned in-silico mutation test (a catalogue
variant can be absent from training *because* lineage 2 is held out, which is a
weaker "never seen" claim than it looks), and a worry about too few isolates.
The proposal is **not** to replace the setting but to add a lineage-4 holdout as
a second, targeted evaluation.
- **Why L4 is the only alternative worth considering.** From
  `outputs/results/splits/summary.csv`: lineages 1 and 3 are feasible for only
  5 of 11 drugs (the resistant test class collapses — CAP 2, ETO 6-11, MOXI 0-7,
  LEVO 0-4). Only 2 and 4 are feasible for 10 of 11.
- **The tradeoff, measured.** Lineage 4 is the dominant lineage (9,655 of
  ~17,900 isolates), so holding it out gives the biggest test sets and the
  smallest training sets: MULTIDRUG train rows 8,356 vs L2's 14,321; ETO
  `train_R` 234 vs 476; LEVO `train_R` 28 vs 52. Test gains where it matters:
  ETO 456 R vs 214, LEVO 48 vs 24, INH 2865 vs 1958, RIF 2373 vs 1829.
  So L2 is the largest holdout that does not starve training — it is a
  defensible primary, not an arbitrary one.
- **What L4 genuinely buys:** it *flips which variants count as novel*. The 18
  in-silico arm-A cells whose catalogue carriers are >80% lineage 2 would move
  into training under L4. If the in-silico effect survives on the cells that
  change status, the confound is not driving it. That crossover count is the
  number that decides whether this is worth the GPU hours.
- **Not on the table:** a random split. Clonal structure is exactly what the
  lineage holdout exists to defeat, the lineage split has been the paper's base
  setting since 2026-10-26, and the choice is advisor-endorsed.
- **To run:** `outputs/results/splits/heldout_4/` already exists (all 11 per-drug
  CSVs + MULTIDRUG.csv), so no split work is needed — 11 LocusFusion specialists
  on `heldout_4` matching `v5_fixed_match_L2`'s configuration. Note a second
  split is **not** extra rows in an existing Wilcoxon family; conflating the two
  would change every published adjusted p.
- **MEASURED AND DECLINED, later the same day**, and the experiment folder was
  removed to keep `experiments/` to things that ran — this entry is the whole
  record. Both motivations fail. The decisive numbers: 1,660 lineage-2-private
  token keys against **4,684 lineage-4-private**,
  and 131 of 1,905 novel-under-L2 group-1/2 variants (6.9%) lineage-2-private
  against a projected ~17% under L4 — **L4 multiplies the confound by ~3**,
  because lineage 4 is the dominant lineage. Worse, the crossover design is
  structurally empty: `test(L2) ∩ test(L4) = ∅`, so any variant we observe is in
  one split's training set and "novel under both" is impossible — running both
  and intersecting gives exactly the 1,774 cohort-absent variants already free
  from the L2 run. Bootstrap TEST CI widths barely move (AMK and MOXI get
  *wider*); the only real narrowing is ETHIONAMIDE 0.089 -> 0.059, bought by
  losing 51% of its resistant training isolates. L4 also adds **zero** cells to
  the Wilcoxon while shrinking every fold, so it *reduces* the power of the
  paper's significance tests. Cost if revived: 3.8 GPU-h for the LF specialists
  (split files exist) but ~18-30 GPU-h for a grid with a baseline, since 108 of
  109 run directories are `_L2`.
- **Do instead, free:** flag the 131 lineage-2-private variants from the carrier
  bookkeeping in `variant_cells.csv` and report the 1,774 cohort-absent ones as
  the clean generalisation set (93% of the novel set).
- **If revived:** L4 is a separate Wilcoxon and a separate Holm family. Appending
  it to the published 14 doubles m to 28 and exactly doubles every adjusted p in
  the step-down region — p_holm 0.026 would become 0.052 purely because a second
  split was reported.
- Other measured facts, so they are not lost with the folder: `feasible` in
  `common/splits/build_holdout_splits.py` is
  `min(train_R, train_S, test_R, test_S) >= 50`, giving L1 5 / L2 10 / L3 5 /
  L4 10 feasible drugs. Lineage 4 is 9,584 of the 17,941 token-bearing isolates
  (53.4%). `heldout_4/` has 10 per-drug CSVs (no LEVOFLOXACIN) plus a
  `MULTIDRUG.csv` carrying all 11 drug columns, so no split work would be
  needed. L4 train/test is 8,356 / 9,584 — testing on more isolates than you
  train on. Bootstrap TEST CI widths on `v5_fixed_match_L2` (4,000 resamples):
  INH 0.013, RIF 0.013, STR 0.023, EMB 0.024, KAN 0.025, PZA 0.027, AMK 0.047,
  CAP 0.047, MOXI 0.061, ETO 0.089, LEVO 0.123. Measured LF cost 6.57 GPU-h on
  L2, projected 3.83 on L4; s/epoch = 0.085 + 0.867 ms per training row
  (R^2 0.9999), and 10 of 11 drugs ran exactly 79 epochs every fold
  (min_epochs 50 + patience 30 - 1).
- Jobs 2035780 + 2035785-2035795 were submitted, held before any started, then
  cancelled; no GPU was consumed. See [[lineage-split-experiment]] for the base
  setting.

## In-silico WHO mutation test

### Arm E — the group-3 "uncertain significance" variants — parked, 2026-11-20
The 3rd-edition catalogue gives **9,437** editable, non-synonymous, novel
group-3 cells (EMB 2,143, CAP 1,487, RIF 1,135, LFX 864, KAN 778, AMK 756,
MFX 745, STM 663, INH 530, ETO 320, PZA 16) — roughly nine times every other arm
combined, and nearly free given the cost profile (~2 min of GPU for the whole
experiment).
- **Why it is interesting:** it is the only arm that can say something the
  catalogue cannot — the model proposing a grading for variants WHO left
  uncertain.
- **Why it was parked** (user's call, 2026-11-20): it would become the headline
  by accident. Its read-out is a different argument — catalogue triage — from
  the stated question, which is whether LocusFusion generalises to catalogued
  mutations it has never seen. Keep the first run to arms A/B/C/D/D2/N/F.
- **To run:** a pre-registered sample (500 cells was the proposed size) in the
  same job as the main arms, via the existing `--arms` CLI; no new mechanism.
- **Related dead end, for the record:** the prospective cross-edition arm is not
  viable. `Changes vs 2nd Edition == "Up from 3) ..."` is 140 rows
  catalogue-wide, only 12 survive editability and 3 of those are novel — report
  them by name as an anecdote, not an arm.

## Figures

### Matrix map of a held-out-drug run — parked, 2026-11-19
The poster draws `df_Z_LEAN_L2`, which held nothing out. A second map of a
held-out run (e.g. `df_H_AMIKACIN_A3_L2`, full A3, not lean) would show the
held-out drug's row entering the same path. Pipeline: `common/matrix_map/`.

### Matrix-map leftovers — parked, 2026-11-19
Very small cell text in the gene-token table's functional-category column and
the drug-class column; the rifampicin difference panel has no incoming arrow;
how `rrs` / `rrl` (no start codon) set their coordinate origin was not traced.
The flow layout (`common/matrix_map/flow.py`) has only been used on the toy
demo, never on a real model.

## GenomeFusion and LocusFusion

### GI values as a sign-free attention bias — planned, 2026-11-05
Kresse genetic-interaction scores as a non-negative bias at the across-locus
stage, WHO tier 1+2 genes first. Both signs mean "these genes interact", so a
negative score must never lower attention. The strength function was left
undecided. Nothing built.

### Six alternative GenomeFusion designs — parked, 2026-11-05
Effect Field, Clade Delta, Retriever-Reader, Genome Pyramid, Resistome
Factorisation, Pattern Forest: proposed with closed-form probe numbers, none
built. (Effect Field was later built in a different form under
`models/abstract/`.) Trap noted then: per-drug folds disagree, so a multi-task
version must mask the target's validation and test rows.

### Switch the default regulatory windows to the start-codon build — half-done, 2026-10-28
`regulatory_msa/aligned_atg` (61 regions) is validated and wired in as an arm,
but the default regulatory directory still points at the old TSS-anchored
windows, and the regulatory / all-modalities reruns were left pending a list.
The new windows are also a smaller footprint (about 35% fewer promoter tokens
on rrs and rpsL), so it is not only a relocation.

### Binding-site distance from drug-bound structures — parked, 2026-10-22
Per-token distance to the queried drug's site. The exploration found a signal
on rare variants for ethambutol only among the protein targets, and a strong
drug-specific signal on the ribosome (STR / KAN / AMK / CAP), which made the
multi-drug model the main case for it. Note the later result that DrugFusion's
eleven distance channels were free to remove (`df_Z_NODIST_L2`).

## Pre-training tasks

Both came off the user's synthesis todo list. On 2026-11-20 the user said
**"no GI-tasks yet"**, which parks the first and leaves the second unordered.

### Predict the GI matrix as a pre-training task — parked, 2026-11-20
Pre-train a genotype tower by predicting Kresse genetic-interaction values
between gene pairs, then fine-tune on resistance.
- **Why:** the GI matrix is label-free with respect to phenotype, so it is a way
  to teach the across-locus stage that genes relate to each other without
  spending resistance labels on it.
- **Status:** explicitly deferred by the user on 2026-11-20 ("no GI-tasks yet").
  Not designed. Distinct from the sign-free GI attention bias below, which
  injects GI as an input rather than as a target.
- **Inputs exist:** `modalities/gene_interaction/` loads the Kresse data
  (use the `gene_interaction` xlsx, Supp Table 3, unclipped; join RVBD -> Rv tag).
- **Open question before anything is built:** what the target even is. GI values
  are dense and mostly near zero, 7,112 no-interaction pairs have
  |GI exp2| >= 3, and only 15 of our 19 loci appear at all.

### RNA sequence perturbation as a pre-training task — parked, 2026-11-20
A self-supervised perturbation objective on RNA sequence. Came up alongside the
GI pre-training idea as "another task".
- **Status:** nothing built, and the task itself is not specified — whether it
  means masked-base prediction, a structure-aware perturbation, or predicting
  the effect of an edit was never settled.
- **Why it is interesting here:** `rrs` and `rrl` are two of the 19 loci, carry
  real resistance signal (`rrs` 1401 is a WHO expert-rule position conferring
  AMK/KAN/CAP cross-resistance), and are the loci where codon-based tokenisation
  fits worst — they have no start codon, and how they set their coordinate
  origin was never traced (see the matrix-map leftovers).
- **First step:** decide the objective, then check it against the essentiality
  asymmetry: DeJesus has a call for `rrs` (ES) and **none at all** for `rrl`.

---

## Picked up or closed

### Does the class embedding earn its place? — 2026-11-19
Built as one mechanism with two more uses:
`DenseDrugTokenTower.BLOCKS = (genes, class, chem)` with
`--drug-block-ablate` (permanent), `--drug-block-dropout` (training only) and
the same gate applied at scoring time by `models/drugfusion/vector_probe.py`.
Runs: `dg_abl_class_L2`, `dg_abl_chem_L2`, `dg_abl_genes_L2`, `dg_blind_L2`,
`dg_drop_L2` in `experiments/drug_generalisation/` (jobs 2009806-2009813).

### Lean ablations: codebook, `locus_emb`, lean stack, genome position — 2026-11-20
`experiments/lean_ablations/`, seven arms, each lean plus one change, paired
with `df_Z_LEAN_L2` over the 50 (fold, drug) cells; Holm within family.
New flags (old behaviour default, old checkpoints load): `--locus-emb none`,
`--genome-pos post_film`. Tests: `models/drugfusion/tests/test_lean_flags.py`.
- codebook family: `la_codebook_L2` (870,401), `la_nolocemb_L2` (867,969),
  `la_codebook_nolocemb_L2` (867,969) — jobs 2033941-2033943
- lean-stack family: `la_nofuse_L2` (605,441), `la_noenc_L2` (737,921),
  `la_nofuse_noenc_L2` (472,961) — jobs 2033944-2033946
- `la_genomepos_L2` (874,753) — job 2033947
- canaries 2033936, 2033937; mains chained `afterok`.
Adoption rule for a removal (README): no significant loss after Holm AND the
paired TEST bootstrap difference includes 0. **Status: submitted, no results.**

### Capacity: where more parameters could help — 2026-11-20
`experiments/capacity/`, six single widenings of lean using existing flags:
`cap_drug256_L2`, `cap_enc4_L2`, `cap_ff512_L2`, `cap_fuse4_L2`,
`cap_head512_L2`, `cap_wide256_L2` (jobs 2033948, 2033949, 2033953-2033956;
canary 2033938). Parameter table: `python -m experiments.capacity.param_table`.
Prior from finished runs is that capacity is not the bottleneck; a tie closes
the question (rule fixed in the README). **Status: submitted, no results.**

### Rotating held-out drug — 2026-11-20
`--rotate-holdout K` in `models/drugfusion/train.py` (alpha of K trained drugs
zeroed per epoch, rotating; validation unchanged; recorded as
`protocol.rotate_holdout`). Stage `rotate` of
`experiments/drug_generalisation/submit.sh`: `dg_rotate_L2` (2033957),
`dg_rotate3_L2` (2033958), canary 2033940. Judged on the six never-trained
drugs. **Status: submitted, no results; read-out not built.**

### `--no-distance` JSON misreport — fixed 2026-11-20
`describe_input(net)` in `models/locusfusion/layout.py` reads `token_width`,
`channels` and `distance` off the trained model; `distance` gains a `prox_mode`
key. Also fixes single-distance runs (51, not 60). Result JSONs written before
2026-11-20 are unchanged and still wrong — audit those from `n_params` or the
checkpoint. Test: `models/drugfusion/tests/test_rotate_holdout.py`.

### The confound mask as training augmentation — 2026-11-20
Built and staged as `experiments/confound_augment/`; **nothing submitted**.

The 2026-11-19 entry's correction stands and is the reason this was worth
building: `--mask-confounders` masks at data/model construction, *before*
training, so every `*_mask_*` arm of `experiments/confound_mask/` is a model
**retrained** without the hidden loci and scored without them. That measures
what the confounds were worth (LocusFusion −0.0279, DrugFusion −0.0255 over 50
cells). The augmentation is a different question with a different pass
condition: hide a *random subset* per training step, score with every locus
present, and **the unmasked score must not fall**.

What was built, old behaviour the default everywhere:
- `modalities.confound.MaskPolicy` — one train regime (`p`: fixed at 1, a
  per-step random subset below 1, nothing at 0) and one eval regime. Stochastic
  masking is OFF in `eval()`, like dropout; `p = 1` keeps the mask in eval, as
  before. Independent Bernoulli per (drug, locus) cell, per step, shared across
  the batch — the shape `--drug-block-dropout` has. Its own `torch.Generator`,
  reseeded per fold, so the dropout stream does not move. `p = 1` draws no
  random numbers at all.
- `locus_mask_mode("fixed" | "off")` on `DrugFusionNet` and `LocusFusionNet`:
  one checkpoint scored either way. `--mask-eval both` writes both into one
  JSON (`secondary_eval`), the primary being the as-trained regime; the best
  fold is not re-chosen on the secondary.
- `models.locusfusion.train --mask-mode forward` — the confound mask in the
  forward pass with the full locus axis kept, so a LocusFusion specialist has
  an unmasked score. The default `drop` is unchanged.
- `vector_probe.rebuild(..., locus_mask=)` and
  `experiments/confound_augment/score_checkpoints.py` — score EXISTING
  checkpoints with the mask on and off, forward passes only.
- Tests: `models/drugfusion/tests/test_confound_augment.py` (35, CPU).

The asymmetry to remember: a fixed-mask LocusFusion or GenomeFusion run has NO
unmasked score, because the loci are not in the model
(`outputs/model_weights_lf/lf_mask_L2/PYRAZINAMIDE/best.pt` is a 1-locus
model). Only DrugFusion and a `--mask-mode forward` run can be read both ways.

Recommended first pass, ~17 GPU-h: `rescore` (free, 3 jobs), `canary`,
`lf_aug50` + `lf_fwdmask` (22 jobs), `df_aug50_A3` (1). GenomeFusion arms, the
whole-genome DrugFusion arms and a third p are **not** recommended. Parked
alongside: a random-locus control, annealing p, GenomeFusion, and saving every
fold's weights.

### Regularisation on lean — 2026-11-20
`experiments/regularisation/`, seven arms paired with `df_Z_LEAN_L2`, Holm over
the seven: `reg_drop0_L2`, `reg_drop20_L2`, `reg_drop30_L2` (`--dropout`),
`reg_ddrop30_L2` (`--drug-dropout 0.3`), `reg_wd01_L2`, `reg_wd1_L2`
(`--weight-decay`; 0.01 is ~inert at lr exp(-9)), `reg_drop20_wd1_L2`. Jobs
2034677-2034683, canary 2034676. Motivation: lean's val AUC ends 0.0132 below
its peak while train loss falls 22% further. Early stopping already reports the
peak, so only a HIGHER peak counts; a flatter curve is a tie.
**Status: submitted, no results.**

### Test-suite note — 2026-11-20
On a compute node `test_drugfusion.py` fails
`test_drug_token_tower_survives_a_drug_with_no_genes` at its bit-for-bit
`torch.equal` between a batch of 3 and a batch of 2 (it passes on the login
node). The tower it tests (`DrugTokenTower`, the non-default `genes` repr) was
not edited that day; probably batch-size-dependent floating point. Not chased.


### Drug-generalisation read-out, first reading — 2026-11-20
`experiments/drug_generalisation/results.ipynb` (executed, job 2035051). **No arm
passes the gate on any unit** (33 run x never-trained-drug rows; only PAS under
block dropout clears all three references, and it shares its score column with
CYS and AMX, which fail). RFB beats shuffled and blind by 0.13-0.23 in every
run but never beats RIF's vector. Open ends found while building it:
- `probe-new` (the probe over this folder's own 17-drug runs) was never run; it
  is one GPU job (`submit.sh probe-new`).
- OFX and LFX are NOT identical vectors (cosine 0.899) except in
  `dg_abl_genes_L2`; the README and older notes say they are. Not traced.
- `dg_blind_L2` has three score groups, so `u_d` is not constant under the
  triple ablation. Not traced.
- The "nearest classmate" for PAS / CYS / AMX is PZA at cosine 0.45-0.62, which
  is nearest but not a classmate.
- The notebook's prose lives in `readout_text.json` and needs a hand edit when
  `dg_rotate_L2` / `dg_rotate3_L2` land (tables and figures update themselves).

### EMB's missing embB promoter window — found 2026-11-30, parked

`data/regulatory_msa/aligned_atg/` has embA, embC, embR, fabG1 and **no embB**,
while EMB's promoter list names an embB window. The tokenizer skips it with no
warning, so every EMB run (LF, stacked CNN) reads only the embC and embA
windows. A `fabG1` window exists that no drug reads. Not fixed: building embB
would invalidate the token cache and every EMB checkpoint, and the paper's
frozen L2 scores already use the current geometry. Decide before any rebuild
whether EMB's regulatory input is meant to include its own promoter.

### A strictly protein-free DNA-only ablation arm — parked 2026-11-30

`--drop-modality protein,biophysical,distance,regulatory` leaves base + is_null,
but synonymous variants are dropped by the tokenizer using translation, so the
arm is not strictly DNA-only. A strict version needs a tokenizer option to keep
synonymous tokens and its own cache. Parked unless a reviewer asks.
