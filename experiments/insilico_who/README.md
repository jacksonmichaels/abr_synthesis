# experiments/insilico_who

**Does LocusFusion generalise to catalogued resistance mutations it has never
seen?** We write one WHO-graded variant into the aligned sequence of TEST
isolates the model calls susceptible, re-tokenise, score the same weights again,
and read the change.

Nothing here trains. The model is `v5_fixed_match_L2` — the canonical 19-locus
LocusFusion specialist per drug, lineage 2 held out — and this experiment only
scores its saved checkpoints, so it cannot move any existing number.

```
submit.sh            tests | cells | canary | score   (DRY=1 by default)
results/variant_cells.csv   the cell table (modalities/who_cells.py), 2,368 x 30
results/<run>/<DRUG>.json   per-arm and per-effect summaries, refusals, exclusions
results/<run>/<DRUG>_edits.csv.gz  one row per (variant, isolate)
```

Code: `modalities/who_variants.py` (the catalogue), `modalities/who_cells.py`
(which variant can be written where, and whether training saw it),
`models/locusfusion/edit.py` (the write and the splice),
`models/locusfusion/insilico.py` (the harness).

## What was decided before running

**Edition: the 3rd for the schema, the 2nd for the content.** The 3rd edition
spells out no allele on a protein row, so a third of its arm A has two
single-base routes to the same residue; the 2nd names the allele. Where both
grade a variant we take the 2nd edition's row, which by then already carries the
3rd's `effect`, `tier`, `count` and `lineage_2_share`.

**Join by genome position, never by gene name.** The 3rd edition files fabG1's
variants under inhA, furA's under katG and aftA's under embC. 984 of the 41,854
kept positions belong to two loci at once (fabG1 + inhA 825), and an edit written
to one block makes a half-carrier no real isolate resembles, so every hit is
written.

**One canonical model, all modalities.** No channel-knockout panel (the modality
axis was dropped), and the main figure is organised by variant with the drug as
the facet.

**The arms.** Sizes as measured on the table of 2026-11-20: arm A 239 cells
(243 with the pooled cells), arm B 354, arm C ~690 candidate rows before the
novelty filter, D and D2 one per arm-A cell, N ~50 per drug, F the other drugs'
arm A (~200 per checkpoint). A = group 1/2 novel (**239 cells**, 243 with the four pooled
`<gene>_p.Met1?` cells, which are graded on "the start codon was hit" and not on
the base and are excluded by default); B = group 1/2 already in training; C =
group 4/5, novel, non-synonymous; D = a novel non-catalogue missense elsewhere in
the same locus; D2 = the same codon, a different non-synonymous alt; N =
synthetic premature stops as the control for arm A's stop stratum; F = arm-A
edits scored by an off-drug checkpoint. **Arm E (group 3) is parked** — see
`IDEAS.md`; `--arms` accepts the letter and refuses it with that pointer.

## How a number here must be read

- **Arm A is never pooled.** 32 of the 86 third-edition arm-A cells are
  `stop_gained` in loss-of-function genes, and the token has a dedicated
  `consequence:nonsense` channel, so the model can score those from "there is a
  stop codon here" with no catalogue-specific knowledge. Every summary is
  stratified by `effect`, and arm N is that stratum's control.
- **Δlogit is primary.** INH and RIF put susceptible isolates at P(S) ≈ 0.98,
  where ΔP(R) saturates at a different rate per drug. Both are reported;
  `d_logit < 0` and `d_p_r > 0` both mean "more resistant".
- **EMB and AMK are control-only.** They have 22 and 8 editable group-1/2
  candidates and every one is arm B — already in training under both editions.
  Nine drugs are testable, not eleven.
- **54 of the 243 arm-A cells have >80% of their catalogue carriers in lineage
  2**, which this split holds out. `lineage_2_share` is on every row; "a variant
  training never saw" needs that qualifier for those.
- **The validity check is the real carriers.** 50 of the 243 have at least one
  genuine TEST carrier (PZA 26, RIF 9, ETO 6, INH 3, MFX 3, KAN 1, LFX 1, STM 1,
  CAP 0). `carrier_check` in each JSON compares our edited isolates' scores
  against those carriers'. If they do not land in the same region, the splice is
  not faithful and nothing downstream is readable. A real carrier is a whole
  isolate, usually with other resistance variants and often labelled R, so the
  expected relation is "edited score moves toward the carriers", not "equals":
  the carriers' labels and token counts are reported so the gap can be read.
- **A coding synonymous edit is an exact no-op**, so the 24,859 synonymous
  group-4/5 cells cannot serve as a negative control — they would pass by
  construction. They are dropped, and the no-op is used as the harness's wiring
  test instead (`wiring_synonymous_noop` must be exactly 0.0 in every JSON).
- **The token layer cannot represent a start-codon loss at a non-ATG start
  codon.** `katG_p.Met1?` is the one arm-A cell whose write produces no token at
  all: katG's start codon is **GTG**, the codon table reads that as Val, and the
  2nd edition's G>C there gives GTC — Val to Val. Any cell like it is reported in
  the JSON as `arms.<arm>.noop_variants` and kept out of the arm rather than
  scored as a zero. (It is also one of the four pooled cells, so it is dropped by
  default anyway.)
- **The threshold is the Youden point of the checkpoint's own best-fold
  validation rows.** The `threshold` field in the training result JSONs is fitted
  on the rows it is scoring and is not usable here.
- **Promoter windows are 2nd-edition geometry while the gradings are
  3rd-edition.** Rebuilding the windows would invalidate the token cache and the
  checkpoints this experiment exists to score, so the inconsistency is recorded
  rather than fixed.

## Running it

```bash
bash experiments/insilico_who/submit.sh tests     # CPU, the standalone suites
bash experiments/insilico_who/submit.sh canary    # GPU, PZA, arms A and N
bash experiments/insilico_who/submit.sh score     # GPU, 11 checkpoints, 7 arms
```

**Status (2026-11-30).** Everything is built and tested; **no GPU run has been
made**, so there are no numbers here yet and `results/` holds only the cell
table. `submit.sh tests` passed as a CPU job (2455683): the synthetic half of
`test_insilico_edit.py` (18 checks, including the two gates the whole
experiment leans on — a write of H37Rv's own base back is byte-identical, and a
coding synonymous write is an exact no-op), its real-data half against the
`v5_fixed_match_L2` cache, `test_insilico.py`, and both `modalities` suites.
`test_s` inside that job is an end-to-end CPU score of PYRAZINAMIDE on all
seven arms off the real checkpoint, so CPU inference works and the harness is
device-agnostic; it is a wiring check and not a result (`--smoke-pool` is
recorded in the JSON). `canary` then `score` are the two jobs left.

`DRY=1` is the default and submits nothing. The `score` stage is one GPU job:
the eleven checkpoints share one token cache, so the 1.1 GB load and the
alignment read happen once and the drugs loop inside it.
