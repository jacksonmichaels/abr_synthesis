# HANDOFF — 2026-11-20

One session owns everything. Records: `IDEAS.md` (parked), `AGENTS.md`
(conventions + gotchas), `experiments/<n>/README.md` (decisions),
`models/drugfusion/HANDOFF.md` (DrugFusion detail). This file = what is in
flight and what to do when it lands.

## Jobs in flight

| folder | jobs | note |
|---|---|---|
| `lean_ablations/` | 2033941-47 | codebook family first — the user wants that result |
| `capacity/` | 2033948-56 | 6 widenings |
| `regularisation/` | 2034677-83 | a regulariser must raise the **peak** val AUC to count |
| `drug_generalisation/` rotate | 2033957-58 | K=1, K=3 |
| `confound_augment/` | canary 2035636-38, lf 2035640-61, df 2035662 | stochastic mask + unmasked scoring |
| `confound_mask/` readout | 2036648 | regenerating `results.ipynb` |

All 22 inherited jobs' logs are clean. Baseline for every ablation arm:
`df_Z_LEAN_L2`, flags `--arm A3 --no-distance --locus-encoder shared
--summary-norm none --drug-repr genes_dense`.

## When they finish

1. `grep -iE "FAILED|Traceback"` the logs — a failed job exits 0.
2. `make_notebook.py` + execute **as a CPU job**; nbconvert also exits 0 on
   failure, so check the notebook, not SLURM.
3. Results into `IDEAS.md`, then decide the conditionals: `la_genomepos_shuf`
   (only if genomepos beats lean), `--drug-layers` (only if `cap_drug256` does
   not tie), `confound_augment` `lf_p` (only if p=0.5 moved something).
4. `drug_generalisation` prose is in `readout_text.json`, needs a hand edit.

## Landed today

**Confound mask complete, 64/64, ~304 GPU-h.** The result is an asymmetry:
at 19/19r all five models lose **0.021-0.025** AUC (p_holm < 5e-10); at whole
genome nothing detectable (+0.009/+0.007, p_holm 0.067 both). Completing the
data grew the family 6→7 and flipped the genome verdict from p_holm 0.0482.
Specialists beat DrugFusion at 19/19r (p_holm 6e-5 to 0.011), tie at genome.

**Whole-genome TEST is unusable for label-scarce drugs.** MOXI TEST 0.7729 →
0.4925 under the mask, ETO 0.6555 → 0.5196, LEVO 0.6452 → 0.5369, while their
CV folds are *healthier* masked than unmasked. Cause is fold selection — TEST
is one fold's model, and for 24-214 resistant isolates that swings TEST by
>0.25. Quote CV for genome runs. (`confound_mask/results.ipynb` §6.)

**Rescore, free, from existing checkpoints.** Mask applied only at scoring time
costs LF 0.0141 / DF 0.0238 TEST macro; retraining masked recovers ~0.013; a
masked-trained DF gets **worse** if the loci are handed back (+0.0635 for
keeping the mask). The mask is not a switch you flip at inference.

**Built + verified:** `common/multiplicity.py` (Holm/Hochberg/BH/BY/Bonferroni;
identical verdicts in 8 of 9 families — keep Holm), `modalities/who_variants.py`
+ `who_cells.py` (WHO 2nd+3rd edition, merged arm A = **243** cells, 50 with a
real test carrier), `tokenize_locus` (bit-identical gate),
`experiments/confound_augment/`. 12 of 13 test suites pass; the one failure is
the pre-existing `test_drug_token_tower_survives_a_drug_with_no_genes`
floating-point case, confirmed on a compute node.

**Declined on measurement:** lineage-4 holdout. It multiplies the in-silico
lineage confound ~3x and adds zero Wilcoxon cells. Full record in `IDEAS.md`.

## Reading rules that bite

- Every `test_macro_auc` is an **11-drug** macro including LEVOFLOXACIN
  (24 R / 105 S). Quote `test_macro_auc_scorable` or recompute over 10.
  `models/drugfusion/HANDOFF.md` and `make_results.py` are still contaminated.
- Genome position at 19 loci has the capacity of a free locus embedding — a gain
  does not show position matters.
- DrugFusion JSONs before 2026-11-20 misreport token width for `--no-distance`.
- `drug_generalisation`: no arm passes the gate on any never-trained drug.
- The confound catalogue (Big-TB ∪ WHO T21 tier 1+2) was **the assistant's
  choice, never confirmed**. Every confound number inherits it.

## In-silico WHO test — live

Steps 1-4 **built and tested** (2026-11-30): the catalogue and cell table, the
write and splice (`models/locusfusion/edit.py`) and the harness
(`models/locusfusion/insilico.py`). Both suites pass as a CPU job
(`DRY=0 bash experiments/insilico_who/submit.sh tests`, job 2455683), which
includes an end-to-end CPU score of PZA on all seven arms. **No GPU run has
been made yet** — `submit.sh score` is the one job left, and nothing here
trains or can move an existing number.

- 3rd edition for schema, 2nd for content. Merged arm A **243** cells; EMB and
  AMK are control-only (every candidate already in training).
- Join by **genome position, never gene name**: fabG1→inhA, furA→katG,
  aftA→embC. The map is a multimap — 984 of 41,854 positions are in two loci.
- fabG1 −15 is **g.1673425** (1673423 is the left edge of a 3-bp double mutant).
- A coding synonymous edit is an **exact no-op** → never a negative control;
  arms D/D2 are. Half of arm A is stop_gained and the token has a `nonsense`
  channel → never pool arm A.
- **Do not glob `regulatory/aligned_atg/`** for geometry; read the cache's
  `config["regulatory"]` (17 loci, no fabG1/embB).
- 29 of 86 3rd-edition cells have two single-base routes; prefer the 2nd
  edition's named allele.

## Open

- In-silico: the `score` GPU job (steps 1-4 are built and tested); arm E
  (group 3, 9,437 cells) parked.
- `test_drug_token_tower_survives_a_drug_with_no_genes` never root-caused.
- OFX vs LFX vectors not identical (cosine 0.899); `dg_blind_L2` has three score
  groups, not one.
- `probe-new` never run (one GPU job).
- `docs/SIGNIFICANCE_TESTS.md` does not exist (archive-only); replacement drafted.
- `modalities/who/*.parquet` not in `.gitignore` — would be committed.
