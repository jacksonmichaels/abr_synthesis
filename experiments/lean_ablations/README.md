# lean_ablations

Seven single changes to the canonical DrugFusion model, each trained on the same
eleven drugs, lineage-2 split and protocol as `df_Z_LEAN_L2`, so that every
(fold, drug) cell pairs with it. Picked up from `IDEAS.md` on 2026-11-20:
"Codebook on top of the lean model", "Remove `locus_emb`", "The lean stack,
below 615k parameters" and "Genome position for the across-locus stage".

The reference is **`df_Z_LEAN_L2`**: arm A3, `--no-distance --locus-encoder
shared --summary-norm none`, 870,401 parameters, token width 49. It is read from
`outputs/results/drugfusion/`, not re-run.

## The questions

**1. Codebook.** Can locus identity be stated once? The lean model still names a
locus twice: `locus_emb[L]` added to all 17 tokens, and `null_emb[L]` on the
`[NULL]` summary token (which also goes through `tok_proj` of an empty slot).
`--null-token codebook` makes the summary token *be* the locus's learned vector;
`--locus-emb none` (new) deletes the per-token copy. Codebook was only ever
measured alone against the 60-channel A3 (−0.0023, p = 0.12).

**2. The lean stack.** How far below 870k does the model go? No across-locus
stage (`--fusion-layers 0`) tied on CV but lost 0.014 on TEST against the
no-distance model; the drug tower without its transformer (`--drug-encoder 0`)
cost −0.0018 (p = 0.035) against full A3. Neither was measured against lean,
and they were never combined.

**3. Genome position.** Stage 2 has no position input: nothing says where loci
sit relative to each other. `--genome-pos post_film` (new) adds a locus-level
position — 32 sinusoids of the gene's 5' genome coordinate (wavelengths 1 kb to
one turn of the 4.41 Mb chromosome) plus strand, Linear to `d_model`,
zero-initialised — to the locus vectors **after** the drug FiLM and before the
across-locus stage. The token-level codon coordinate is untouched.

## Arms

| run | change to lean | parameters | Δ |
|---|---|---|---|
| `df_Z_LEAN_L2` (reference) | — | 870,401 | |
| `la_codebook_L2` | `--null-token codebook` | 870,401 | 0 |
| `la_nolocemb_L2` | `--locus-emb none` | 867,969 | −2,432 |
| `la_codebook_nolocemb_L2` | both | 867,969 | −2,432 |
| `la_nofuse_L2` | `--fusion-layers 0` | 605,441 | −264,960 |
| `la_noenc_L2` | `--drug-encoder 0` | 737,921 | −132,480 |
| `la_nofuse_noenc_L2` | both | 472,961 | −397,440 |
| `la_genomepos_L2` | `--genome-pos post_film` | 874,753 | +4,352 |
| `la_genomepos_shuf_L2` (control stage) | `--genome-pos post_film_shuffled` | 874,753 | +4,352 |

Parameter counts are from the built models
(`models/drugfusion/tests/test_lean_flags.py`), not estimates.

## Decided before running

- **Unit and test.** Exact paired Wilcoxon over the 50 (fold, drug) cells
  against `df_Z_LEAN_L2` (LEVOFLOXACIN has no feasible cell), Hodges-Lehmann
  with its CI, **Holm within each family**: codebook (3), stack (3), position
  (the arm, plus the control and arm-vs-control if the control is run). Folds
  are paired only on matching `val_ids_sha1`.
- **Removals (codebook, stack):** an arm is *adoptable* if it shows no
  significant loss after Holm AND its TEST macro AUC is inside the canonical
  model's paired bootstrap interval (diff CI includes 0). The TEST condition is
  there because `lf_nofuse_A3_L2` tied on CV and lost 0.014 on TEST. A tie is
  not a proof of equivalence; the HL interval is reported so the size of loss
  that cannot be excluded is visible.
- **Codebook, specifically:** the preferred outcome is
  `la_codebook_nolocemb_L2` adoptable — one explicit per-locus codebook and
  nothing else naming the locus. If codebook alone ties and the combination
  loses, the per-token `locus_emb` is doing something the summary token cannot,
  and that is the finding.
- **Additions (genome position):** adopted only on a significant gain over
  lean. See the next section for what such a gain would and would not mean.
- **CV and TEST uncertainties are never mixed:** CV = sd across folds, TEST =
  bootstrap over held-out isolates.
- **Noise floor.** Two identical runs differ by ~0.002 CV (first-fold
  non-reproducibility, `AGENTS.md`). A |Δ| of that size is not a result
  whatever its p-value.

## What genome position can show at 19 loci

The 19 loci's position features (33 numbers each) have **rank 19**. A Linear
layer over them can therefore produce *any* 19 vectors: at this locus set
`post_film` has exactly the capacity of a free per-locus embedding added after
the FiLM, and differs from one only in its starting geometry (neighbouring loci
— `embC/embA/embB`, `fabG1/inhA`, `rpoB/rpoC`, `gyrB/gyrA`, `rrs/rrl`,
`ethA/ethR` — start with similar vectors). So:

- a gain over lean says a post-FiLM per-locus term helps, **not** that position
  helps;
- `la_genomepos_shuf_L2` (stage `control`) has the same capacity with the
  positions permuted across loci. Position is supported only if the arm beats
  that control. Run it if, and only if, the arm beats lean.

The real test of this idea is the whole-genome tower, where loci outnumber the
feature rank and operon neighbours are common. That is not run here.

## Running

```
bash experiments/lean_ablations/submit.sh canary      # 2 short jobs, the new code paths
DEPEND=<id>:<id> bash experiments/lean_ablations/submit.sh main    # 7 jobs
bash experiments/lean_ablations/submit.sh control     # 1 job, only if genomepos gains
python experiments/lean_ablations/make_notebook.py
```

`DRY=1` is the default; `DRY=0` submits. Each job is one GPU, 32 GB, 12 h
(lean ran at 16.3 s/epoch). Results land in `results/<run>/`, weights in
`outputs/model_weights_df/<run>/`.

`--genome-pos` reads each locus's H37Rv span from the aligned reference rows and
the GenBank (`modalities.cds.genome_span`) at start-up and refuses to run if a
locus has none; the canary proves the node can read them.
