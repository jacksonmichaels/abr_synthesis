# Genetic-interaction table (Kresse et al., Nature)

`41586_2026_11212_MOESM5_ESM.xlsx` — Supplementary Table 3, "Gene interaction
scores and size-corrected ipTMs for all pairs of genes targeted in
M. tuberculosis". The file is 68 MB, so it lives in the workspace `data/` folder
beside the repo, not in git: `paths.GI_XLSX`
(`<workspace>/data/gene_interaction/41586_2026_11212_MOESM5_ESM.xlsx`,
override `ABR_GI_XLSX`).

Sheet `Mtb GIs and ipTMs` (`xl/worksheets/sheet2.xml`) is ~445 MB of
uncompressed XML — 290,703 data rows x 42 columns — so it is parsed by a batch
job, never on a login node:

```bash
sbatch -c 1 --mem=4G -t 00:20:00 job.sbatch python -m modalities.gene_interaction.parse_gi
```

One core is right: the parse is single-threaded pure-Python XML streaming. From
bounded runs it costs ~0.1 ms and ~0.76 kB resident per row on top of ~2 s and
~120 MB fixed, so the full sheet is ~1 min and well under 1 GB.

Smoke test first (reads 2,000 rows, a few seconds, safe anywhere):

```bash
python -m modalities.gene_interaction.parse_gi --max-rows 2000 --out "$TMPDIR/gi_smoke"
```

Outputs, under `paths.GI_PARSED` (`outputs/gene_interaction/parsed/`, override
`ABR_GI_PARSED`):

| file | what |
|---|---|
| `gi_pairs.npz` | every pair: gene index, GI score and posterior per experiment, joint probabilities and call, ipTM, PPI confidence, self and polar flags |
| `gi_loci.npz` | dense 19x19 slices over the curated loci |
| `summary.json` | row and gene counts, which curated loci are present |

`joint_call`, `call1`, `call2` and `ppi` are string arrays, not numbers:
`ppi` (from `ppi_confidence_local`) is the Legend sheet's `none` / `low` / `med`
/ `high` / `NA` banding of `sc_iptm_local`, and the calls share the
`negative` / `likely-negative` / `no-interaction` / `likely-positive` /
`positive` / `discordant` / `likely-discordant` vocabulary. The diagonal of
`gi_loci.npz` is the gene's own self-pair row, not zero.

**Join key.** `orf1`/`orf2` are locus tags in RVBD form (`RVBD0001`), mapped to
H37Rv tags (`Rv0001`) and matched to gene names through Mycobrowser's
Locus/Name columns. Gene *names* in the table are never used as the join key:
223 of the 761 mapped genes are named differently there than in Mycobrowser, and
a name join would lose `gid`, which the table calls `gidB`.

**Coverage.** The sheet is every unordered pair, self-pairs included, of exactly
762 genes: 762·763/2 = 290,703, which is the sheet's declared row count. The
first row block (`orf1 = RVBD0001`) pairs one gene with all 762, so the gene
universe and the curated-locus coverage are both settled by the 2,000-row smoke
test:

- 761 genes in `gi_pairs.npz`. The 762nd, `rnpB`, is named rather than tagged in
  the `orf` columns, so it does not map to an Rv tag and is dropped; it shows up
  in `summary.json` as `unmapped_tag_cells` (expect 763 on a full parse).
- 15 of the 19 curated loci present. Absent: `eis`, `ethR`, `rrl`, `rrs` — the
  two rRNAs are not ORFs and so were never targeted.
- 12 mapped tags are not in Mycobrowser r5 (`Rv0787a`, `Rv6030`, …). None are
  curated loci; all 19 resolve name → tag cleanly.

What the smoke test does *not* settle is the pair-level content: at 2,000 rows
`orf1` has only reached the third gene, so `loci_19_pair_rows` is 0 and the
dense slices are empty. A full parse should give `loci_19_pair_rows = 120`
(15·16/2) and 225 finite cells per 19x19 slice (fewer for `iptm`, which is NaN
on self-pairs).

**Sign rule.** Both signs of a GI score mean "these genes interact". Any
attention bias built from this must be sign-free: a negative score must never
reduce attention.
