# paper/runs: the main grid on lineage holdouts 4, 1 and 3

`submit_holdouts.sh` stages the runs that extend the lineage-2 main results to the
other three leave-one-major-lineage-out holdouts (`docs/paper/PAPER_PLAN.md` §2).
It is a dry run by default; the printed commands of every stage are in `DRYRUN.txt`.

```bash
bash paper/runs/submit_holdouts.sh canary          # prints; DRY=0 submits
DRY=0 bash paper/runs/submit_holdouts.sh canary    # read the 5 logs first
DRY=0 bash paper/runs/submit_holdouts.sh grid      # HOLDOUTS="4" to do L4 before L1/L3
DRY=0 bash paper/runs/submit_holdouts.sh gf-canary
DRY=0 bash paper/runs/submit_holdouts.sh gf        # GF_HOLDOUTS="2 4" by default
```

## Where every flag comes from

Each command copies the job that produced the lineage-2 run (the `+ python ...`
line of its log in `outputs/logs/`), with only the split and run name changed:

| model | lineage-2 run | source of the flags | new run(s) |
|---|---|---|---|
| LocusFusion v5_fixed specialist | `locusfusion/v5_fixed_match_L2` (11 drugs) | `lfm_*_L2` logs, jobs 1978587-97: `--drugs D --input-drugs all --split-file heldout_2/MULTIDRUG.csv` | `v5_fixed_match_L<L>` **+ `--save-all-folds`** |
| stacked CNN, per-drug promoters | `stacked_cnn/cnn19all_L2` | `cnn19all_*` logs: `--modalities all --loci <19> --split-dir heldout_2_match --epochs 300 --patience 30 --min-epochs 50` | `cnn19all_L<L>` **+ `--save-weights all`** |
| stacked CNN, all 17 promoters | `stacked_cnn/cnn19reg_L2` | as above + `--regulatory-union` | `cnn19reg_L<L>` **+ `--save-weights all`** |
| LASSO | `lasso/lasso_19_L2` | `lasso19_*` logs: `--locus-set all --split-dir heldout_2_match` | `lasso_19_L<L>` |
| DrugFusion lean (L4 only) | `drugfusion/df_Z_LEAN_L2` | log of job 1986409: `--drugs all --arm A3 --no-distance --locus-encoder shared --summary-norm none --drug-repr genes_dense` | `df_Z_LEAN_L4` |
| GenomeFusion 19r | `experiments/confound_mask/results/gf19r_L2` | `confound_mask/submit.sh` stage `gf19r`, unmasked: `--locus-set 19r --max-hours 10 --split-file heldout_2/MULTIDRUG.csv` | `genomefusion/gf19r_main_L{2,4}` **+ `--test-every-fold`** |
| GenomeFusion whole genome | `experiments/confound_mask/results/gf_genome_ft_L2` | stage `foldtest`, unmasked: `--locus-set genome --max-hours 44 --test-every-fold` | `genomefusion/gf_genome_main_L{2,4}` |

Notes:
- `v5_fixed_L2` (7 drugs, per-drug split file and per-drug input set) is **not** the
  canonical run and is not copied. The canonical `v5_fixed_match_L2` trains each
  specialist on `MULTIDRUG.csv` with the eleven-drug input (17 promoter windows,
  11 proximity channels, token width 60), so its folds match DrugFusion's.
- `heldout_<L>_match/` is what `heldout_2_match/` is: `<DRUG>.csv` symlinks to
  `../heldout_<L>/MULTIDRUG.csv`, so CNN and LASSO see the same folds. `DRY=0`
  creates the missing links for the holdout it is about to run.
- GF runs get `_main_` names because `outputs/model_weights_gf/gf19r_L2` and
  `gf_genome_L2` already hold the confound-mask experiment's weights (GF names its
  weight folder after `--out`). The old `gf19r_L2` / `gf_genome_L2` JSONs were
  written before the 2026-11-22 label fix; the new ones carry `label_convention`.
- `--test-every-fold` on GF writes `fold<k>.pt` for every fold and scores TEST
  with each, as `gf_genome_ft_L2` did. `gf19r_L2` ran without it; the trained
  model is the same, only extra outputs are written.
- Lineage 2 is refused by `canary` and `grid`: those run names exist.
- LEVOFLOXACIN is never run. Drugs per holdout come from `outputs/results/splits/summary.csv`
  (`feasible`): L4 10 drugs, L1 and L3 EMB/INH/PZA/RIF/STR.
- LASSO saves no weights at all (the JSON holds its top coefficients only); there
  is no fold-weights option for it.

## Job counts and cost

GPU-hours are the lineage-2 runs' `seconds` (summed over the same drugs), scaled
by training rows: L4 has 8,356 MULTIDRUG train rows against L2's 14,321 (×0.58);
L1/L3 have ~10% more per-drug train rows than L2 (×1.1). Treat them as ±30%.

| stage | jobs | estimate |
|---|---|---|
| canary (L4, ETHIONAMIDE) | 4 GPU + 1 CPU | < 1 GPU-h |
| grid, L4 | 10 LF + 20 CNN + 10 LASSO + 1 DF = 41 | LF 3.8, CNN 27, DF 1.2 → **~32 GPU-h**; LASSO ~2 CPU-job-h |
| grid, L1 | 5 LF + 10 CNN + 5 LASSO = 20 | LF 6.0, CNN 42 → **~48 GPU-h**; LASSO ~4 CPU-job-h |
| grid, L3 | 20 | **~48 GPU-h** |
| grid total | **81** | **~128 GPU-h** |
| gf-canary | 2 | ~1-2 GPU-h |
| gf, L2 | 10 gf19r + 10 genome = 20 | 19r 10.9, genome 121 (from `gf_genome_ft_L2`) → **~132 GPU-h** |
| gf, L4 | 20 | 19r ~6.4, genome ~70 → **~77 GPU-h** |
| gf total | **40** | **~209 GPU-h** |

Lineage-2 references: LF match 23,567 s over 10 drugs (INH longest, 4,920 s); CNN
all 83,020 s / reg 84,778 s (INH 17,243 s); DF lean 6,986 s; GF 19r 39,366 s;
GF genome-ft 437,125 s (INH 99,158 s = 27.5 h).

Requests above the defaults (copied from the lineage-2 jobs, flagged here):
- **stacked CNN: `--mem=128G`, `-t 16:00:00`** (both above 64G / 12 h). The L2 jobs
  ran 1-5 h; the slowest L1/L3 CNN job is projected ~5.5 h.
- **GF genome: `--mem=48G`, `-t 48:00:00`**, `--max-hours 44`. L2 INH took 27.5 h.
- LF, DF, GF 19r: 32G / 12 h. LASSO: CPU, 2 cores, 64G, 12 h.

## Reading results

- LF: `outputs/results/locusfusion/v5_fixed_match_L<L>/<DRUG>.json`; weights
  `outputs/model_weights_lf/v5_fixed_match_L<L>/<DRUG>/{best,fold0..fold4}.pt`;
  the JSON gains a `fold_weights` map (only with `--save-all-folds`).
- CNN: `outputs/results/stacked_cnn/cnn19{all,reg}_L<L>/<DRUG>__dna+protein+biophysical+regulatory.json`,
  weights listed in `weights_location.json` of that folder.
- LASSO: `outputs/results/lasso/lasso_19_L<L>/<DRUG>__dna-onehot-all.json`.
- DF: `outputs/results/drugfusion/df_Z_LEAN_L4/MULTIDRUG.json` (`cv_auc_mean`
  includes LEVOFLOXACIN; use the per-drug block over the 10 scorable drugs).
- GF: `outputs/results/genomefusion/{gf19r,gf_genome}_main_L<L>/<DRUG>.json`;
  check `complete` is true (a run cut by `--max-hours` writes the folds it finished).
- Pair models only on matching `val_ids_sha1` (LF, GF, DF record it).
- **A failed job can exit 0 and show COMPLETED.** Check every log:
  `grep -lE "FAILED|Traceback" outputs/logs/*_L4-*.out`, and `./status.sh`.
- Canary checks: LF wrote `fold0.pt` and `best.pt` with identical state;
  CNN JSON shows `save_weights: all` and, for `cnn19reg`, 17 `regulatory:*` blocks
  (fewer than 4 means `--regulatory-union` did not take effect); DF JSON has
  `token_width` 49 (C_BASE, no distance channels; files before 2026-11-20 misreported this as 60); LASSO JSON split_dir is `heldout_4_match`.
