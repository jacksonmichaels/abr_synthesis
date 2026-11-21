# abstract_models

**Question.** Can the drug change how genotype features are *extracted*, rather
than how a fixed genotype summary is *read out*?

DrugFusion as built does not. Its best arm A3 reaches CV 0.9180 on lineage 2,
but against its own shuffled drug fields it measures **HL +0.0001
[−0.0031, +0.0035], p = 0.99 over 55 cells** — the features are being read as a
drug identifier. Three designs that share no architecture move the join
earlier; `models/abstract/README.md` has the designs, this folder has the runs.

## Decided before running

1. **The gate is the shuffled control, not the leaderboard.** Each model is
   compared against *its own* `--shuffle-fields 0` run, submitted in the same
   batch so the two never straddle a code change. A model that beats
   DrugFusion while tying its own shuffle has learned nothing about drug
   biology.
2. **Cells are (drug, fold) pairs**, 11 × 5 = 55. Pairing on folds alone gives
   5, and an exact Wilcoxon on 5 pairs cannot return p < 0.0625 however large
   the effect — verified: a shift of +0.050 with a CI of [0.049, 0.051] still
   returns p = 0.0625.
3. **~0.002 is noise.** The first CV fold of a process is not bit-reproducible
   in this repo.
4. **Per-drug, never pooled**, and the co-resistance control on every arm.

## Runs

CPU only. `metric` is deliberately absent — 145 parameters but ~27 CPU-hours,
because being non-parametric means re-reading the whole bank every step. It
needs a GPU: `bash models/abstract/submit.sh main 2`.

```bash
bash experiments/abstract_models/submit.sh canary 2      # dry run
DRY=0 bash experiments/abstract_models/submit.sh canary 2
# chain the full runs behind a canary so a bug costs one short job, not four
DRY=0 DEPEND=<canary id> bash experiments/abstract_models/submit.sh main-ef 2
DRY=0 DEPEND=<canary id> bash experiments/abstract_models/submit.sh main-gr 2
```

Submitted 2026-11-18, lineage 2, `-p cpu -c 8 --mem=32G`:

| job | run | what |
|---|---|---|
| 1980788 | `canary_effectfield_L2` | 1 fold, 20 epochs |
| 1980792 | `canary_graph_L2` | 1 fold, 20 epochs |
| 1981002 | `effectfield_L2` | full 5-fold, `afterok:1980788` |
| 1981004 | `shuffle_effectfield_L2` | its control, `afterok:1980788` |
| 1981006 | `graph_L2` | full 5-fold, `afterok:1980792` |
| 1981007 | `shuffle_graph_L2` | its control, `afterok:1980792` |

## Result (all six jobs COMPLETED 2026-11-19)

**Both models tie their own shuffled drug fields. Neither clears the gate.**

| model | real CV | shuffled CV | HL | 95% CI | p | p_holm |
|---|---|---|---|---|---|---|
| effectfield | 0.9100 | 0.9083 | +0.0005 | [−0.0013, +0.0023] | 0.57 | 0.57 |
| graph | 0.8907 | 0.8911 | +0.0013 | [−0.0004, +0.0029] | 0.14 | 0.28 |

Cells are (drug, fold), n = 55. Both CIs contain zero and both lie entirely
inside ±0.003, i.e. within the ~0.002 run-to-run drift. For reference,
DrugFusion A2 against its own shuffle is HL +0.0001 [−0.0031, +0.0035],
p = 0.99.

The `graph` row shows why the gate is read from cells and not from the
headline: its macro CV is 0.0005 *lower* than its shuffle, but the HL over
cells is *positive*, because LEVOFLOXACIN alone (−0.0254) moves the mean and
not the median.

**Between the two models**, effectfield beats graph: HL +0.0079
[+0.0035, +0.0132], p = 0.0003 over 55 cells.

So moving the drug join earlier — to generated per-site weights, or to a node
in a mechanism graph — does not by itself make the drug fields carry biology.
Three architectures that share no components now fail the same way, which
makes "the join is too late" a much weaker explanation than it was with
DrugFusion alone, and points at the data ceiling instead.

Not tested by these runs: gate (1), single-task PZA/ETO against v5_fixed. No
single-task stage was submitted. The multi-drug per-drug numbers sit below
v5_fixed single-task (PZA 0.9471 vs 0.9573, ETO 0.8244 vs 0.8376), but those
are not the matched comparison the gate asks for.

Measured cost, 8 CPU cores, against my pre-run estimates:

| run | wall | estimated |
|---|---|---|
| `effectfield_L2` | 0:56 | ~0.4 h |
| `shuffle_effectfield_L2` | 0:56 | — |
| `graph_L2` | 3:52 | ~2.3 h |
| `shuffle_graph_L2` | 3:39 | — |

Both ran longer than estimated (2.3x and 1.7x) and both finished inside their
walltime asks of 6 h and 12 h.

## Read-out

`results.ipynb` — completion table first, then the gate, per-drug AUC and the
co-resistance control. Every number is read from `results/` and `squeue` at run
time, so re-executing it as jobs land updates everything:

```bash
python experiments/abstract_models/make_notebook.py        # rebuild the notebook
python -m jupyter nbconvert --to notebook --execute --inplace \
    experiments/abstract_models/results.ipynb
```

`readout.py` holds the statistics (exact paired Wilcoxon, Hodges–Lehmann
estimate and distribution-free CI, Holm). It refuses to pair folds whose
`val_ids_sha1` differ, so a comparison cannot silently straddle two splits.

## Not covered here

Held-out-drug arms — the setting where drug features can do work an identifier
cannot — and lineages 1/3, which are feasible only for EMB/INH/PZA/RIF/STR.
LEVOFLOXACIN trains but has no feasible test cell in any lineage.
