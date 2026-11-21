# Meeting, 20 November 2026

Three things, in the order they are argued.

1. **Baselines.** DrugFusion against the other four model families, per drug,
   on the same 19 loci and the same split file. The claim that survives the
   paired test is that the drug-as-input model beats the eleven-output-column
   model, concentrated on the label-scarce drugs; the claim that does not is
   that it matches eleven separate specialists — it loses to them.
2. **Out of training.** The ten held-out-drug runs, against the same
   architecture trained on all eleven and against a substituted classmate.
   Seven of ten clear the substitute; amikacin is the informative failure.
3. **The locus tower.** `experiments/drug_latent_read`, read for one question:
   why is the canonical model still 19 loci? Short answer — arm A6 removed the
   *cost* argument against a genome-scale model, but the genome tower itself is
   −0.022 validation and −0.10 TEST against the same model on 44 loci, so the
   blocker is accuracy, not compute.

Sections 1 and 2 execute `PERDRUG` and `HELDOUT` imported verbatim from
`models/drugfusion/make_results.py`, so no number here can drift from
`models/drugfusion/results.ipynb`. Section 3 is written here.

Every number drops LEVOFLOXACIN, which trains but has no scorable test cell in
lineage 2. CV error bars are sd across the 5 folds; TEST error bars are a 95%
bootstrap over isolates; the two never share a bar or a panel.

## Rebuilding it

```bash
python meetings/2026-11-20/make_notebook.py
sbatch --job-name=meeting_nb -p cpu -c 4 --mem=16G -t 00:30:00 job.sbatch \
    python -m jupyter nbconvert --to notebook --execute --inplace \
    meetings/2026-11-20/meeting.ipynb
```

Do not set `MPLBACKEND=Agg` — it makes `plt.show()` a no-op and the notebook
executes with no embedded figures.

## Figures

| stem | what is on the axes |
|---|---|
| `fig_three_way` | per-drug CV and TEST AUC, one bar per model family |
| `fig_sel_heldout` | held-out drug TEST AUC under three conditions |
| `fig_tower_auc` | CV and TEST macro AUC, the six 5-fold tower runs |
| `fig_tower_scale` | fold-0 macro AUC and seconds per epoch, all eight tower runs |

All four land in this folder: the notebook repoints `FIGDIR` at
`meetings/2026-11-20/figures/` straight after setup, so running it leaves the
DrugFusion results figures untouched. The first two stems are the same ones
`models/drugfusion/results.ipynb` writes into its own figure directory when it
runs; these are this meeting's copies.
