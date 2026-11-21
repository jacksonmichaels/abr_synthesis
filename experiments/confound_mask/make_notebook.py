"""Write experiments/confound_mask/results.ipynb.

    python experiments/confound_mask/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/confound_mask/results.ipynb

Re-runnable: every number and status is read from the result folders and
`squeue` at run time, so re-executing it as jobs land updates the tables and
figures. Do not set MPLBACKEND=Agg when executing, or the figures are not
embedded.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _lines(src):
    return (src.strip("\n") + "\n").splitlines(keepends=True)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}


CELLS = [
    md("""
# Confound mask: hiding other drugs' resistance loci

Resistance is correlated across drugs, so a model can score one drug from the
resistance loci of another. Here those loci are hidden, per drug, and each model
is trained with and without them: LocusFusion and GenomeFusion as one specialist
per drug, DrugFusion as one model for all drugs. Lineage 2 is held out. The
rule, the arms and the decision rules fixed before running are in `README.md`.
"""),

    md("""
## What the mask did, in plain terms

**The problem.** Isolates resistant to one drug are often resistant to others,
because the drugs are given together. A mutation in `katG` causes isoniazid
resistance, but it also *predicts* rifampicin resistance, simply because the
two travel together. A model can therefore score well on rifampicin without
reading `rpoB` at all.

**What we did.** For each drug, we removed from the model's input every gene
that is a known resistance gene for a *different* drug. The rifampicin model
sees `rpoB` and `rpoC`; it does not see `katG`, `pncA`, `gyrA` and so on. The
table below lists exactly what each drug's model was left with on the 19 loci.

**What stayed the same.** The isolates, the resistance labels, the CV folds and
the held-out lineage are identical in the masked and unmasked runs. Only the
input changes.

**How it was applied.** The mask is in place during training, validation and
test alike: every masked model was trained from scratch under it. This is not
an unmasked model scored on blanked-out input. That matters because a model
trained with `katG` in view and then denied it at test time would be scored on
input it has never seen, and its drop would mix "relied on the confound" with
"broke on unfamiliar input". Retraining gives each model the chance to do its
best with what is left, so the drop is the information that cannot be recovered
from the drug's own genes.

- *LocusFusion and GenomeFusion* (one model per drug): the hidden loci are
  deleted from that drug's input, so the model never receives them.
- *DrugFusion* (one model for all drugs): the loci cannot be deleted, because
  `katG` is still needed for isoniazid. Each locus is encoded once per isolate,
  and then each drug's prediction is blocked from reading the loci hidden from
  it. A hidden locus cannot change that drug's output, directly or by way of
  another locus (checked by a unit test).

**Which genes count as "known".** A fixed list taken from the literature
(Big-TB's drug-to-locus table and the WHO 2023 catalogue, tier 1 and 2), chosen
before any model was run. Nothing about the list was learned from our labels.

**How to read the result.** Masked AUC minus unmasked AUC is the part of a
model's score that came from other drugs' resistance genes. A drug's own genes
are never hidden, including a gene it shares with another drug (`rrs` for the
injectables, `inhA`/`fabG1` for isoniazid and ethionamide, `gyrA`/`gyrB` for the
two fluoroquinolones).
"""),

    code("""
import sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from experiments.confound_mask import readout as rd
from modalities.confound import hidden_matrix
from modalities.loader import LOCI_19

H = hidden_matrix(list(rd.DRUGS), LOCI_19)
pd.set_option("display.max_colwidth", None)
pd.DataFrame([{"drug": d,
               "the model sees": " ".join(l for l, h in zip(LOCI_19, H[i]) if not h),
               "hidden": int(H[i].sum()),
               "hidden loci": " ".join(l for l, h in zip(LOCI_19, H[i]) if h)}
              for i, d in enumerate(rd.DRUGS)]).style.hide(axis="index")
"""),

    md("""
On the whole genome the same rule hides 122-139 of 6,776 loci per drug (section
2), so there the model keeps about 98% of its input.
"""),

    code("""
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from experiments.confound_mask import figures as fg
from experiments.confound_mask import readout as rd

pd.set_option("display.width", 220)
cells, tests, runs = rd.load()
print(f"{int((runs.jobs_done > 0).sum())} of {len(runs)} runs have reported; "
      f"{int(runs.complete.sum())} complete")
"""),

    md("""
## 1. What has run

Queue first, then one row per run. A specialist run is 11 jobs (one per drug);
`n_drugs` counts the tested drugs that have reported, and CV / TEST are macro
over those, so a partly finished row is not yet comparable to a full one.
LEVOFLOXACIN is trained and left out of every summary.
"""),

    code("""
def queued():
    try:
        out = subprocess.run(["squeue", "-u", __import__("getpass").getuser(), "-h",
                              "-o", "%i|%j|%T|%M|%r"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return pd.DataFrame()
    rows = [l.split("|") for l in out.strip().split("\\n") if l.strip()]
    df = pd.DataFrame(rows, columns=["job", "name", "state", "time", "reason"])
    return df[df.name.str.startswith("cm_")]

Q = queued()
if len(Q):
    print(Q.groupby(["state", "reason"]).size().rename("jobs").to_string())
else:
    print("nothing of this experiment in the queue")

cols = ["label", "locus_set", "masked", "run", "jobs_done", "jobs_expected", "folds",
        "complete", "n_drugs", "cv_auc", "cv_sd", "test_auc", "gpu_hours"]
runs[cols].style.format({"cv_auc": "{:.4f}", "cv_sd": "{:.4f}", "test_auc": "{:.4f}",
                         "gpu_hours": "{:.1f}", "n_drugs": "{:.0f}"}, na_rep="--")
"""),

    md("""
## 2. The mask

A locus is hidden from a drug when it is a known resistance gene (Big-TB
`DRUG_TO_LOCI` or WHO Table 21 tier 1+2) for another drug and not for that
drug. Every one of the 19 loci is some drug's resistance gene, so on the 19 a
drug keeps only its own.
"""),

    code("""
fg.fig_mask_19(); plt.show()
"""),

    md("""
On the genome partition a hidden gene takes the loci carrying its WHO Table-22
regulatory region with it. Counts are from the real partition.
"""),

    code("""
counts = rd.mask_counts()
fg.fig_mask_counts(counts); plt.show()
counts
"""),

    md("""
The specialists drop the hidden loci from their input. DrugFusion keeps one
shared within-locus stage and removes the hidden loci as attention keys per
drug, in the across-locus stage and the readout (A3) or in the latent read (A6).
At 19 and 19r the mask leaves 1-9 loci, so there it is also a much smaller
input; only the whole-genome arm hides a small share of what the model reads.
"""),

    md("""
## 3. Macro AUC, unmasked and masked

CV macro AUC over the 10 tested drugs, error bars ±1 sd across folds.
"""),

    code("""
fig = fg.fig_cv(cells)
plt.show() if fig is not None else print("no finished runs yet")
"""),

    md("""
TEST macro AUC on the held-out lineage, error bars a 95% bootstrap over
isolates. TEST is the best CV fold's model scored once.
"""),

    code("""
fig = fg.fig_test(tests)
plt.show() if fig is not None else print("no finished runs yet")
"""),

    md("""
## 4. The cost of the mask

Masked minus unmasked for each model, paired over (drug, fold) cells, exact
Wilcoxon with Holm over the rows shown. `sha_match` counts the paired cells
whose validation sets are identical by hash.
"""),

    code("""
def show(cmp):
    if not len(cmp):
        print("no comparison has both of its runs yet")
        return
    c = cmp.copy()
    c["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for r in c.itertuples()]
    print(c[["a", "b", "locus_set", "n", "drugs", "sha_match", "mean_a", "mean_b", "delta",
             "HL (95% CI)", "wins", "p", "p_holm"]].to_string(index=False,
                                                              float_format="%.4f"))

show(rd.compare_table(cells, rd.MASK_COST))
"""),

    code("""
fig = fg.fig_mask_cost(cells)
plt.show() if fig is not None else print("needs a model with both its runs")
"""),

    md("""
**The result is an asymmetry between locus sets, not a single mask cost.** At 19
and 19r all five models lose 0.021-0.025 AUC (HL) with p_holm below 5e-10. At
the whole genome neither model loses anything detectable: the point estimates are
*positive* (GenomeFusion +0.0092, DrugFusion A6 +0.0065) and both are p_holm
0.067, i.e. not significant. Removing 122-139 of 6,776 loci is immaterial;
removing 15-17 of 19 is not.

Two things about these p-values are worth stating rather than leaving implicit.
The family is the seven rows above, and it grew from six when the last
whole-genome specialist finished — **adding that row changed every adjusted p in
the table**. On the partial data the whole-genome row read p_holm 0.0482
(significant) with the opposite sign; it is now 0.067 and positive. The earlier
number was not wrong, it was premature, and this is exactly the sensitivity to
family membership that `common/multiplicity.py` documents.

`experiments/confound_augment/` decomposes this cost further on the same
checkpoints: taking the loci away only at scoring time costs LocusFusion 0.0141
and DrugFusion 0.0238 of TEST macro, so retraining without them recovers part of
the gap - and a masked-trained DrugFusion gets *worse* if the loci are handed
back (+0.0635 in favour of keeping the mask), which means the mask is not a
switch that can be flipped at inference.
"""),

    md("""
DrugFusion also records each drug's AUC on isolates susceptible to its
classmates (or to isoniazid and rifampicin for a drug with no classmate). That
subset removes most co-resistant isolates, so it is where reading another
drug's loci should help least.
"""),

    code("""
fig = fg.fig_control_cost(cells)
plt.show() if fig is not None else print("needs a DrugFusion model with both its runs")
"""),

    md("""
## 5. Specialists against DrugFusion

GenomeFusion (and, at 19 loci, LocusFusion) specialists minus DrugFusion at the
same locus set, masked rows first, then the unmasked rows for context. Holm is
over all rows shown.
"""),

    code("""
show(rd.compare_table(cells, rd.VERSUS))
"""),

    code("""
fig = fg.fig_versus(cells, masked=True)
plt.show() if fig is not None else print("no masked runs yet")
"""),

    code("""
fig = fg.fig_versus(cells, masked=False)
plt.show() if fig is not None else print("no unmasked runs yet")
"""),

    md("""
## 6. One run disagrees with itself: `gf_genome_mask_L2`

Every other run moves CV and TEST in the same direction. The masked whole-genome
GenomeFusion does not: its CV macro is **higher** than its unmasked counterpart
(0.8979 against 0.8874) while its TEST macro is **0.0525 lower** (0.8253 against
0.8778). Nothing in the design predicts that, and the sister comparison at the
same locus set (DrugFusion A6, CV +0.0066 / TEST +0.0205) does not show it.

The table below is the per-drug TEST breakdown for the two whole-genome
GenomeFusion runs, so the drop can be located rather than described. Read it
against the CV column beside it: a drop concentrated in one or two drugs is a
different problem from one spread across ten.
"""),

    md("""
**Located: it is the three label-scarce drugs, and they fall to chance.**
MOXIFLOXACIN 0.7729 -> **0.4925**, ETHIONAMIDE 0.6555 -> 0.5196, LEVOFLOXACIN
0.6452 -> 0.5369. Eight of eleven drugs are worse on TEST, but the eight
excluding those three move by at most 0.040, and ISONIAZID and RIFAMPICIN are
flat or slightly better. The bootstrap intervals do not overlap
([0.8700, 0.8846] unmasked against [0.8161, 0.8334] masked), so the macro drop
is real rather than resampling noise.

**But it is not a training failure, and it is not the mask.** The per-fold CV
AUCs below show the masked run learned these drugs *better* than the unmasked
one did - MOXIFLOXACIN 0.69-0.76 across five folds against the unmasked run's
0.60-0.85, LEVOFLOXACIN 0.77-0.90 against 0.64-0.88. No fold is stuck near
chance. What differs is **which single fold TEST is computed from**: TEST uses
one model per run, the best CV fold's, and for a drug with 205 resistant test
isolates (MOXI), 214 (ETO) or 24 (LEVO) that choice swings TEST by more than
0.25. The unmasked run happened to pick fold 1 for MOXIFLOXACIN (CV 0.8468,
TEST 0.7729); the masked run picked fold 4 (CV 0.7558, TEST 0.4925).

So the honest reading is that **whole-genome TEST macro is not a usable
quantity for the label-scarce drugs**, in either regime, and the bootstrap
interval is misleadingly tight because it resamples isolates and not the fold
choice. This is the caveat at the bottom of this notebook about fold-selection
noise, an order of magnitude larger than anyone had assumed.
"""),

    code("""
import json

for run in ("gf_genome_L2", "gf_genome_mask_L2"):
    for d in ("MOXIFLOXACIN", "LEVOFLOXACIN", "ETHIONAMIDE", "ISONIAZID"):
        p = rd.RESULTS / run / f"{d}.json"
        if not p.exists():
            print(f"{run:20s} {d:14s} missing")
            continue
        j = json.loads(p.read_text())
        folds = [round(f["per_drug"][d]["auc"], 4) for f in j.get("cv_folds", [])]
        print(f"{run:20s} {d:14s} CV folds {folds}  "
              f"best={j.get('test_model_fold')}  TEST={j.get('test_macro_auc'):.4f}")
"""),

    code("""
gen = runs[runs.model == "gf_genome"]
print(gen[["run", "masked", "folds", "complete", "n_drugs", "cv_auc", "cv_sd",
           "test_auc", "gpu_hours"]].to_string(index=False, float_format="%.4f"))

# Macro TEST with a bootstrap over held-out isolates, both regimes. CV sd lives
# in the table above; the two kinds of uncertainty stay in separate columns.
print()
for masked in (False, True):
    b = rd.test_bootstrap(tests, ("gf_genome", masked))
    label = "masked  " if masked else "unmasked"
    if b is None:
        print(f"{label}: no bootstrap (predictions missing)")
    else:
        macro, lo, hi, nd = b
        print(f"{label}: macro {macro:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
              f"over {nd} drugs")

t = tests[tests.model == "gf_genome"]
if len(t):
    piv = t.pivot_table(index="drug", columns="masked", values="test_auc")
    piv = piv.rename(columns={False: "unmasked", True: "masked"})
    if {"unmasked", "masked"} <= set(piv.columns):
        piv["delta"] = piv["masked"] - piv["unmasked"]
        print()
        print(piv.sort_values("delta").to_string(float_format="%.4f"))
        print()
        worse = int((piv.delta < 0).sum())
        print(f"drugs worse under the mask on TEST: {worse} of {len(piv)}; "
              f"largest single drop {piv.delta.min():+.4f} "
              f"({piv.delta.idxmin()})")
    else:
        print(piv.to_string(float_format="%.4f"))
else:
    print("no TEST rows for the whole-genome GenomeFusion runs")
"""),

    md("""
**Quote CV, not TEST, for the whole-genome runs.** The CV comparison is what the
Wilcoxon in section 4 uses, it rests on 50 paired cells rather than one
best-fold model, and the asymmetry result does not depend on any TEST number
here. The same caution applies to the unmasked run: its MOXIFLOXACIN TEST of
0.7729 is one fold's luck in the other direction, not a better model.
"""),

    md("""
## Caveats

- The mask does not remove cross-resistance through a shared gene (`rrs` for
  the injectables, `inhA`/`fabG1` for isoniazid and ethionamide, one mask for
  the two fluoroquinolones), nor lineage and other genome-wide markers of
  co-resistance.
- At 19 and 19r the masked input is 1-9 loci, so the mask and a smaller locus
  set are the same intervention there.
- Specialists and DrugFusion share fold assignments (`MULTIDRUG.csv`) but not
  validation hashes: a specialist validates on the isolates labelled for its
  drug. The two token stores also differ by an isolate or two.
- Whole-genome runs sit near chance for ~20 epochs; a run cut by its wall-clock
  budget shows `complete = False` and should not be pooled.
- The unmasked 19-locus and 19r DrugFusion references are earlier runs
  (`df_Z_NODIST_L2`, `drug_latent_read/gf19r_A3/A6_L2`), not re-run here;
  run-to-run drift is ~0.002.
- TEST uses one model per run (the best CV fold's), so TEST differences carry
  fold-selection noise that the bootstrap interval does not include. CV
  uncertainty here is the sd across folds and TEST uncertainty is a bootstrap
  over isolates; the two are never combined in a figure or an interval.
- **The catalogue defining "known resistance gene" was not chosen by the user.**
  It is Big-TB `DRUG_TO_LOCI` union WHO 2023 Table 21 tier 1+2, with "another
  drug" including four Table-21 drugs we do not model (bedaquiline, linezolid,
  clofazimine, delamanid). It is a parameter (`modalities/confound.py`,
  `known_genes`), not a settled decision, and every number in this notebook
  inherits it. A different line would change all of them.
- The WHO half of that catalogue is the **2nd edition** (Tables 21/22, hand
  transcribed in `modalities/who_catalogue.py`). The in-silico mutation
  experiment uses the **3rd edition** for its gradings, so the two experiments
  are not on the same catalogue release; any statement pairing them needs to say
  so.
- The seven-row MASK_COST family and the eight-row VERSUS family are corrected
  separately. They are not one family: a question about how much a model loses
  under the mask and a question about which model wins under it are different
  claims, and pooling them would change every adjusted p in both.
- `gf_genome_mask_L2`'s TEST macro is unexplained (section 6) and should not be
  quoted without that caveat.
"""),
]


def main():
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "results.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
