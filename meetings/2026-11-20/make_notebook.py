"""Write `meetings/2026-11-20/meeting.ipynb`: the meeting read-out.

    python meetings/2026-11-20/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        meetings/2026-11-20/meeting.ipynb

Three sections, in the order they are argued:

  1. baselines      -- DrugFusion against the other model families, per drug
  2. out of training -- the ten held-out-drug runs
  3. the locus tower -- `experiments/drug_latent_read`, and why the canonical
                        model is still 19 loci and not the whole genome

Sections 1 and 2 reuse the code blocks from `models/drugfusion/make_results.py`
verbatim, so a number shown here cannot drift from the DrugFusion results
notebook. Section 3 is new and lives here. Nothing in this notebook trains
anything; every cell tolerates a missing run.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from models.drugfusion.make_results import (  # noqa: E402
    HELDOUT, NEWDRUGS, NEWDRUGS_LEAD, NEWDRUGS_READ, PERDRUG, SETUP, code, md)

# Figures belong to the meeting folder, not to the DrugFusion results folder.
FIGS = '''
# anchored to ROOT, which SETUP found by walking up to the repo root: nbconvert
# runs the kernel with the CWD set to the notebook's own directory, so a path
# relative to the CWD nests itself under meetings/2026-11-20/
FIGDIR = ROOT / "meetings" / "2026-11-20" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
print(f"figures -> {FIGDIR}")
print(f"{len(RUNNING)} project jobs in the queue"
      + (": " + ", ".join(f"{k} {v}" for k, v in RUNNING.items()) if RUNNING else ""))
'''

# ---- section 3: the locus tower ----------------------------------------------
# The experiment pre-registered `df_Z_NODIST_L2` as its reference, not the
# canonical lean model, so that is the reference used here. The two tie
# (+0.0014 mean, HL -0.0003, p = 0.69 over 50 cells), but naming the one the
# runs were actually compared against is the honest choice.
TOWER = '''
LAT = "experiments/drug_latent_read"
TOWER_REF = f"df_Z_NODIST_L{LINEAGE}"          # the experiment's own reference

#: run -> (where it lives, tower, locus set, locus slots, arm)
TOWER_RUNS = [
    (TOWER_REF,                  "drugfusion", "LocusFusion", "19 loci", 19, "A3"),
    (f"lf_nofuse_A3_L{LINEAGE}", LAT, "LocusFusion", "19 loci", 19, "A3, no stage 2"),
    (f"lf_A6_L{LINEAGE}",        LAT, "LocusFusion", "19 loci", 19, "A6"),
    (f"gf19r_A2_L{LINEAGE}",     LAT, "GenomeFusion", "19r, 44 loci", 44, "A2"),
    (f"gf19r_A3_L{LINEAGE}",     LAT, "GenomeFusion", "19r, 44 loci", 44, "A3"),
    (f"gf19r_A6_L{LINEAGE}",     LAT, "GenomeFusion", "19r, 44 loci", 44, "A6"),
    (f"gf_genome_A2_L{LINEAGE}", LAT, "GenomeFusion", "whole genome", 6776, "A2"),
    (f"gf_genome_A6_L{LINEAGE}", LAT, "GenomeFusion", "whole genome", 6776, "A6"),
]

# One definition of "macro AUC" for the whole section: the mean over the
# SCORABLE drugs of one fold, then over folds. fold_cells already drops the
# infeasible cell, so LEVOFLOXACIN is out of every number below -- unlike the
# runners' own `cv_auc_mean`, which averages it in.
def fold_macros(run, model):
    """[macro AUC of fold 0, fold 1, ...] over the scorable drugs."""
    c = fold_cells(run, "MULTIDRUG", model)
    if not c:
        return []
    by = {}
    for (f, d), a in c.items():
        if np.isfinite(a):
            by.setdefault(f, []).append(a)
    return [float(np.mean(v)) for _, v in sorted(by.items())]

rows = []
for run, model, tower, lset, nloci, arm in TOWER_RUNS:
    r = load(run, "MULTIDRUG", model)
    if r is None:
        continue
    folds = r.get("cv_folds", [])
    n_ep = sum(len(f["history"]["val_auc"]) for f in folds)
    fm = fold_macros(run, model)
    pt, lo, hi = macro_test_ci(run, "MULTIDRUG", model)
    rows.append({
        "run": run, "tower": tower, "locus set": lset, "n_loci": nloci, "arm": arm,
        "folds": len(folds), "params": r.get("n_params"),
        # CV mean/sd only where there is more than one fold to take an sd over
        "CV": float(np.mean(fm)) if len(fm) > 1 else np.nan,
        "CV sd": float(np.std(fm, ddof=1)) if len(fm) > 1 else np.nan,
        "fold 0": fm[0] if fm else np.nan,
        "TEST": pt, "TEST lo": lo, "TEST hi": hi,
        "epochs": n_ep,
        "s/epoch": (r.get("seconds") or np.nan) / n_ep if n_ep else np.nan,
        "GPU h": (r.get("seconds") or np.nan) / 3600})
T = pd.DataFrame(rows)

if T.empty:
    print("no drug-latent-read run has finished")
else:
    display(T.set_index("run")[
        ["tower", "locus set", "arm", "folds", "params", "CV", "CV sd",
         "fold 0", "TEST", "epochs", "s/epoch", "GPU h"]].style.format(
        {"params": "{:,.0f}", "CV": "{:.4f}", "CV sd": "{:.4f}",
         "fold 0": "{:.4f}", "TEST": "{:.4f}", "epochs": "{:,.0f}",
         "s/epoch": "{:.1f}", "GPU h": "{:.1f}"}, na_rep="-"))

    C_TOWER = {"LocusFusion": C_LF, "GenomeFusion": ps.MODALITY["dna"]}
    # eight bars share the width six bars have in the other figure, so the
    # locus set is abbreviated here and spelled out in the table above
    SHORT = {"19 loci": "19 loci", "19r, 44 loci": "19r, 44",
             "whole genome": "genome"}
    lab = [f"{a}\\n{SHORT.get(s, s)}" for a, s in zip(T.arm, T["locus set"])]
    col = [C_TOWER[t] for t in T.tower]
    five = T.folds == 5

    # Figure 1: the five-fold runs, the two estimates the repo allows.
    # CV error bars are sd across the 5 folds, TEST a bootstrap over isolates:
    # never the same bar, never the same panel.
    F = T[five]
    if len(F):
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
        flab = [f"{a}\\n{s}" for a, s in zip(F.arm, F["locus set"])]
        bars(axes[0], flab, F.CV.values, errs=F["CV sd"].values,
             colour=None, tick_fs=7.6)
        for b, c in zip(axes[0].patches, [C_TOWER[t] for t in F.tower]):
            b.set_facecolor(c)
        axes[0].set_ylabel("CV macro AUC, 10 scorable drugs")
        title(axes[0], "CV macro AUC by arm and locus set")
        te = F.TEST.values.astype(float)
        bars(axes[1], flab, te,
             errs=yerr(F["TEST lo"].values, F["TEST hi"].values, te), tick_fs=7.6)
        for b, c in zip(axes[1].patches, [C_TOWER[t] for t in F.tower]):
            b.set_facecolor(c)
        axes[1].set_ylabel(f"TEST macro AUC, lineage {LINEAGE}")
        title(axes[1], f"TEST macro AUC by arm and locus set, lineage {LINEAGE}")
        hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in C_TOWER.values()]
        fig.legend(hs, list(C_TOWER), frameon=False, fontsize=8.8, ncol=2,
                   loc="upper left", bbox_to_anchor=(0.055, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        savefig(fig, "fig_tower_auc")
        plt.show()

    # Figure 2: the column every run can appear in -- fold 0 -- against cost.
    # The genome runs are fold 0 only by design, so this is the only matched
    # accuracy comparison that can include them.
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    bars(axes[0], lab, T["fold 0"].values, tick_fs=6.8)
    for b, c in zip(axes[0].patches, col):
        b.set_facecolor(c)
    axes[0].set_ylabel("fold-0 macro AUC, 10 scorable drugs")
    title(axes[0], "Fold-0 macro AUC by arm and locus set")
    # span() caps a y-axis at 1.0 -- it is built for AUC -- so a seconds axis
    # needs its limits given, or the bars are drawn outside the axes and
    # bbox_inches="tight" grows the canvas to fit them.
    _sec = T["s/epoch"].values.astype(float)
    bars(axes[1], lab, _sec, fmt="{:.0f}", tick_fs=6.8,
         ylim=(0, float(np.nanmax(_sec)) * 1.20))
    for b, c in zip(axes[1].patches, col):
        b.set_facecolor(c)
    axes[1].set_ylabel("training wall-clock, seconds per epoch")
    title(axes[1], "Seconds per epoch by arm and locus set")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in C_TOWER.values()]
    fig.legend(hs, list(C_TOWER), frameon=False, fontsize=8.8, ncol=2,
               loc="upper left", bbox_to_anchor=(0.055, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, "fig_tower_scale")
    plt.show()

    # The paired tests. Every row carries how its folds were checked to pair;
    # `hashes match` is the repo's standard, and it holds across the two token
    # stores here, so a LocusFusion-tower run and a GenomeFusion-tower run may
    # be compared fold by fold.
    WHERE = {run: model for run, model, *_ in TOWER_RUNS}
    PAIRS = [
        (f"lf_nofuse_A3_L{LINEAGE}", TOWER_REF, "is stage 2 needed at 19 loci?"),
        (f"lf_A6_L{LINEAGE}", TOWER_REF, "does the latent read hold at 19 loci?"),
        (f"lf_A6_L{LINEAGE}", f"lf_nofuse_A3_L{LINEAGE}", "does latent mixing add anything?"),
        (f"gf19r_A3_L{LINEAGE}", TOWER_REF, "tower swap, same 19 loci"),
        (f"gf19r_A6_L{LINEAGE}", f"gf19r_A3_L{LINEAGE}", "THE arm comparison, within tower"),
        (f"gf19r_A6_L{LINEAGE}", f"gf19r_A2_L{LINEAGE}", "latent read vs one shared pass"),
        (f"gf_genome_A6_L{LINEAGE}", f"gf_genome_A2_L{LINEAGE}", "same, at the genome (fold 0)"),
        (f"gf_genome_A6_L{LINEAGE}", f"gf19r_A6_L{LINEAGE}", "THE cost of the genome (fold 0)"),
    ]
    prows = []
    for a, b, why in PAIRS:
        if a not in WHERE or b not in WHERE:
            continue
        res = wilcoxon_pair(fold_cells(a, "MULTIDRUG", WHERE[a]),
                            fold_cells(b, "MULTIDRUG", WHERE[b]))
        if res is None:
            continue
        n, mdlt, hl, pv = res
        prows.append({"A": a, "B": b, "question": why, "n_cells": n,
                      "mean delta": mdlt, "HL": hl, "p": pv,
                      "folds": pairing_evidence(
                          cell_hashes(a, "MULTIDRUG", WHERE[a]),
                          cell_hashes(b, "MULTIDRUG", WHERE[b]),
                          cell_sizes(a, "MULTIDRUG", WHERE[a]),
                          cell_sizes(b, "MULTIDRUG", WHERE[b]))})
    if prows:
        W = pd.DataFrame(prows)
        W["p_holm"] = holm(W.p.values)
        display(W.set_index(["A", "B"]).style.format(
            {"mean delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
             "p_holm": "{:.4g}"}))

    # the two sentences the section exists to support, computed not typed
    def _get(run, col):
        s = T.loc[T.run == run, col]
        return float(s.iloc[0]) if len(s) else np.nan
    a3, a6 = f"gf19r_A3_L{LINEAGE}", f"gf19r_A6_L{LINEAGE}"
    g6, l6 = f"gf_genome_A6_L{LINEAGE}", f"gf19r_A6_L{LINEAGE}"
    if np.isfinite(_get(a3, "s/epoch")) and np.isfinite(_get(a6, "s/epoch")):
        print(f"at 44 loci, A6 costs {_get(a6, 's/epoch'):.1f} s/epoch against "
              f"A3's {_get(a3, 's/epoch'):.1f} "
              f"({_get(a3, 's/epoch') / _get(a6, 's/epoch'):.2f}x)")
    if np.isfinite(_get(g6, "fold 0")) and np.isfinite(_get(l6, "fold 0")):
        print(f"whole genome vs 44 loci, same arm and tower, fold 0: "
              f"{_get(g6, 'fold 0') - _get(l6, 'fold 0'):+.4f} macro AUC on "
              f"validation, {_get(g6, 'TEST') - _get(l6, 'TEST'):+.4f} on TEST")

    # Did the genome runs stop because they converged, or because the clock ran
    # out? patience is 30, so best-epoch + 30 == epochs means a real early stop.
    for run, model, *_ in TOWER_RUNS:
        if not run.startswith("gf_genome"):
            continue
        r = load(run, "MULTIDRUG", model)
        h = r["cv_folds"][0]["history"]["val_auc"]
        best = int(np.argmax(h))
        print(f"{run}: best epoch {best + 1} of {len(h)} trained -> "
              + ("early stop on patience, not the wall clock"
                 if len(h) - (best + 1) >= 30 else "CHECK: may have been cut off"))
'''

CELLS = [
    md("""
# Meeting read-out — 20 November 2026

DrugFusion: one logit per *(isolate, drug)*, the drug as an **input** instead of
an output column. Everything here holds lineage 2 out, 11 drugs, 5 CV folds.

1. **Baselines** — DrugFusion against the other model families, per drug.
2. **Out of training** — the ten held-out-drug runs: a drug the model never saw.
3. **The locus tower** — why the canonical model is still 19 loci.

Sections 1 and 2 run the same code as `models/drugfusion/results.ipynb`, so no
number here can drift from it. Nothing in this notebook trains anything.
"""),
    code(SETUP),
    code(FIGS),

    md("""
## 1. Baselines

Five families on the same 19 loci, the same modalities and the same split file,
so fold *k* is the same isolates in every one. Canonical DrugFusion is
`df_Z_LEAN_L2`: arm A3 with the distance channels, the per-locus adapter and the
keyed summary norm all removed — 870,401 parameters.

CV error bars are sd across the 5 folds; TEST bars are a 95% bootstrap over
isolates, and only for the families that saved per-isolate predictions. The
paired table under the figure is the comparison proper: exact Wilcoxon over the
(fold, drug) cells, Holm-corrected.
"""),
    code(PERDRUG),

    md("""
**The claim that survives the paired test:** one model with the drug as an input
beats one model with eleven output columns (+0.0093 over 50 cells, p = 0.005),
and the gain is concentrated where labels are scarce — ethionamide +0.040,
moxifloxacin +0.026, amikacin +0.015 — while the four well-determined drugs are
flat.

**The claim that does not:** DrugFusion does *not* match eleven separate
specialists. It loses to them, −0.0058, p = 0.0035. Macro 0.9188 against 0.9238.
That is the honest framing for the talk; "ties the specialists" is wrong.

Against the stacked CNN the two tie on the paired cells (p > 0.3) at an eighth
of the parameters. That tie is not yet a clean comparison — see the caveats.
"""),

    md("""
## 2. Out of training

Ten runs, each holding one drug out of training entirely, then scoring it from
its own drug features. The comparator is the same architecture trained on all
eleven (`df_I_A3_L2`, full A3 — not the lean canonical model, which is a
different network). The substitute bar is what you get by handing the model its
nearest trained classmate's vector instead, so the gap between the two is what
the held-out drug's own features bought.

Drugs run in cosine order to the nearest trained drug, not the usual order by n;
each tick carries its own cosine and substitute.
"""),
    code(HELDOUT),

    md("""
Seven of ten score above their substituted classmate. The informative failure is
**amikacin, −0.176**: substituting capreomycin's vector gives 0.9183, which
equals amikacin's *trained* score of 0.9180 to four decimals, so the trained
model's amikacin prediction carries essentially no amikacin-specific
information. Its own features give 0.7425 at sensitivity 0.943 / specificity
0.361 — saturated, not discriminating.

The mechanism is clean and worth stating: amikacin's distinguishing target is
`eis`, which no other drug targets, so with amikacin held out nothing in
training links `eis` to resistance. Generally — **a held-out drug can only be
scored through targets it shares with trained drugs; the features that make it
distinctive are the ones training gave no signal to interpret.**
"""),

    md(NEWDRUGS_LEAD),
    code(NEWDRUGS),
    md(NEWDRUGS_READ),

    md("""
## 3. The locus tower — why the canonical model is still 19 loci

The canonical arm A3 re-runs the across-locus transformer once per drug. At 19
loci that stage is a 19-token sequence and costs nothing; on the whole genome it
is a ~700-token sequence per isolate and attention is quadratic in it, so the
per-drug stage becomes the dominant cost. `experiments/drug_latent_read` asked
whether that stage can be removed — arm **A6**, where a few drug-derived queries
read the locus vectors directly — and then measured what the whole-genome tower
actually costs in accuracy.

Eight runs: three on the LocusFusion tower at 19 loci, three on the GenomeFusion
tower at the same 19 loci re-partitioned into 44 slots, and two at the full 6,776
loci. The genome pair is **fold 0 only** — pre-registered as a cost measurement,
not an estimate — so the only accuracy column every run can appear in is fold 0,
and that is the one the second figure uses.

Every number below drops LEVOFLOXACIN, which trains but has no scorable test
cell in this lineage.
"""),
    code(TOWER),

    md("""
**The architecture scales.** At 44 loci, A6 ties A3 (HL −0.0007, p = 0.59 over 50
cells) at a little under half the wall clock, 22.3 s/epoch against 47.9. At 19
loci the across-locus stage turns out to be dispensable outright: deleting it and
putting nothing in its place also ties. So the per-drug stage is not load-bearing,
and the cost argument against a genome-scale DrugFusion is answered.

**The genome tower is what is not ready.** Same arm, same tower, same folds,
fold 0: whole genome is **−0.022 macro AUC on validation and −0.10 on TEST**
against the same model on 44 loci (0.9034 vs 0.9252; 0.8097 vs 0.9063). Both
genome runs stopped on patience, 30 epochs past their best, so that gap is not
undertraining. The TEST gap being five times the validation gap is the same
pattern GenomeFusion showed before: whole genome generalises worse across
lineages.

**So the canonical model stays at 19 loci.** The blocker is not DrugFusion's
cost — A6 removed that — it is that 6,776 loci currently buy a worse model than
19 do. A6 is what makes a genome-scale canonical model *possible* once the
genome tower closes its own gap; it is not a reason to move now.
"""),

    md("""
## Where this leaves us

- Canonical: **`df_Z_LEAN_L2`**, A3 lean, 19 loci. Unchanged by section 3.
- **A6 is the arm to carry forward** to any genome-scale work: it ties A3 within
  the tower and is cheaper than even a single shared across-locus pass at 6,776
  loci (151 vs 192 s/epoch).
- The open scientific problem is **not** architectural. The shuffled-feature
  control ties the real arm, so the drug features are read as an identifier
  rather than as chemistry — and three architectures sharing no components
  (DrugFusion, effectfield, graph) now fail that gate identically. That points at
  a data ceiling, not at a fourth architecture.
- Still open: co-resistance. Per-drug AUC restricted to isolates susceptible to
  the drug's classmates is 0.43 for capreomycin, 0.66 ethambutol, 0.73
  pyrazinamide. Arm A5, the proposed fix, failed (−0.0300, p = 3e-13).
"""),

    md("""
## Caveats

- **The stacked CNN comparison is not yet input-matched.** `modalities/loader.py`
  gives a single-drug run only that drug's WHO regulatory set (1–3 promoter
  windows) while a multi-drug run gets the union (17), so each per-drug CNN saw
  1–3 promoters against DrugFusion's 17. That handicaps the CNN, so the measured
  *tie* stands, but no claim that DrugFusion **beats** the CNN can rest on these
  runs. `cnn19reg_L2`, re-run with the new `--regulatory-union` flag, closes it
  and was still in flight when this was generated.
- **The genome rows are one fold.** Pre-registered as a cost measurement and an
  anecdote, not an estimate. Ten cells, not fifty.
- **Run-to-run drift is ~0.002** and one run per cell gives no estimate of it;
  the first CV fold of a process is not bit-reproducible in this repo.
- **The section-3 reference is `df_Z_NODIST_L2`, not the canonical lean model** —
  that is what the experiment pre-registered. The two tie (HL −0.0003, p = 0.69).
- The two token stores hold cohorts differing by one isolate (17,941 against
  17,942), but every fold's `val_ids_sha1` matches, so the validation sets being
  compared are identical and the difference is in the training pool.
- **LEVOFLOXACIN has no feasible test cell** in any lineage: it trains but is
  never scored, and is excluded from every number here. The runners' own
  `cv_auc_mean` does average it in, so it will not always equal the CV column in
  section 3.
- Ethionamide rides the known MSA insertion bug in Sai's `ethA`; every model
  shares it, so comparisons are fair but an ETO number is partly an input
  artefact.
- The held-out stage is ten single numbers, not a significance test.
- **The six new drugs may still be a canary here**: fold 0 only, 8-epoch cap,
  one run. The full `df_TESTDRUGS_L2` was resubmitted on 2026-11-19 (job
  2009610) after failing twice on the gene-less-drug NaN; the cell switches to
  it by itself once it lands, so re-execute this notebook before the meeting
  and check which run the section names.
- One held-out lineage. Nothing here is a paper number.
"""),
]

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    out = HERE / "meeting.ipynb"
    out.write_text(json.dumps(NB, indent=1) + "\n")
    print(f"wrote {out} ({len(CELLS)} cells)")
