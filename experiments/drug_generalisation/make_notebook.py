"""Write experiments/drug_generalisation/results.ipynb.

    python experiments/drug_generalisation/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/drug_generalisation/results.ipynb

Re-runnable: every table, figure and status is read from `results/`, the shared
baseline in `outputs/results/drugfusion/` and `squeue` at run time, so
re-executing it when `dg_rotate_L2` / `dg_rotate3_L2` land adds their rows. The
markdown read-outs quote the numbers as of 2026-11-20 (eight runs finished) and
have to be edited by hand when the tables change. Do not set MPLBACKEND=Agg
when executing, or the figures are not embedded.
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
# Drug generalisation: can a never-trained drug be scored through its vector?

Every run is DrugFusion A3, no distance channels, lineage 2 held out, 17 drugs
of which six are never in the loss (three for `dg_wide_L2`). The gate was fixed
before running (`README.md`): on the never-trained drugs, the drug's own vector
must beat its nearest trained drug's vector, the same drug in the
shuffled-feature run, and the drug-blind run. Prose numbers are as of
2026-11-20; the tables are live.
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

from experiments.drug_generalisation import figures as fg
from experiments.drug_generalisation import readout as rd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def queue():
    try:
        out = subprocess.run(["squeue", "-u", __import__("getpass").getuser(), "-h",
                              "-o", "%j|%T"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return {}
    return dict(l.split("|") for l in out.strip().split("\\n") if "|" in l)


runs = rd.load_runs(queue())
"""),

    md("""
## 1. What has run

`cv_trained` is the CV macro AUC over the eleven originally trained drugs
(LEVOFLOXACIN included), sd across the five folds. The baseline is the shared
`outputs/results/drugfusion/df_TESTDRUGS_L2`; the empty `results/dg_base_L2/`
folder is the cancelled duplicate.
"""),

    code("""
runs[["run", "label", "role", "state", "n_trained", "never_trained", "cv_trained", "cv_sd",
      "hours", "slurm_job"]].style.format(
    {"cv_trained": "{:.4f}", "cv_sd": "{:.4f}", "hours": "{:.2f}", "n_trained": "{:.0f}"},
    na_rep="--")
"""),

    md("""
## 2. The gate

One row per judged run: how many never-trained drugs clear all three
references (95% paired bootstrap over isolates, 2,000 resamples). Drugs whose
score columns are identical are one result read against several label sets and
count as one `unit`.
"""),

    code("""
gate = rd.gate_table(runs)
summary = rd.gate_summary(gate)
summary.style.format({c: "{:+.3f}" for c in summary.columns if c.startswith("mean_d")}
                     | {"mean_own": "{:.3f}"})
"""),

    md("""
GATE_READOUT
"""),

    md("""
The rows behind it. `d_*` is own vector minus the reference on the same
resampled isolates; `same_scores_as` lists drugs with an identical score column
in that run.
"""),

    code("""
def ci(r, k):
    return "--" if r[k] != r[k] else f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"

g = gate[gate.role != "reference"]
show = pd.DataFrame({
    "run": g.label, "drug": g.drug.map(rd.short), "n": g.n, "R": g.n_R,
    "own AUC": [f"{r.own:.3f} [{r.own_lo:.3f}, {r.own_hi:.3f}]" for r in g.itertuples()],
    "substitute": g.substitute_drug.map(rd.short),
    "vs substitute": [ci(r, "d_substitute") for _, r in g.iterrows()],
    "vs shuffled": [ci(r, "d_shuffled") for _, r in g.iterrows()],
    "vs blind": [ci(r, "d_blind") for _, r in g.iterrows()],
    "pass": g["pass"], "same_scores_as": g.same_scores_as})
print(show.to_string(index=False))
"""),

    md("""
TEST AUC per never-trained drug, every run, with the drug's own vector and with
the nearest trained drug's vector in the same model. Error bars: 95% bootstrap
over the isolates labelled for that drug.
"""),

    code("""
fig = fg.fig_gate_auc(gate)
plt.show() if fig is not None else print("the baseline has not finished")
"""),

    code("""
fig = fg.fig_gate_diff(gate)
plt.show() if fig is not None else print("no judged run yet")
"""),

    md("""
## 3. Did a training-time change move a new drug?

Each arm's own-vector AUC minus the baseline's on the same drug and the same
resampled isolates.
"""),

    code("""
avb = rd.arm_vs_baseline(runs)
if len(avb):
    t = avb.assign(drug=avb.drug.map(rd.short),
                   diff=[f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for _, r in avb.iterrows()])
    print(t.pivot(index="label", columns="drug", values="diff")
           .reindex(index=list(dict.fromkeys(avb.label)),
                    columns=[rd.short(d) for d in dict.fromkeys(avb.drug)]).to_string())
else:
    print("no arm has finished")
"""),

    md("""
ARMS_READOUT
"""),

    md("""
## 4. Trained drugs

Not the criterion for these arms, shown so a trained-drug cost is visible. CV
macro over the eleven, ±1 sd across folds; then each run against
`df_Z_NODIST_L2` over the 50 scorable (fold, drug) cells (exact Wilcoxon,
Hodges-Lehmann, Holm across the family); then TEST macro over the ten testable
trained drugs with a bootstrap over isolates.
"""),

    code("""
fig = fg.fig_cv(runs)
plt.show() if fig is not None else print("no finished runs yet")
cv = rd.trained_cv_table(runs)
if len(cv):
    c = cv.copy()
    c["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" if r.n else "--"
                        for r in c.itertuples()]
    print(c[["run", "n", "mean_run", "mean_ref", "delta", "HL (95% CI)", "p", "p_holm",
             "note"]].to_string(index=False, float_format="%.4f"))
"""),

    code("""
rd.trained_test_table(runs).style.format(
    {c: "{:.4f}" for c in ("test_trained", "lo", "hi")}
    | {c: "{:+.4f}" for c in ("diff", "diff_lo", "diff_hi")}, na_rep="--")
"""),

    md("""
TRAINED_READOUT
"""),

    md("""
## 5. Which drugs a run cannot tell apart

Sets of drugs whose TEST score columns are identical row for row, read from the
predictions.
"""),

    code("""
for name in rd.finished(runs):
    groups = rd.score_groups(name)
    print(f"{name:16s}", "; ".join(" = ".join(rd.short(d) for d in g) for g in groups) or "--")
"""),

    md("""
GROUPS_READOUT
"""),

    md("""
## 6. Scoring-time probe on the older checkpoints

The ten one-at-a-time held-out runs (`df_H_*_A3_L2`, eleven drugs): each
held-out drug's labels scored with every drug's vector, and the floor with all
three blocks knocked out at scoring time. Point AUCs on TEST; `probe.csv`
carries no resamples, so there are no intervals here.
"""),

    code("""
P = rd.probe()
if len(P):
    print(rd.exchange_summary(P).assign(drug=lambda d: d.drug.map(rd.short))
          .drop(columns=["run", "n_vectors"]).to_string(index=False, float_format="%.3f"))
    fig = fg.fig_exchange(P)
    plt.show()
else:
    print("results/probe/probe.csv is missing")
"""),

    code("""
if len(P):
    print(rd.knockout_table(P).to_string(float_format="%.3f"))
new = rd.probe("probe_new")
print("\\nprobe-new (this folder's own runs):",
      f"{new.run.nunique()} runs" if len(new) else "not run")
"""),

    md("""
PROBE_READOUT
"""),

    md("""
## Caveats

CAVEATS
"""),
]


def main():
    text = json.loads((HERE / "readout_text.json").read_text())
    cells = []
    for c in CELLS:
        if c["cell_type"] == "markdown":
            src = "".join(c["source"])
            for key, val in text.items():
                src = src.replace(key, val.strip("\n"))
            c = md(src)
        cells.append(c)
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "results.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
