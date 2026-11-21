"""Write experiments/capacity/results.ipynb.

    python experiments/capacity/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/capacity/results.ipynb

Re-runnable: every number and status is read from `results/` and `squeue` at run
time. Do not set MPLBACKEND=Agg when executing, or the figures are not embedded.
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
# Capacity: where could the lean DrugFusion model use more parameters?

Six arms, each one widening or deepening of the canonical model
(`df_Z_LEAN_L2`, 870,401 parameters) with no new input and no new module. Same
eleven drugs, lineage-2 split and protocol, so cells pair. Arms and the decision
rule fixed before running: `README.md`.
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

from experiments.capacity import figures as fg
from experiments.capacity import param_table as pt
from experiments.capacity import readout as rd

pd.set_option("display.width", 220)
runs = rd.load_runs()
print(f"{len(runs) - 1} of {len(rd.ARMS)} arms finished")
"""),

    md("""
## 1. Where the parameters are

Trainable parameters per module group, built on CPU from the canonical
checkpoint's config with one knob changed per arm.
"""),

    code("""
PT = pt.table()
fg.fig_params(PT); plt.show()
PT.style.format("{:,}")
"""),

    md("""
The two transformer stages are 61% of the lean model and the drug tower 20%;
the token input, where the 49 channels enter, is under 2%.
"""),

    md("""
## 2. What was known before these runs

Finished eleven-drug runs that differ from their reference only by having less
capacity somewhere. Paired over 50 (drug, fold) cells; `d_test` is a single
difference of macro TEST AUC with no interval.
"""),

    code("""
rd.prior_table().style.format({"d_params": "{:+,.0f}", "delta": "{:+.4f}", "hl": "{:+.4f}",
                               "lo": "{:+.4f}", "hi": "{:+.4f}", "p": "{:.3g}",
                               "d_test": "{:+.4f}"})
"""),

    md("""
Only the drug tower has ever cost anything to shrink. Removing the whole
across-locus stage (−264,960) ties on CV. The lean model's validation AUC peaks
at epochs 34-62 while training loss is still falling, so it is not short of
capacity to fit the training set.
"""),

    md("""
## 3. What has run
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
    return df[df.name.str.startswith("cap_")]

Q = queued()
print(Q.to_string(index=False) if len(Q) else "nothing of this experiment in the queue")

cols = ["run", "label", "n_params", "folds", "cv_auc", "cv_std", "test_auc", "best_epochs",
        "val_drop", "epoch_s", "hours"]
runs[cols].style.format({"cv_auc": "{:.4f}", "cv_std": "{:.4f}", "test_auc": "{:.4f}",
                         "val_drop": "{:.4f}", "epoch_s": "{:,.1f}", "hours": "{:.2f}",
                         "n_params": "{:,.0f}"}, na_rep="--")
"""),

    md("""
## 4. CV

CV macro AUC over all eleven drugs against parameter count, ±1 sd across folds.
"""),

    code("""
fig = fg.fig_cv(runs)
plt.show() if fig is not None else print("no finished runs yet")
"""),

    md("""
Each arm against the lean model, paired over (drug, fold) cells with
LEVOFLOXACIN left out; Holm over the rows of the table.
"""),

    code("""
cmp = rd.compare_table(runs)
if len(cmp):
    fg.fig_delta(cmp); plt.show()
    c = cmp.copy()
    c["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" if r.n else "--"
                        for r in c.itertuples()]
    print(c[["label", "d_params", "n", "mean_run", "mean_ref", "delta", "HL (95% CI)",
             "wins", "p", "p_holm", "note"]].to_string(index=False, float_format="%.4f"))
else:
    print("no arm has finished yet")
"""),

    code("""
fig = fg.fig_per_drug(runs)
plt.show() if fig is not None else print("no arm has finished yet")
"""),

    md("""
## 5. TEST

Macro TEST AUC over the ten drugs with a lineage-2 test cell, 95% bootstrap over
test isolates. `d_test` is arm − lean on the same resampled isolates.
"""),

    code("""
T = rd.test_table(runs)
fig = fg.fig_test(T)
plt.show() if fig is not None else None
T.style.format({c: "{:+.4f}" if c.startswith("d_") else "{:.4f}"
                for c in T.columns if c not in ("run", "n_test")}, na_rep="--")
"""),

    md("""
## Caveats

- One seed and one held-out lineage. Identical runs drift by about 0.002 CV in
  the first fold of a process, so a paired delta of that size is not a finding.
- TEST is the best fold's model on one test set; the CV table is the test of
  record, TEST the check that a CV gain is not validation-set selection.
- The macro TEST here is over ten drugs; each run's own `test_macro_auc`
  includes LEVOFLOXACIN and is higher.
- `d_model 256` changes every module at once and is not a single-module arm.
- Learning rate, dropout and patience are the lean model's; a larger model may
  want different ones, and none were tuned.
- Not run: a deeper drug tower (no flag), weight decay or dropout as the
  alternative reading of the over-fitting signal, held-out drugs.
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
