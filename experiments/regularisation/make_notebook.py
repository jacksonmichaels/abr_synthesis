"""Write experiments/regularisation/results.ipynb.

    python experiments/regularisation/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/regularisation/results.ipynb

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
# Regularisation: does the lean model's over-fitting cost it AUC?

Seven arms, each the canonical model (`df_Z_LEAN_L2`) with one regulariser
changed — tower dropout, drug-tower dropout, weight decay — plus one combined
arm. Same eleven drugs, lineage-2 split and protocol, so cells pair. Arms and
the decision rule fixed before running: `README.md`.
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

from experiments.regularisation import figures as fg
from experiments.regularisation import readout as rd

pd.set_option("display.width", 220)
runs = rd.load_runs()
print(f"{len(runs) - 1} of {len(rd.ARMS)} arms finished")
"""),

    md("""
## 1. What has run

`dropout`, `drug_dropout` and `weight_decay` are read back from each run's own
JSON; the check below compares them with what the arm is meant to be.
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
    return df[df.name.str.startswith("reg_")]

Q = queued()
print(Q.to_string(index=False) if len(Q) else "nothing of this experiment in the queue")

bad = rd.check_knobs(runs)
print("recorded knobs match the arms" if not len(bad) else bad.to_string(index=False))

cols = ["run", "label", "dropout", "drug_dropout", "weight_decay", "folds", "cv_auc",
        "cv_std", "test_auc", "best_epochs", "epochs", "hours"]
runs[cols].style.format({"cv_auc": "{:.4f}", "cv_std": "{:.4f}", "test_auc": "{:.4f}",
                         "hours": "{:.2f}"}, na_rep="--")
"""),

    md("""
## 2. Training curves

Training loss and validation macro AUC by epoch, one line per fold, a marker at
each fold's best epoch. The table is the same curves in numbers: `drop` is peak
minus final-epoch validation AUC; `hit_ceiling` counts folds still training at
epoch 300.
"""),

    code("""
fig = fg.fig_curves(runs)
plt.show() if fig is not None else None
S = rd.curve_summary(runs)
fig = fg.fig_drop(S)
plt.show() if fig is not None else None
S.style.format({"best_epoch": "{:.1f}", "epochs": "{:.1f}", "peak": "{:.4f}",
                "final": "{:.4f}", "drop": "{:.4f}", "drop_sd": "{:.4f}",
                "loss_best": "{:.4f}", "loss_final": "{:.4f}"}, na_rep="--")
"""),

    md("""
The lean model peaks at epoch 52 on average and ends 0.013 below its peak, with
training loss falling throughout (0.041 at the best epoch, 0.032 at the last).
A smaller `drop` in an arm is not itself a gain: early stopping already scores
every run at its peak, so the number that counts is `peak`, tested below.
"""),

    md("""
## 3. CV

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
    print(c[["label", "n", "mean_run", "mean_ref", "delta", "HL (95% CI)",
             "wins", "p", "p_holm", "note"]].to_string(index=False, float_format="%.4f"))
else:
    print("no arm has finished yet")
"""),

    code("""
fig = fg.fig_per_drug(runs)
plt.show() if fig is not None else print("no arm has finished yet")
"""),

    md("""
## 4. TEST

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
- Early stopping on validation AUC is itself a regulariser and is on in every
  arm; these arms test what dropout and weight decay add on top of it.
- TEST is the best fold's model on one test set; the CV table is the test of
  record, TEST the check that a CV gain is not validation-set selection.
- The macro TEST here is over ten drugs; each run's own `test_macro_auc`
  includes LEVOFLOXACIN and is higher.
- Dropout reaches the two transformer stages, the pooling attention and the
  drug tower only; the token input, FiLM and the head have no dropout layer.
- Weight decay is applied to every parameter, biases, norms and embeddings
  included. Learning rate and patience are the lean model's and were not tuned.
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
