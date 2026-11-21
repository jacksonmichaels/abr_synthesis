"""Write experiments/lean_ablations/results.ipynb.

    python experiments/lean_ablations/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/lean_ablations/results.ipynb

Re-runnable: every number and status is read from `results/` and `squeue` at run
time, so re-executing it as jobs land updates the tables and figures. Do not set
MPLBACKEND=Agg when executing, or the figures are not embedded.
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
# Lean ablations: one change at a time to the canonical DrugFusion

Each arm is `df_Z_LEAN_L2` (A3, no distance channels, shared locus encoder, no
keyed summary norm; 870,401 parameters) plus one change, on the same eleven
drugs, lineage-2 split and protocol. Three families: the per-locus **codebook**,
the **lean stack** below 615k parameters, and a locus-level **genome position**
after the FiLM. Arms and decision rules fixed before running: `README.md`.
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

from experiments.lean_ablations import figures as fg
from experiments.lean_ablations import readout as rd

pd.set_option("display.width", 220)
runs = rd.load_runs()
print(f"{(runs.run != 'canonical').sum()} of {len(rd.RUNS)} arms finished "
      "(la_genomepos_shuf_L2 is the optional control)")
"""),

    md("""
## 1. What has run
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
    return df[df.name.str.startswith(("la_", "canary_"))]

Q = queued()
print(Q.to_string(index=False) if len(Q) else "nothing of this experiment in the queue")

cols = ["run", "family", "change", "n_params", "d_params", "folds", "cv_auc", "cv_std",
        "test_auc", "epoch_s", "hours"]
runs[cols].style.format({"cv_auc": "{:.4f}", "cv_std": "{:.4f}", "test_auc": "{:.4f}",
                         "hours": "{:.2f}", "epoch_s": "{:.1f}", "n_params": "{:,.0f}",
                         "d_params": "{:+,.0f}"}, na_rep="--")
"""),

    md("""
## 2. Cross-validation

CV macro AUC over all eleven trained drugs, error bars ±1 sd across the five
folds.
"""),

    code("""
fig = fg.fig_cv(runs)
plt.show() if fig is not None else print("no finished runs yet")
"""),

    md("""
Each arm against the canonical model, paired over the 50 (fold, drug) cells
(LEVOFLOXACIN has no feasible cell and is left out, so `mean_run` is not the
macro above). Holm is within the family. A row with n = 0 means the validation
sets differ and the runs are not paired.
"""),

    code("""
cmp = rd.compare_table(runs)
if len(cmp):
    c = cmp.copy()
    c["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" if r.n else "--"
                        for r in c.itertuples()]
    print(c[["family", "run", "reference", "n", "mean_run", "mean_ref", "delta",
             "HL (95% CI)", "wins", "p", "p_holm", "d_params", "note"]]
          .to_string(index=False, float_format="%.4f"))
else:
    print("no comparison has both of its runs yet")
"""),

    code("""
fig = fg.fig_delta(cmp)
plt.show() if fig is not None else print("no comparison has both of its runs yet")
"""),

    code("""
fig = fg.fig_per_drug(runs)
plt.show() if fig is not None else print("no finished arms yet")
"""),

    md("""
## 3. Held-out lineage (TEST)

Macro TEST AUC over the testable drugs, 95% bootstrap over the held-out
isolates. `diff` is the paired difference to the canonical model on the same
resampled isolates. TEST is one model per run (its best CV fold), so it is read
next to the CV comparison, not instead of it.
"""),

    code("""
fig = fg.fig_test(runs)
plt.show() if fig is not None else print("no test predictions yet")
rd.test_table(runs).style.format({c: "{:.4f}" for c in ("test", "lo", "hi")}
                                 | {c: "{:+.4f}" for c in ("diff", "diff_lo", "diff_hi")},
                                 na_rep="--")
"""),

    md("""
## 4. Size

CV macro AUC against parameter count, error bars ±1 sd across folds.
"""),

    code("""
fig = fg.fig_params(runs)
plt.show() if fig is not None else print("needs the canonical model and one arm")
"""),

    md("""
## Caveats

- At 19 fixed loci the genome-position features have rank 19, so the arm can
  express any per-locus vector: it is a post-FiLM locus bias with a
  position-shaped starting geometry. Only `la_genomepos` against
  `la_genomepos_shuf` says anything about position itself.
- A tie is not equivalence. The rule here is the repo's: no significant loss
  after Holm within the family, read together with the HL interval.
- Training is not bit-reproducible in the first fold of a process (~0.002 CV
  drift between identical runs), which is the scale of several of these
  differences.
- LEVOFLOXACIN trains but has no feasible lineage-2 cell: in the macro CV, out
  of every paired comparison.
- One lineage, eleven trained drugs. Nothing here tests held-out drugs or the
  shuffled-feature control.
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
