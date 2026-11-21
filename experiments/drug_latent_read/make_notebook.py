"""Write experiments/drug_latent_read/results.ipynb.

    python experiments/drug_latent_read/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/drug_latent_read/results.ipynb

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
# Drug-latent read: DrugFusion without the across-locus stage

DrugFusion's canonical arm (A3) re-runs the across-locus transformer once per
drug. Arm A6 removes that stage: a few queries built from the drug vector read
the locus vectors directly, and a small self-attention layer mixes what they
read. The question is whether that keeps performance, because it is what makes
a whole-genome genotype tower affordable. Design, arms and the decision rules
fixed before running: `README.md`.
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

from experiments.drug_latent_read import figures as fg
from experiments.drug_latent_read import readout as rd

pd.set_option("display.width", 200)
runs = rd.load_runs()
print(f"{len(runs) - 1} finished run(s) in experiments/drug_latent_read/results, "
      "plus the canonical model")
"""),

    md("""
## 1. The design

Both arms share stage 1 (once per isolate) and the drug FiLM. They differ in
what follows: A3 runs self-attention across all L locus vectors for every drug;
A6 lets 8 drug queries read the L vectors and mixes the 8 results.
"""),

    code("""
fg.fig_design(); plt.show()
"""),

    md("""
## 2. What it costs

Attention pairs per isolate and per layer after stage 1, as a function of the
number of locus slots. The LocusFusion tower has 19; the GenomeFusion tower has
each isolate's active loci plus one reference token.
"""),

    code("""
fg.fig_cost(); plt.show()
fg.cost_table().style.format({"L": "{:,.0f}", "A2": "{:,.0f}", "A3": "{:,.0f}",
                              "A6": "{:,.0f}", "A3 / A6": "{:.1f}", "A2 / A6": "{:.1f}"})
"""),

    md("""
At 19 loci the three arms are within a factor of ten and all negligible next to
stage 1. At the mean whole-genome isolate A3 needs about 88 times the pairs of
A6, and A2 about 8 times. These are counts from the token statistics, not
timings; section 5 has the measured seconds per epoch.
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
    return df[df.name.str.startswith("dlr_")]

Q = queued()
print(Q.to_string(index=False) if len(Q) else "nothing of this experiment in the queue")

cols = ["run", "tower", "locus_set", "arm", "n_loci", "n_params", "folds", "complete",
        "cv_auc", "cv_std", "test_auc", "hours"]
runs[cols].style.format({"cv_auc": "{:.4f}", "cv_std": "{:.4f}", "test_auc": "{:.4f}",
                         "hours": "{:.2f}", "n_params": "{:,.0f}", "n_loci": "{:,.0f}"},
                        na_rep="--")
"""),

    md("""
## 4. Performance

CV macro AUC per run, error bars ±1 sd across folds. A single-fold run has no
error bar.
"""),

    code("""
fig = fg.fig_cv(runs)
plt.show() if fig is not None else print("no finished runs yet")
"""),

    md("""
Each arm against the model it is a change to, paired over (drug, fold) cells
with LEVOFLOXACIN left out. A comparison appears once both of its runs have
finished; a row with n = 0 means the two runs' validation sets differ and they
are not paired.
"""),

    code("""
cmp = rd.compare_table(runs)
if len(cmp):
    c = cmp.copy()
    c["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" if r.n else "--"
                        for r in c.itertuples()]
    print(c[["run", "reference", "n", "mean_run", "mean_ref", "delta", "HL (95% CI)",
             "wins", "p", "p_holm", "note"]].to_string(index=False, float_format="%.4f"))
else:
    print("no comparison has both of its runs yet")
"""),

    code("""
fig = fg.fig_per_drug(runs)
plt.show() if fig is not None else print("needs A6 and its reference on at least one tower")
"""),

    md("""
## 5. Measured cost

Wall-clock seconds per epoch (training plus the validation pass), from each
run's own record. The two whole-genome runs are the measurement this experiment
exists for.
"""),

    code("""
fig = fg.fig_epoch_seconds(runs)
plt.show() if fig is not None else print("no finished runs yet")
runs[["run", "tower", "locus_set", "arm", "epochs", "epoch_s", "hours"]].style.format(
    {"epoch_s": "{:,.1f}", "hours": "{:.2f}"}, na_rep="--")
"""),

    code("""
fig = fg.fig_warmup(runs)
plt.show() if fig is not None else print("the whole-genome runs have not finished")
"""),

    md("""
## Caveats

- The whole-genome runs are one fold each: a cost measurement and an anecdote,
  not an AUC estimate. The whole-genome input sits near chance for ~20 epochs.
- A LocusFusion-tower run and a GenomeFusion-tower run differ in more than the
  tower: tokens come from VCFs (57 channels against 49), locus identity is
  predicted from features, batch size is 32 against 128.
- Seconds per epoch depend on the GPU a job landed on; runs on different nodes
  are comparable only roughly.
- LEVOFLOXACIN trains but has no feasible lineage-2 test cell; it is in the
  macro CV and out of every paired comparison.
- Not run here: held-out drugs, the shuffled-feature control, A3 on the whole
  genome.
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
