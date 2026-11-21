"""Write experiments/abstract_models/results.ipynb.

    python experiments/abstract_models/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        experiments/abstract_models/results.ipynb

The notebook is re-runnable: every number and every status is read from
`results/` and from `squeue` at run time, never hard-coded, so re-executing it
as jobs land updates the tables.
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
# Abstract models: do the drug fields do any work?

Three designs that share no architecture, asking whether the drug can change
how genotype features are extracted rather than how a fixed summary is read
out. `effectfield` makes the drug generate a per-site scorer's weights,
`graph` puts the drug in a message-passing graph, `metric` fits 145 numbers
and retrieves. Design note: `models/abstract/README.md`.

The decisive comparison is each model against **its own shuffled drug
fields**, not against each other. DrugFusion fails that comparison — I-SHUF
0.9135 against A2's 0.9136 — which is what says its drug features are being
read as an identifier.

Status is read from `results/` and `squeue` when this runs.
"""),

    code("""
import json
import subprocess
import sys
import json
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import paper_style as ps
from experiments.abstract_models import readout as rd

ps.apply()
INK, MUTED, GRID = ps.NEUTRAL["ink"], ps.NEUTRAL["muted"], ps.NEUTRAL["grid"]
COPPER = ps.MODEL["locusfusion"]
# One colour, one meaning, as everywhere else in the paper: ink = the drug's
# real fields, grey = the same model with the fields shuffled across drugs,
# copper = LocusFusion v5_fixed, which is a model and not a condition. The
# three models are told apart by position, not by hue.
COND = {"real": INK, "shuffled": MUTED}

RES = ROOT / "experiments" / "abstract_models" / "results"
runs = rd.load_runs(RES)
print(f"{len(runs)} finished run(s) in {RES.relative_to(ROOT)}")
"""),

    md("""
## What has run

Anything queued or running appears below with no AUC; the tables refresh on
re-execution.
"""),

    code("""
def queued():
    try:
        out = subprocess.run(["squeue", "-u", __import__("getpass").getuser(),
                              "-h", "-o", "%j|%T|%M"], capture_output=True,
                             text=True, timeout=20).stdout
    except Exception:
        return pd.DataFrame(columns=["job", "state", "time"])
    rows = [l.split("|") for l in out.strip().split("\\n") if l.strip()]
    df = pd.DataFrame(rows, columns=["job", "state", "time"]) if rows else \\
        pd.DataFrame(columns=["job", "state", "time"])
    return df[df.job.str.startswith(("ab_", "abc_", "abs_"))]

Q = queued()
if len(Q):
    print("in the queue:")
    print(Q.to_string(index=False))

cols = ["run", "model", "shuffled", "folds", "n_params", "cv_auc", "test_auc", "hours"]
(runs[cols].sort_values(["model", "shuffled"]).style
 .format({"cv_auc": "{:.4f}", "test_auc": "{:.4f}", "hours": "{:.2f}",
          "n_params": "{:,.0f}"}, na_rep="--")
 if len(runs) else print("no finished runs yet"))
"""),

    md("""
## The gate: each model against its own shuffled fields

Cells are (drug, fold) pairs, so a full comparison is 11 drugs x 5 folds = 55.
Pairing on folds alone gives 5, and an exact Wilcoxon on 5 pairs cannot return
p < 0.0625 however large the effect. `paired()` refuses to join folds whose
`val_ids_sha1` differ.

A model passes if it beats its own shuffled control by more than the ~0.002
run-to-run drift, with the Hodges-Lehmann interval clear of zero.
"""),

    code("""
gate = rd.gate_table(runs, RES)
if len(gate):
    g = gate.copy()
    g["HL (95% CI)"] = [f"{r.hl:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for r in g.itertuples()]
    print(g[["model", "real", "shuffled", "delta", "n", "HL (95% CI)", "p", "p_holm"]]
          .to_string(index=False,
                     formatters={"real": "{:.4f}".format, "shuffled": "{:.4f}".format,
                                 "delta": "{:+.4f}".format, "p": "{:.2g}".format,
                                 "p_holm": "{:.2g}".format}))
else:
    print("needs both a real run and its shuffled control for at least one model")
"""),

    md("""
The same comparison for DrugFusion, on the same split and the same folds, for
reference rather than as a target.
"""),

    code("""
DF = ROOT / "outputs" / "results" / "drugfusion"
ref = {}
for name, run in [("DrugFusion A3", "df_I_A3_L2"), ("DrugFusion A2", "df_I_A2_L2"),
                  ("DrugFusion I-SHUF", "df_I_SHUF_A2_L2"), ("DrugFusion A0 one-hot",
                                                             "df_I_A0_L2")]:
    p = DF / run / "MULTIDRUG.json"
    if p.exists():
        ref[name] = json.loads(p.read_text())["cv_auc_mean"]
for k, v in ref.items():
    print(f"  {k:22s} {v:.4f}")

a2, sh = DF / "df_I_A2_L2" / "MULTIDRUG.json", DF / "df_I_SHUF_A2_L2" / "MULTIDRUG.json"
if a2.exists() and sh.exists():
    m = rd.paired(a2, sh)
    st = rd.wilcoxon_hl(m.auc_a - m.auc_b)
    print(f"\\n  DrugFusion A2 vs its shuffle: HL {st['hl']:+.4f} "
          f"[{st['lo']:+.4f}, {st['hi']:+.4f}], p = {st['p']:.2g}, n = {st['n']}")
"""),

    code("""
if len(gate):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    models = list(gate.model)
    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, gate.real, w, color=COND["real"], label="drug fields")
    ax.bar(x + w / 2, gate.shuffled, w, color=COND["shuffled"],
           label="fields shuffled across drugs")
    if "DrugFusion A3" in ref:
        ax.axhline(ref["DrugFusion A3"], color=COPPER, lw=1.2, ls="--")
        ax.text(len(models) - 0.45, ref["DrugFusion A3"], f" DrugFusion A3 {ref['DrugFusion A3']:.4f}",
                va="center", ha="left", fontsize=8, color=COPPER)
    for i, r in enumerate(gate.itertuples()):
        ax.text(i, max(r.real, r.shuffled) + 0.004, f"{r.delta:+.4f}",
                ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, models)
    ax.set_ylabel("CV macro AUC")
    ax.set_title("CV macro AUC by model and drug-field condition, lineage 2")
    lo = min(gate.shuffled.min(), gate.real.min())
    ax.set_ylim(lo - 0.03, max(gate.real.max(), max(ref.values(), default=0)) + 0.02)
    ax.legend(loc="lower right")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
else:
    print("no gate rows to plot yet")
"""),

    md("""
## Per drug

A pooled AUC is dominated by the easy drugs; this is the table that would show
a collapse on one of them.
"""),

    code("""
frames = []
for r in runs.itertuples():
    c = rd.cells(r.path)
    c["run"], c["model"] = r.run, r.model
    c["condition"] = "shuffled" if r.shuffled else "real"
    frames.append(c)
cells = pd.concat(frames) if frames else pd.DataFrame()

if len(cells):
    from matplotlib.colors import LinearSegmentedColormap
    # ps.ramp returns hex steps dark -> light; reverse so a HIGHER AUC is darker
    CMAP = LinearSegmentedColormap.from_list("copper_ramp", ps.ramp(COPPER, 64)[::-1])
    piv = cells.pivot_table(index="drug", columns=["model", "condition"],
                            values="auc", aggfunc="mean")
    display(piv.style.format("{:.3f}", na_rep="--")
            .background_gradient(cmap=CMAP, axis=None))
else:
    print("no cells yet")
"""),

    md("""
## Co-resistance

Each drug's AUC restricted to isolates susceptible to the other drugs of its
class (non-MDR for a drug with no classmate). DrugFusion read 0.43 for
capreomycin under this restriction — below chance, which is a model reading
aminoglycoside loci rather than capreomycin biology. Reported on every arm,
not only the winner.
"""),

    code("""
if len(cells):
    ctrl = (cells.pivot_table(index="drug", columns=["model", "condition"],
                              values="control_auc", aggfunc="mean"))
    n_r = cells.groupby("drug").control_n_R.mean().round(0).astype("Int64")
    ctrl.insert(0, ("n_R", "restricted"), n_r)
    display(ctrl.style.format("{:.3f}", na_rep="--"))
    thin = n_r[n_r < 10]
    if len(thin):
        print(f"too few resistant isolates to read: {', '.join(thin.index)}")
else:
    print("no cells yet")
"""),

    md("""
## Caveats

- **The gate is the shuffled control, not the leaderboard.** A model that
  beats DrugFusion while tying its own shuffle has learned nothing about drug
  biology; a model that loses to DrugFusion while clearly beating its shuffle
  is the interesting result.
- **~0.002 is noise.** The first CV fold of a process is not bit-reproducible
  in this repo (true of the CNN, LF and GF too), so differences at that scale
  mean nothing.
- **One lineage.** Everything here is held-out lineage 2. Lineages 1 and 3 are
  feasible only for EMB/INH/PZA/RIF/STR, and LEVOFLOXACIN has no feasible test
  cell at all — it trains but is never scored.
- **Co-resistance is mitigated, not solved.** The restricted AUC often rests on
  few resistant isolates; the printed `n_R` says when it cannot be read.
- **`metric` is absent from a CPU run.** It needs a GPU — 145 parameters, but
  ~27 CPU-hours, because being non-parametric means re-reading the whole bank
  every step. Submit it from `models/abstract/submit.sh`.
- **Held-out-drug arms are not here.** They are the setting where drug features
  can do work that an identifier cannot, and none has been run yet.
"""),
]


def main():
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "results.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
