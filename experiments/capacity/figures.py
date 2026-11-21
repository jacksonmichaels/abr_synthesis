"""The figures of experiments/capacity, drawn from results/ and readout.py.

    python experiments/capacity/figures.py      # writes figures/*.png, *.pdf

Error bars: CV = +/- 1 sd across folds; TEST = 95% bootstrap over test isolates.
The two never share an axis. The paired differences carry the Hodges-Lehmann
95% CI over (drug, fold) cells.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.capacity import readout as rd                            # noqa: E402

N = ps.NEUTRAL
MODEL = ps.MODEL["locusfusion"]
FIGS = HERE / "figures"
ABBR = {"ISONIAZID": "INH", "RIFAMPICIN": "RIF", "ETHAMBUTOL": "EMB", "PYRAZINAMIDE": "PZA",
        "STREPTOMYCIN": "STR", "KANAMYCIN": "KAN", "AMIKACIN": "AMK", "CAPREOMYCIN": "CAP",
        "LEVOFLOXACIN": "LEV", "MOXIFLOXACIN": "MXF", "ETHIONAMIDE": "ETO"}


def setup():
    ps.apply()
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "pdf.fonttype": 42,
                         "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{stem}.{ext}", bbox_inches="tight", facecolor="#ffffff")
    return fig


def fig_params(table):
    """Stacked parameter count per module group, canonical model and each arm."""
    setup()
    t = table.drop(index="TOTAL")
    cols = list(t.columns)
    labels = ["lean"] + [rd.ARMS[c][0] for c in cols[1:]]
    shades = ps.ramp(MODEL, len(t))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    left = np.zeros(len(cols))
    for (group, row), c in zip(t.iterrows(), shades):
        ax.barh(range(len(cols)), row.values / 1e6, left=left, color=c,
                edgecolor="#ffffff", linewidth=0.6, label=group.split(":")[0].split(" (")[0])
        left += row.values / 1e6
    for i, v in enumerate(left):
        ax.text(v + 0.03, i, f"{v * 1e6:,.0f}", va="center", fontsize=8, color=N["ink2"])
    ax.set_yticks(range(len(cols)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.18)
    ax.set_xlabel("trainable parameters (millions)")
    ax.set_title("DrugFusion A3 lean: parameters by module, per capacity arm")
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return save(fig, "fig_params")


def fig_cv(runs):
    """CV macro AUC against parameter count, +/- 1 sd across folds."""
    r = runs[runs.folds >= 2]
    if not len(r):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for row in r.itertuples():
        ref = row.run == "canonical"
        ax.errorbar(row.n_params / 1e6, row.cv_auc, yerr=row.cv_std,
                    fmt="s" if ref else "o", color=N["ink2"] if ref else MODEL,
                    markersize=6, capsize=3, linewidth=1.1)
        ax.annotate(row.label, (row.n_params / 1e6, row.cv_auc), xytext=(6, 4),
                    textcoords="offset points", fontsize=7.5, color=N["ink2"])
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (millions, log scale)")
    ax.set_ylabel("CV macro AUC (11 drugs)")
    ax.set_title("CV macro AUC by parameter count, lineage 2")
    return save(fig, "fig_cv")


def fig_delta(cmp):
    """Arm - canonical over the paired (drug, fold) cells: HL estimate, 95% CI."""
    c = cmp[cmp.n > 0]
    if not len(c):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.errorbar(c.hl, y, xerr=[c.hl - c.lo, c.hi - c.hl], fmt="o", color=MODEL,
                capsize=3, markersize=6, linewidth=1.1)
    ax.axvline(0, color=N["axis"], linewidth=1)
    ax.set_yticks(y, [f"{l}  ({d:+,.0f})" for l, d in zip(c.label, c.d_params)])
    ax.set_ylim(len(c) - 0.5, -0.5)
    for yi, row in zip(y, c.itertuples()):
        ax.annotate(f"p = {row.p:.3g}, Holm {row.p_holm:.3g}, n = {row.n}",
                    (1.02, yi), xycoords=("axes fraction", "data"), fontsize=7.5,
                    color=N["ink2"], va="center", annotation_clip=False)
    ax.set_xlabel("validation AUC, arm − lean (Hodges-Lehmann, 95% CI)")
    ax.set_title("Paired difference to the lean model, by capacity arm")
    return save(fig, "fig_delta")


def fig_per_drug(runs):
    """Per drug: arm - canonical validation AUC, +/- 1 sd across folds."""
    path = dict(zip(runs.run, runs.path))
    arms = [a for a in rd.ARMS if a in path]
    if not arms or "canonical" not in path:
        return None
    setup()
    shades = ps.ramp(MODEL, max(len(arms), 2), light=0.72)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    w = 0.8 / len(arms)
    for k, a in enumerate(arms):
        g = rd.per_drug_delta(path[a], path["canonical"])
        x = np.arange(len(g)) - 0.4 + w * (k + 0.5)
        ax.errorbar(x, g.delta, yerr=g.sd, fmt="o", color=shades[k], markersize=4,
                    capsize=2, linewidth=0.9, label=rd.ARMS[a][0])
    ax.axhline(0, color=N["axis"], linewidth=1)
    ax.set_xticks(np.arange(len(g)), [ABBR.get(d, d[:3]) for d in g.drug])
    ax.set_ylabel("validation AUC, arm − lean")
    ax.set_title("Per-drug difference to the lean model, by capacity arm")
    ax.legend(frameon=False, fontsize=7.5, ncol=3)
    return save(fig, "fig_per_drug")


def fig_test(test):
    """Macro TEST AUC per run, 95% bootstrap over test isolates."""
    if not len(test):
        return None
    setup()
    lab = {"canonical": "lean (canonical)", **{k: v[0] for k, v in rd.ARMS.items()}}
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(test) + 1.4))
    y = np.arange(len(test))
    ax.errorbar(test.test_auc, y, xerr=[test.test_auc - test.lo, test.hi - test.test_auc],
                fmt="o", color=MODEL, capsize=3, markersize=6, linewidth=1.1)
    ax.set_yticks(y, [lab.get(r, r) for r in test.run])
    ax.invert_yaxis()
    ax.set_xlabel("TEST macro AUC, 10 drugs (95% bootstrap CI over isolates)")
    ax.set_title("TEST macro AUC by capacity arm, lineage 2 held out")
    return save(fig, "fig_test")


if __name__ == "__main__":
    from experiments.capacity import param_table as pt
    runs = rd.load_runs()
    fig_params(pt.table())
    fig_cv(runs)
    fig_delta(rd.compare_table(runs))
    fig_per_drug(runs)
    fig_test(rd.test_table(runs))
    print(f"wrote {FIGS}")
