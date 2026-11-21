"""Figures for the regularisation experiment. Titles name the subject only.

    python -m experiments.regularisation.figures

CV error bars are +/- 1 sd across folds; TEST error bars are a 95% bootstrap
over test isolates. They are never on the same axis.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.capacity.figures import ABBR, setup                      # noqa: E402
from experiments.regularisation import readout as rd                      # noqa: E402

N = ps.NEUTRAL
MODEL = ps.MODEL["locusfusion"]
FIGS = HERE / "figures"


def save(fig, stem):
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{stem}.{ext}", bbox_inches="tight", facecolor="#ffffff")
    return fig


def fig_curves(runs):
    """Training loss and validation AUC by epoch, one column per run, one line
    per fold; a marker at each fold's best epoch."""
    r = runs[runs.folds >= 1]
    if not len(r):
        return None
    setup()
    n = len(r)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n + 0.6, 4.6), sharex=True,
                             sharey="row", squeeze=False)
    for k, row in enumerate(r.itertuples()):
        c = rd.curves(row.path)
        col = N["ink2"] if row.run == "canonical" else MODEL
        for _, g in c.groupby("fold"):
            b = int(np.nanargmax(g.val_auc.to_numpy()))
            axes[0, k].plot(g.epoch, g.train_loss, color=col, linewidth=0.8, alpha=0.75)
            axes[1, k].plot(g.epoch, g.val_auc, color=col, linewidth=0.8, alpha=0.75)
            axes[1, k].plot(g.epoch.iloc[b], g.val_auc.iloc[b], "o", color=col, markersize=3.5)
        axes[0, k].set_title(row.label, fontsize=8.5)
        axes[1, k].set_xlabel("epoch")
    axes[0, 0].set_ylabel("training loss")
    axes[1, 0].set_ylabel("validation macro AUC")
    axes[0, 0].set_yscale("log")
    lo = min(rd.curves(p).query("epoch >= 5").val_auc.min() for p in r.path)
    axes[1, 0].set_ylim(max(lo - 0.005, 0.5), None)
    fig.suptitle("Training loss and validation AUC by epoch, per fold", fontsize=10,
                 fontweight="bold", y=1.0)
    return save(fig, "fig_curves")


def fig_drop(summary):
    """Peak-to-final validation AUC drop per run, +/- 1 sd across folds."""
    s = summary[summary.folds >= 2]
    if not len(s):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(s) + 1.3))
    y = np.arange(len(s))
    ax.errorbar(s["drop"], y, xerr=s.drop_sd, fmt="o", color=MODEL, capsize=3,
                markersize=6, linewidth=1.1)
    ax.axvline(0, color=N["axis"], linewidth=1)
    ax.set_yticks(y, s.label)
    ax.invert_yaxis()
    ax.set_xlabel("validation macro AUC, peak − final epoch (mean ± sd over folds)")
    ax.set_title("Fall of validation AUC after its peak, by arm")
    return save(fig, "fig_drop")


def fig_delta(cmp):
    """Arm - lean over the paired (drug, fold) cells: HL estimate, 95% CI."""
    c = cmp[cmp.n > 0]
    if not len(c):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.errorbar(c.hl, y, xerr=[c.hl - c.lo, c.hi - c.hl], fmt="o", color=MODEL,
                capsize=3, markersize=6, linewidth=1.1)
    ax.axvline(0, color=N["axis"], linewidth=1)
    ax.set_yticks(y, c.label)
    ax.set_ylim(len(c) - 0.5, -0.5)
    for yi, row in zip(y, c.itertuples()):
        ax.annotate(f"p = {row.p:.3g}, Holm {row.p_holm:.3g}, n = {row.n}",
                    (1.02, yi), xycoords=("axes fraction", "data"), fontsize=7.5,
                    color=N["ink2"], va="center", annotation_clip=False)
    ax.set_xlabel("validation AUC, arm − lean (Hodges-Lehmann, 95% CI)")
    ax.set_title("Paired difference to the lean model, by regularisation arm")
    return save(fig, "fig_delta")


def fig_per_drug(runs):
    """Per drug: arm - lean validation AUC, +/- 1 sd across folds."""
    path = dict(zip(runs.run, runs.path))
    arms = [a for a in rd.ARMS if a in path]
    if not arms or "canonical" not in path:
        return None
    setup()
    shades = ps.ramp(MODEL, max(len(arms), 2), light=0.72)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    w = 0.8 / len(arms)
    for k, a in enumerate(arms):
        g = rd.per_drug_delta(path[a], path["canonical"])
        x = np.arange(len(g)) - 0.4 + w * (k + 0.5)
        ax.errorbar(x, g.delta, yerr=g.sd, fmt="o", color=shades[k], markersize=4,
                    capsize=2, linewidth=0.9, label=rd.ARMS[a][0])
    ax.axhline(0, color=N["axis"], linewidth=1)
    ax.set_xticks(np.arange(len(g)), [ABBR.get(d, d[:3]) for d in g.drug])
    ax.set_ylabel("validation AUC, arm − lean")
    ax.set_title("Per-drug difference to the lean model, by regularisation arm")
    ax.legend(frameon=False, fontsize=7.5, ncol=4)
    return save(fig, "fig_per_drug")


def fig_test(test):
    """Macro TEST AUC per run, 95% bootstrap over test isolates."""
    if not len(test):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(test) + 1.4))
    y = np.arange(len(test))
    ax.errorbar(test.test_auc, y, xerr=[test.test_auc - test.lo, test.hi - test.test_auc],
                fmt="o", color=MODEL, capsize=3, markersize=6, linewidth=1.1)
    ax.set_yticks(y, [rd.LABEL.get(r, r) for r in test.run])
    ax.invert_yaxis()
    ax.set_xlabel("TEST macro AUC, 10 drugs (95% bootstrap CI over isolates)")
    ax.set_title("TEST macro AUC by regularisation arm, lineage 2 held out")
    return save(fig, "fig_test")


if __name__ == "__main__":
    runs = rd.load_runs()
    fig_curves(runs)
    fig_drop(rd.curve_summary(runs))
    fig_delta(rd.compare_table(runs))
    fig_per_drug(runs)
    fig_test(rd.test_table(runs))
    print(f"wrote {FIGS}")
