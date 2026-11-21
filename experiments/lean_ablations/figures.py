"""The figures of experiments/lean_ablations, drawn from results/ and readout.py.

    python experiments/lean_ablations/figures.py      # writes figures/*.png, *.pdf

One colour = one meaning: copper = a DrugFusion arm (the LocusFusion tower),
grey = the canonical model the arm is a change to. Families are told apart by
position. Error bars: CV = +/- 1 sd across folds; TEST = 95% bootstrap over the
held-out isolates. The two are separate figures and never share an axis.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.lean_ablations import readout as rd                      # noqa: E402

N = ps.NEUTRAL
ARM = ps.MODEL["locusfusion"]
FIGS = HERE / "figures"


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


def _positions(frame):
    """x per row, with a gap between families."""
    x, xs, last = 0.0, [], None
    for fam in frame.family:
        if last is not None and fam != last:
            x += 0.6
        xs.append(x)
        x += 1.0
        last = fam
    return np.asarray(xs)


def _points(ax, frame, y, lo, hi, ylabel):
    x = _positions(frame)
    colors = [N["muted"] if r == "canonical" else ARM for r in frame.run]
    for xi, yi, l, h, c in zip(x, frame[y], lo, hi, colors):
        if l == l and h == h:
            ax.errorbar(xi, yi, yerr=[[yi - l], [h - yi]], fmt="none", ecolor=c,
                        elinewidth=1.2, capsize=3)
        ax.plot(xi, yi, "o", color=c, markersize=6)
        ax.annotate(f"{yi:.4f}", (xi, h if h == h else yi), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7.5, color=N["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels(frame.label, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=N["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.06, y=0.18)


def fig_cv(runs):
    """CV macro AUC per run, +/- 1 sd across folds."""
    r = runs.dropna(subset=["cv_auc"])
    if not len(r):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(r), 3.6))
    sd = r.cv_std.fillna(0.0)
    _points(ax, r, "cv_auc", r.cv_auc - sd, r.cv_auc + sd, "CV macro AUC (11 drugs)")
    ax.set_title("Lean ablations: CV macro AUC by arm, lineage 2")
    return save(fig, "fig_cv")


def fig_test(runs, n_boot=1000):
    """TEST macro AUC per run, 95% bootstrap over held-out isolates."""
    t = rd.test_table(runs, n_boot=n_boot)
    if not len(t):
        return None
    t = t.merge(runs[["run", "family"]], on="run")
    setup()
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(t), 3.6))
    _points(ax, t, "test", t.lo, t.hi, "TEST macro AUC (testable drugs)")
    ax.set_title("Lean ablations: TEST macro AUC by arm, lineage 2")
    return save(fig, "fig_test")


def fig_delta(cmp):
    """Hodges-Lehmann paired difference to the reference, with its 95% CI."""
    c = cmp[(cmp.n > 0)].reset_index(drop=True)
    if not len(c):
        return None
    setup()
    labels = [rd.RUNS.get(r.run, ("", r.run))[1]
              + ("" if r.reference == "canonical" else "\nvs shuffled")
              for r in c.itertuples()]
    y = np.arange(len(c))[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 0.9 + 0.42 * len(c)))
    ax.axvline(0, color=N["axis"], linewidth=1.0)
    ax.errorbar(c.hl, y, xerr=[c.hl - c.lo, c.hi - c.hl], fmt="o", color=ARM,
                ecolor=ARM, elinewidth=1.2, capsize=3, markersize=5)
    for yi, r in zip(y, c.itertuples()):
        star = "*" if r.p_holm == r.p_holm and r.p_holm < 0.05 else ""
        ax.annotate(f"p = {r.p:.3g}{star}", (r.hi, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=N["ink2"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("paired difference in validation AUC (Hodges-Lehmann, 95% CI)")
    ax.grid(axis="x", color=N["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.25)
    ax.set_title("Lean ablations: paired difference to the reference, 50 (fold, drug) cells")
    return save(fig, "fig_delta")


def fig_per_drug(runs, which=None):
    """Per-drug mean difference to the canonical model, +/- 1 sd across folds."""
    path = dict(zip(runs.run, runs.path))
    which = [r for r in (which or rd.RUNS) if r in path]
    if "canonical" not in path or not which:
        return None
    setup()
    ncol = min(3, len(which))
    nrow = int(np.ceil(len(which) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.7 * nrow), sharey=True,
                             squeeze=False)
    for ax, run in zip(axes.ravel(), which):
        g = rd.per_drug_delta(path[run], path["canonical"])
        x = np.arange(len(g))
        ax.axhline(0, color=N["axis"], linewidth=1.0)
        ax.errorbar(x, g.delta, yerr=g.sd, fmt="o", color=ARM, ecolor=ARM,
                    elinewidth=1.0, capsize=2, markersize=4)
        ax.set_xticks(x)
        ax.set_xticklabels([d[:3] for d in g.drug], rotation=90, fontsize=7)
        ax.set_title(rd.RUNS[run][1], fontsize=9)
        ax.grid(axis="y", color=N["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes.ravel()[len(which):]:
        ax.axis("off")
    for row in axes:
        row[0].set_ylabel("validation AUC, arm - canonical")
    fig.suptitle("Lean ablations: per-drug difference to the canonical model", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig_per_drug")


def fig_params(runs):
    """CV macro AUC against parameter count."""
    r = runs.dropna(subset=["cv_auc", "n_params"])
    if len(r) < 2:
        return None
    setup()
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for row in r.itertuples():
        c = N["muted"] if row.run == "canonical" else ARM
        sd = row.cv_std if row.cv_std == row.cv_std else 0.0
        ax.errorbar(row.n_params / 1e3, row.cv_auc, yerr=sd, fmt="o", color=c, ecolor=c,
                    elinewidth=1.0, capsize=2, markersize=5)
        ax.annotate(row.label, (row.n_params / 1e3, row.cv_auc), xytext=(5, 4),
                    textcoords="offset points", fontsize=7, color=N["ink2"])
    ax.set_xlabel("parameters (thousands)")
    ax.set_ylabel("CV macro AUC (11 drugs)")
    ax.grid(color=N["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.12, y=0.15)
    ax.set_title("Lean ablations: CV macro AUC vs parameter count")
    return save(fig, "fig_params")


if __name__ == "__main__":
    runs = rd.load_runs()
    cmp = rd.compare_table(runs)
    for f in (fig_cv(runs), fig_test(runs), fig_delta(cmp), fig_per_drug(runs),
              fig_params(runs)):
        if f is not None:
            plt.close(f)
    print(f"figures in {FIGS}")
