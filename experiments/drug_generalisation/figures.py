"""The figures of experiments/drug_generalisation, drawn from readout.py.

    python experiments/drug_generalisation/figures.py     # writes figures/*.png, *.pdf

One colour = one meaning: copper = a judged DrugFusion run scored with the
held-out drug's own vector; grey = a reference (the shuffled and drug-blind
runs, and the nearest-trained-drug substitute). Error bars: TEST = 95%
bootstrap over the held-out-lineage isolates labelled for the drug; CV = +/- 1
sd across the five folds. The two never share an axis.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.drug_generalisation import readout as rd                 # noqa: E402

N = ps.NEUTRAL
ARM = ps.MODEL["locusfusion"]
FIGS = HERE / "figures"
REF_MARK = {"substitute": ("o", "nearest trained drug's vector"),
            "shuffled": ("s", "shuffled-feature run"),
            "blind": ("^", "drug-blind run")}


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


def _grid(ax):
    ax.grid(axis="y", color=N["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _err(ax, x, y, lo, hi, color, marker="o", filled=True, **kw):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=marker, color=color, ecolor=color,
                markerfacecolor=color if filled else "#ffffff", markersize=5,
                elinewidth=1.1, capsize=2.5, **kw)


def _drug_panels(gate):
    drugs = list(dict.fromkeys(gate.drug))
    ncol = 3
    nrow = int(np.ceil(len(drugs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.3 * nrow), squeeze=False)
    for ax in axes.ravel()[len(drugs):]:
        ax.set_visible(False)
    return fig, axes.ravel(), drugs


def _panel_title(g):
    r = g.iloc[0]
    return f"{rd.short(r.drug)}  (n = {r.n}, {r.n_R} resistant)"


def fig_gate_auc(gate):
    """Per never-trained drug: TEST AUC of every run with the drug's own vector,
    and of the same model with its nearest trained drug's vector substituted."""
    if not len(gate):
        return None
    setup()
    fig, axes, drugs = _drug_panels(gate)
    for ax, drug in zip(axes, drugs):
        g = gate[gate.drug == drug].reset_index(drop=True)
        for i, r in g.iterrows():
            c = N["muted"] if r.role == "reference" else ARM
            _err(ax, i - 0.13, r.own, r.own_lo, r.own_hi, c)
            if r.substitute_auc == r.substitute_auc:
                _err(ax, i + 0.13, r.substitute_auc, r.substitute_lo, r.substitute_hi,
                     N["muted"], filled=False)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.label, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(_panel_title(g))
        ax.set_ylabel("TEST AUC")
        _grid(ax)
    h = [plt.Line2D([], [], marker="o", ls="", color=ARM, label="own vector"),
         plt.Line2D([], [], marker="o", ls="", color=N["muted"],
                    label="own vector, reference run"),
         plt.Line2D([], [], marker="o", ls="", color=N["muted"], markerfacecolor="#ffffff",
                    label="nearest trained drug's vector")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Never-trained drugs: TEST AUC by run and drug vector", fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig_gate_auc")


def fig_gate_diff(gate):
    """Per never-trained drug and judged run: the three paired differences of
    the gate (own vector minus each reference), 95% paired bootstrap."""
    g0 = gate[gate.role != "reference"] if len(gate) else gate
    if not len(g0):
        return None
    setup()
    fig, axes, drugs = _drug_panels(g0)
    off = {"substitute": -0.22, "shuffled": 0.0, "blind": 0.22}
    shade = {"substitute": ARM, "shuffled": ps.ramp(ARM, 3)[1], "blind": N["ink2"]}
    for ax, drug in zip(axes, drugs):
        g = g0[g0.drug == drug].reset_index(drop=True)
        ax.axhline(0, color=N["axis"], linewidth=0.9)
        for i, r in g.iterrows():
            for ref, (mk, _) in REF_MARK.items():
                d = r[f"d_{ref}"]
                if d == d:
                    _err(ax, i + off[ref], d, r[f"d_{ref}_lo"], r[f"d_{ref}_hi"],
                         shade[ref], marker=mk)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.label, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(_panel_title(g))
        ax.set_ylabel("TEST AUC difference")
        _grid(ax)
    h = [plt.Line2D([], [], marker=mk, ls="", color=shade[ref], label=f"own vector − {lab}")
         for ref, (mk, lab) in REF_MARK.items()]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Never-trained drugs: own vector against the three gate references",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig_gate_diff")


def fig_cv(runs):
    """CV macro AUC over the eleven trained drugs, +/- 1 sd across folds."""
    r = runs.dropna(subset=["cv_trained"]).reset_index(drop=True)
    if not len(r):
        return None
    setup()
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(r), 3.6))
    for i, row in r.iterrows():
        c = N["muted"] if row.role == "reference" else ARM
        _err(ax, i, row.cv_trained, row.cv_trained - row.cv_sd, row.cv_trained + row.cv_sd, c)
        ax.annotate(f"{row.cv_trained:.4f}", (i, row.cv_trained + row.cv_sd), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7.5, color=N["ink"])
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels(r.label, rotation=30, ha="right")
    ax.set_ylabel("CV macro AUC, eleven trained drugs")
    ax.set_title("Trained drugs: cross-validation by run")
    ax.margins(x=0.06, y=0.2)
    _grid(ax)
    return save(fig, "fig_cv_trained")


def fig_exchange(P):
    """Exchange matrix of the one-at-a-time held-out checkpoints: each row is a
    held-out drug's labels, each column the drug vector used to score them."""
    if not len(P):
        return None
    M = rd.exchange_matrix(P)
    if not len(M):
        return None
    setup()
    M = M.loc[:, [c for c in rd.ELEVEN if c in M.columns]]
    M = M.loc[[d for d in rd.ELEVEN if d in M.index]]
    fig, ax = plt.subplots(figsize=(0.62 * M.shape[1] + 2.2, 0.5 * M.shape[0] + 1.6))
    im = ax.imshow(M.values, cmap=ps.diverging_cmap(), vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            own = M.index[i] == M.columns[j]
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color=N["ink"], fontweight="bold" if own else "normal")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([rd.short(c) for c in M.columns])
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([rd.short(d) for d in M.index])
    ax.set_xlabel("drug vector used for scoring")
    ax.set_ylabel("held-out drug (labels)")
    ax.set_title("Exchange matrix, one-at-a-time held-out runs: TEST AUC")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="TEST AUC")
    return save(fig, "fig_exchange")


def main():
    runs = rd.load_runs()
    gate = rd.gate_table(runs)
    for f in (fig_gate_auc(gate), fig_gate_diff(gate), fig_cv(runs), fig_exchange(rd.probe())):
        if f is not None:
            plt.close(f)
    print(f"figures in {FIGS}")


if __name__ == "__main__":
    main()
