"""The figures of experiments/confound_mask, drawn from readout.py's frames.

    python experiments/confound_mask/figures.py      # writes figures/*.png, *.pdf

Colour is the model family: copper = the per-drug specialists (LocusFusion and
GenomeFusion, told apart by marker), dusty pink = DrugFusion. Fill is the mask:
filled = unmasked, open = masked. Error bars: CV = +/- 1 sd across folds, TEST =
95% bootstrap over the held-out isolates; the two never share an axis.
Every function returns None when its runs have not landed yet.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402
from matplotlib.lines import Line2D                                       # noqa: E402
from matplotlib.patches import Patch                                      # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.confound_mask import readout as rd                       # noqa: E402

N = ps.NEUTRAL
SPEC = ps.MODEL["locusfusion"]
DF = ps.MODALITY["biophysical"]
FIGS = HERE / "figures"
COLOR = {"LocusFusion": SPEC, "GenomeFusion": SPEC, "DrugFusion": DF}
MARKER = {"lf": "o", "gf19r": "s", "gf_genome": "s", "df": "o",
          "dfg19r_A3": "o", "dfg19r_A6": "^", "dfg_genome_A6": "^"}
LOCUS_TITLE = {"19": "19 loci", "19r": "19r (44 loci)", "genome": "whole genome (6,776 loci)"}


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


def _short(drugs):
    return [rd.SHORT[d] for d in drugs]


def _point(ax, x, y, err, model, masked, **kw):
    c = COLOR[rd.MODELS[model][0]]
    ax.errorbar(x, y, yerr=err, fmt=MARKER[model], color=c, ecolor=c, elinewidth=1.0,
                capsize=2.5, markersize=6.5, markeredgewidth=1.3,
                markerfacecolor="#ffffff" if masked else c, zorder=3, **kw)


def _mask_legend(ax, models, **kw):
    h = [Line2D([], [], marker=MARKER[m], linestyle="", markersize=6.5, markeredgewidth=1.3,
                color=COLOR[rd.MODELS[m][0]], label=rd.MODELS[m][1]) for m in models]
    h += [Line2D([], [], marker="o", linestyle="", markersize=6.5, color=N["ink2"],
                 label="unmasked"),
          Line2D([], [], marker="o", linestyle="", markersize=6.5, markeredgewidth=1.3,
                 color=N["ink2"], markerfacecolor="#ffffff", label="masked")]
    ax.legend(handles=h, **kw)


# ---- 1. what the mask is -----------------------------------------------------------
def fig_mask_19():
    """Drug x locus grid over the 19 loci: readable or hidden."""
    setup()
    from modalities.confound import hidden_matrix
    from modalities.loader import LOCI_19
    H = hidden_matrix(list(rd.DRUGS), LOCI_19)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=N["grid"] if H[i, j] else SPEC,
                                       edgecolor="#ffffff", linewidth=1.5))
    ax.set_xlim(0, H.shape[1])
    ax.set_ylim(H.shape[0], 0)
    ax.set_xticks(np.arange(H.shape[1]) + 0.5, LOCI_19, rotation=60, ha="right",
                  fontstyle="italic")
    ax.set_yticks(np.arange(H.shape[0]) + 0.5, _short(rd.DRUGS))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[Patch(facecolor=SPEC, label="readable by the drug"),
                       Patch(facecolor=N["grid"], label="hidden from the drug")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Confound mask over the 19 loci, by drug", loc="left")
    return save(fig, "fig_mask_19")


def fig_mask_counts(counts):
    """Loci hidden per drug in each locus set, as a share of the set."""
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True)
    x = np.arange(len(counts))
    panels = [("19 loci", 19 - counts["kept of the 19"], 19),
              ("19r", counts["19r total"] - counts["19r kept"], counts["19r total"].iloc[0]),
              ("whole genome", counts["genome hidden"], counts["genome total"].iloc[0])]
    for ax, (title, hidden, total) in zip(axes, panels):
        ax.barh(x, hidden / total * 100, color=N["muted"], height=0.7)
        for xi, h in zip(x, hidden):
            ax.text(h / total * 100, xi, f" {int(h):,}", va="center", fontsize=8,
                    color=N["ink2"])
        ax.set_title(f"{title} (of {int(total):,})", loc="left")
        ax.set_xlabel("loci hidden (% of the set)")
        ax.set_xlim(0, max(float((hidden / total * 100).max()) * 1.25, 1e-6))
    axes[0].set_yticks(x, _short(counts.drug))
    axes[0].invert_yaxis()
    fig.suptitle("Loci hidden by the confound mask, by drug and locus set", x=0.02, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, "fig_mask_counts")


# ---- 2. CV and TEST, masked against unmasked ----------------------------------------
def _by_model(ax, value, models, ylabel):
    """One x slot per model; unmasked and masked side by side. `value(key)` gives
    (y, (lo, hi) or sd) or None."""
    drew, ticks, x = False, [], 0.0
    last = None
    for m in models:
        locus = rd.MODELS[m][2]
        if last is not None and locus != last:
            x += 0.6
        last = locus
        for off, masked in ((-0.16, False), (0.16, True)):
            v = value((m, masked))
            if v is None:
                continue
            _point(ax, x + off, v[0], v[1], m, masked)
            drew = True
        ticks.append((x, rd.MODELS[m][1].replace(" (", "\n(") + f"\n{locus}"))
        x += 1.0
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7.5)
    ax.set_xlim(-0.6, x - 0.4)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)
    return drew


def fig_cv(cells):
    setup()
    fig, ax = plt.subplots(figsize=(10.2, 4.2))

    def value(key):
        fm = rd.fold_macro(cells, *key)
        return (fm.mean(), fm.std(ddof=0) if len(fm) > 1 else None) if len(fm) else None
    if not _by_model(ax, value, list(rd.MODELS), "CV macro AUC (10 drugs, sd across folds)"):
        plt.close(fig)
        return None
    _mask_legend(ax, ["lf", "gf19r", "df", "dfg19r_A6"], loc="upper left",
                 bbox_to_anchor=(1.01, 1.0))
    ax.set_title("CV macro AUC by model and locus set, unmasked and masked", loc="left")
    return save(fig, "fig_cv")


def fig_test(tests, n_boot=1000):
    setup()
    fig, ax = plt.subplots(figsize=(10.2, 4.2))

    def value(key):
        b = rd.test_bootstrap(tests, key, n_boot)
        if b is None:
            return None
        point, lo, hi, _ = b
        return point, np.array([[point - lo], [hi - point]])
    if not _by_model(ax, value, list(rd.MODELS),
                     "TEST macro AUC, lineage 2 (95% bootstrap)"):
        plt.close(fig)
        return None
    _mask_legend(ax, ["lf", "gf19r", "df", "dfg19r_A6"], loc="upper left",
                 bbox_to_anchor=(1.01, 1.0))
    ax.set_title("TEST macro AUC by model and locus set, unmasked and masked", loc="left")
    return save(fig, "fig_test")


# ---- 3. the cost of the mask, per drug ----------------------------------------------
def fig_mask_cost(cells, col="auc", stem="fig_mask_cost",
                  title="Masked minus unmasked CV AUC, by drug and model",
                  ylabel="masked - unmasked CV AUC (sd across folds)"):
    setup()
    models = [m for m in rd.MODELS
              if len(rd.per_drug_delta(cells, (m, True), (m, False), col))]
    if not models:
        return None
    ncol = min(len(models), 4)
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.0 * nrow), sharey=True,
                             squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        g = rd.per_drug_delta(cells, (m, True), (m, False), col)
        c = COLOR[rd.MODELS[m][0]]
        x = np.arange(len(g))
        ax.axhline(0, color=N["axis"], linewidth=0.8)
        ax.errorbar(x, g.delta, yerr=g.sd, fmt=MARKER[m], color=c, ecolor=c, elinewidth=1.0,
                    capsize=2.5, markersize=5.5)
        ax.set_xticks(x, _short(g.drug), rotation=60, ha="right", fontsize=7.5)
        ax.set_title(f"{rd.MODELS[m][1]}\n{LOCUS_TITLE[rd.MODELS[m][2]]}", loc="left",
                     fontsize=8.5)
        ax.grid(axis="y", linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    for row in axes:
        row[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, stem)


def fig_control_cost(cells):
    """The same, on DrugFusion's co-resistance control AUC (isolates susceptible
    to the drug's classmates, or to isoniazid and rifampicin)."""
    return fig_mask_cost(
        cells, col="control_auc", stem="fig_control_cost",
        title="Masked minus unmasked co-resistance-control CV AUC, DrugFusion, by drug",
        ylabel="masked - unmasked control AUC (sd across folds)")


# ---- 4. specialists against DrugFusion, per drug --------------------------------------
PANELS = (("19", ("lf", "df")), ("19r", ("gf19r", "dfg19r_A3", "dfg19r_A6")),
          ("genome", ("gf_genome", "dfg_genome_A6")))


def fig_versus(cells, masked=True):
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharey=True)
    drugs = [d for d in rd.DRUGS if d not in rd.UNTESTED]
    drew = False
    for ax, (locus, models) in zip(axes, PANELS):
        offs = np.linspace(-0.22, 0.22, len(models))
        for off, m in zip(offs, models):
            g = rd.per_drug_cv(cells, (m, masked)).set_index("drug").reindex(drugs)
            if g.auc.notna().any():
                _point(ax, np.arange(len(drugs)) + off, g.auc, g.sd, m, masked,
                       label=rd.MODELS[m][1])
                drew = True
        ax.set_xticks(np.arange(len(drugs)), _short(drugs), rotation=60, ha="right")
        ax.set_title(LOCUS_TITLE[locus], loc="left")
        ax.grid(axis="y", linewidth=0.6)
        ax.set_axisbelow(True)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower left", fontsize=7.5)
    if not drew:
        plt.close(fig)
        return None
    axes[0].set_ylabel("CV AUC (sd across folds)")
    fig.suptitle(f"CV AUC by drug, specialists and DrugFusion, "
                 f"{'masked' if masked else 'unmasked'}", x=0.02, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, f"fig_versus_{'masked' if masked else 'unmasked'}")


if __name__ == "__main__":
    cells, tests, _ = rd.load()
    fig_mask_19()
    fig_mask_counts(rd.mask_counts())
    for f in (fig_cv(cells), fig_test(tests), fig_mask_cost(cells), fig_control_cost(cells),
              fig_versus(cells, True), fig_versus(cells, False)):
        pass
    print(f"wrote {FIGS}")
