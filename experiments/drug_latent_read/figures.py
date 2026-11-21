"""The figures of experiments/drug_latent_read, drawn from results/ and readout.py.

    python experiments/drug_latent_read/figures.py      # writes figures/*.png, *.pdf

Colours follow the DrugFusion figures: copper = the genotype side (computed once
per isolate), dusty pink = anything the drug conditions (computed per drug).
Arms are told apart by marker, towers and locus sets by position.
Error bars: CV = +/- 1 sd across folds. Nothing here plots TEST.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt                                           # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch            # noqa: E402

from common import paper_style as ps                                      # noqa: E402
from experiments.drug_latent_read import readout as rd                    # noqa: E402

N = ps.NEUTRAL
GENO = ps.MODEL["locusfusion"]
DRUG = ps.MODALITY["biophysical"]
GENO_FILL, DRUG_FILL = "#f4e7df", "#f6e9f0"
FIGS = HERE / "figures"
ARM_MARKER = {"A2": "s", "A3": "o", "A3 (canonical)": "o", "A3, no stage 2": "D", "A6": "^"}
STATS = ROOT / "models" / "genomefusion" / "tokens" / "stats.json"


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


# ---- 1. the design ---------------------------------------------------------------
def _box(ax, x, y, w, h, text, edge, fill, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5,
            color=N["ink"], fontweight="bold" if bold else "normal", linespacing=1.35)


def _arrow(ax, a, b, color=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=1.0,
                                 color=color or N["ink2"], shrinkA=1, shrinkB=1))


def fig_design():
    """The path from locus vectors to a logit, per arm."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.0))
    W, H, X = 4.3, 0.78, 0.5
    ys = [6.3, 5.1, 3.9, 2.55, 1.2, 0.0]
    steps = {
        "A3": [("stage 1: within-locus encoder\nonce per isolate", GENO, GENO_FILL),
               ("L locus vectors", GENO, GENO_FILL),
               ("FiLM from the drug vector\nL operations per drug", DRUG, DRUG_FILL),
               ("stage 2: self-attention across loci\nL x L pairs per drug", DRUG, DRUG_FILL),
               ("readout: 1 drug query reads L loci\nL pairs per drug", DRUG, DRUG_FILL),
               ("logit (isolate, drug)", N["ink"], "#ffffff")],
        "A6": [("stage 1: within-locus encoder\nonce per isolate", GENO, GENO_FILL),
               ("L locus vectors", GENO, GENO_FILL),
               ("FiLM from the drug vector\nL operations per drug", DRUG, DRUG_FILL),
               ("read: 8 drug queries read L loci\n8 x L pairs per drug", DRUG, DRUG_FILL),
               ("mix: self-attention over 8 latents\n8 x 8 pairs per drug, then mean",
                DRUG, DRUG_FILL),
               ("logit (isolate, drug)", N["ink"], "#ffffff")],
    }
    titles = {"A3": "A3: across-locus stage re-run per drug",
              "A6": "A6: drug-latent read, no across-locus stage"}
    for ax, arm in zip(axes, ("A3", "A6")):
        for y, (text, edge, fill) in zip(ys, steps[arm]):
            _box(ax, X, y, W, H, text, edge, fill)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            _arrow(ax, (X + W / 2, y0), (X + W / 2, y1 + H))
        # where the drug vector itself enters: the FiLM, and the queries
        _box(ax, X + W + 0.7, ys[2], 1.7, H, "drug tower\ndrug vector", DRUG, "#ffffff")
        for y in ((ys[2], ys[4]) if arm == "A3" else (ys[2], ys[3])):
            _arrow(ax, (X + W + 0.7, ys[2] + H / 2), (X + W, y + H / 2), color=DRUG)
        ax.set_xlim(0, 7.6)
        ax.set_ylim(-0.3, 7.4)
        ax.set_title(titles[arm], loc="left")
        ax.axis("off")
    fig.suptitle("DrugFusion after stage 1: arms A3 and A6", x=0.02, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, "fig_design")


# ---- 2. the cost model -------------------------------------------------------------
def genome_stats():
    s = json.loads(STATS.read_text())
    return float(s["active_loci_mean"]), int(s["active_loci_max"])


def fig_cost(n_drugs=11, n_latents=8):
    """Attention pairs per isolate against the number of locus slots."""
    setup()
    mean, mx = genome_stats()
    L = np.logspace(np.log10(10), np.log10(4000), 200)
    pairs = rd.attention_pairs(L, n_drugs, n_latents)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    style = {"A3": ("-", "A3: stage 2 per drug"), "A2": ("--", "A2: stage 2 once"),
             "A6": ("-", "A6: drug-latent read")}
    color = {"A3": N["ink"], "A2": N["muted"], "A6": DRUG}
    for arm in ("A3", "A2", "A6"):
        ax.plot(L, pairs[arm], style[arm][0], color=color[arm], lw=2, label=style[arm][1])
    for x, lab in ((19, "19 loci"), (mean + 1, f"genome\nmean isolate, {mean + 1:,.0f}"),
                   (mx + 1, f"genome\nwidest isolate, {mx + 1:,}")):
        ax.axvline(x, color=N["axis"], lw=1, zorder=0)
        ax.text(x, 1.01, lab, ha="center", va="bottom", fontsize=7.5,
                color=N["ink2"], transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("locus slots per isolate (active loci + reference token)")
    ax.set_ylabel("attention pairs per isolate, per layer")
    ax.set_title(f"Attention pairs after stage 1 vs. locus slots, {n_drugs} drugs", loc="left",
                 pad=30)
    ax.grid(True, which="major", lw=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "fig_cost_model")


def cost_table(n_drugs=11, n_latents=8):
    """The same model at the three reference widths, as numbers."""
    import pandas as pd
    mean, mx = genome_stats()
    rows = []
    for lab, L in (("19 loci", 19), ("genome, mean isolate", mean + 1),
                   ("genome, widest isolate", mx + 1)):
        p = rd.attention_pairs(L, n_drugs, n_latents)
        rows.append({"locus slots": lab, "L": round(L), "A2": p["A2"], "A3": p["A3"],
                     "A6": p["A6"], "A3 / A6": p["A3"] / p["A6"], "A2 / A6": p["A2"] / p["A6"]})
    return pd.DataFrame(rows)


# ---- 3. results --------------------------------------------------------------------
def fig_cv(runs):
    """CV macro AUC per run, +/- 1 sd across folds, grouped by tower and locus set."""
    setup()
    groups = [("LocusFusion", "19"), ("GenomeFusion", "19r"), ("GenomeFusion", "genome")]
    present = [g for g in groups
               if len(runs[(runs.tower == g[0]) & (runs.locus_set == g[1])])]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(present), figsize=(3.3 * len(present) + 0.6, 3.9),
                             squeeze=False)
    for ax, (tower, ls) in zip(axes[0], present):
        sub = runs[(runs.tower == tower) & (runs.locus_set == ls)].reset_index(drop=True)
        for i, r in sub.iterrows():
            sd = r.cv_std if r.folds > 1 else 0.0
            ax.errorbar(i, r.cv_auc, yerr=sd if sd else None, fmt=ARM_MARKER.get(r.arm, "o"),
                        color=N["ink"], mfc=DRUG if r.arm == "A6" else "#ffffff",
                        ms=8, capsize=3, lw=1.2)
            ax.annotate(f"{r.cv_auc:.4f}", (i, r.cv_auc), textcoords="offset points",
                        xytext=(10, -3), fontsize=8, color=N["ink"])
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([f"{a}\nn={f} fold{'s' if f != 1 else ''}"
                            for a, f in zip(sub.arm, sub.folds)], fontsize=8)
        ax.set_xlim(-0.6, len(sub) - 0.2)
        ax.set_title(f"{tower} tower, locus set {ls}", loc="left")
        ax.grid(True, axis="y", lw=0.6)
    axes[0][0].set_ylabel("CV macro AUC (lineage 2 held out)")
    fig.suptitle("DrugFusion CV macro AUC by arm, tower and locus set", x=0.02, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, "fig_cv_auc")


def fig_per_drug(runs, pairs=(("lf_A6_L2", "canonical"), ("gf19r_A6_L2", "gf19r_A3_L2"))):
    """Per drug: validation AUC of A6 minus its reference, mean +/- sd over folds."""
    setup()
    path = dict(zip(runs.run, runs.path))
    todo = []
    for a, b in pairs:
        if a in path and b in path:
            try:
                todo.append((a, b, rd.per_drug_delta(path[a], path[b])))
            except ValueError:
                continue
    if not todo:
        return None
    fig, axes = plt.subplots(1, len(todo), figsize=(5.2 * len(todo), 4.0), squeeze=False,
                             sharey=True)
    for ax, (a, b, d) in zip(axes[0], todo):
        d = d.sort_values("drug").reset_index(drop=True)
        y = np.arange(len(d))
        ax.barh(y, d.delta, xerr=d.sd.fillna(0), color=DRUG, edgecolor=N["ink"], lw=0.6,
                height=0.62, error_kw={"lw": 1, "capsize": 2, "ecolor": N["ink2"]})
        ax.axvline(0, color=N["ink"], lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([s.capitalize() for s in d.drug], fontsize=8)
        ax.set_xlabel("validation AUC difference")
        ax.set_title(f"{a} minus {b}", loc="left")
        ax.grid(True, axis="x", lw=0.6)
        ax.invert_yaxis()
    fig.suptitle("Per-drug validation AUC difference, mean and sd over folds", x=0.02,
                 ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, "fig_per_drug_delta")


def fig_epoch_seconds(runs):
    """Measured wall-clock seconds per epoch, by run."""
    setup()
    sub = runs[runs.epoch_s == runs.epoch_s].reset_index(drop=True)
    if not len(sub):
        return None
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(sub) + 1.5))
    y = np.arange(len(sub))
    ax.barh(y, sub.epoch_s, color=[DRUG if a == "A6" else N["muted"] for a in sub.arm],
            edgecolor=N["ink"], lw=0.6, height=0.62)
    for yi, v in zip(y, sub.epoch_s):
        ax.text(v, yi, f" {v:,.0f} s", va="center", fontsize=8, color=N["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t}, {ls}, {a}" for t, ls, a in
                        zip(sub.tower, sub.locus_set, sub.arm)], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("wall-clock seconds per epoch (training + validation pass)")
    ax.set_title("Measured seconds per epoch by run", loc="left")
    ax.grid(True, axis="x", lw=0.6)
    ax.invert_yaxis()
    fig.tight_layout()
    return save(fig, "fig_epoch_seconds")


def fig_warmup(runs, names=("gf_genome_A2_L2", "gf_genome_A6_L2")):
    """Validation AUC by epoch for the whole-genome runs."""
    setup()
    path = dict(zip(runs.run, runs.path))
    have = [n for n in names if n in path]
    if not have:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for n in have:
        j = json.loads(Path(path[n]).read_text())
        arm = rd.RUNS[n][2]
        for f in j["cv_folds"]:
            v = f["history"]["val_auc"]
            ax.plot(np.arange(1, len(v) + 1), v, "-" if arm == "A6" else "--",
                    color=DRUG if arm == "A6" else N["ink"], lw=1.6,
                    label=f"{arm}, fold {f['fold']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro AUC")
    ax.set_title("Whole-genome runs: validation AUC by epoch", loc="left")
    ax.grid(True, lw=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "fig_genome_warmup")


if __name__ == "__main__":
    runs = rd.load_runs()
    for f in (fig_design, fig_cost):
        f()
    for f in (fig_cv, fig_per_drug, fig_epoch_seconds, fig_warmup):
        f(runs)
    print(f"figures in {FIGS}")
