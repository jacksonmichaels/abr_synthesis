"""Two figures: what each DrugFusion variant removes, and what it cost.

    python -m models.drugfusion.arch.fig_variants        # via job.sbatch

`arch_variants_map`
    runs x mechanisms, every cell read out of a trained checkpoint's
    `state_dict`, with each run's real token width, parameter count and
    parameter change from A3 alongside. The three single-change rows sit
    directly above the lean row, so the lean model reads as their conjunction.

`arch_variants_cost`
    the paired-cell change in CV AUC against `df_I_A3_L2` with its fold spread,
    the exact Wilcoxon p and its Holm correction, and the parameter change on
    the same rows. The delta is the mean over the 50 (fold, drug) cells that
    the p-value is computed on, not the difference of two macro CV numbers.

Colour carries the side a change is on: copper for the genotype tower, dusty
pink for the drug tower, as `style.py` defines them.

`facts(tr)` and `draw(stem, tr)` take `tr` for API uniformity and ignore it --
nothing here needs the forward-pass trace; everything comes from `variants.py`.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from models.drugfusion.arch import style as st
from models.drugfusion.arch import variants as V

STEMS = ("arch_variants_map", "arch_variants_cost")

#: the three single-change rows the lean model stacks
LEAN_PARTS = ("df_Z_NODIST_L2", "df_Z_SHAREDENC_L2", "df_Z_NOKEYNORM_L2")
CANONICAL = "df_Z_LEAN_L2"

_SIDE_COLOUR = {"geno": st.GENO, "drug": st.DRUG}
#: a variant's bar takes the colour of the side its change is on
_FAMILY_COLOUR = {"Z": st.GENO, "X": st.DRUG, "base": st.N["muted"]}


def _fmt_p(p):
    if not np.isfinite(p):
        return ""
    return f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}"


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number the prose around these two figures may print.

    Two accuracy scales live here and must not be confused:

    `cv_macro`
        the run's own `cv_auc_mean`: macro over all **eleven** trained drugs,
        LEVOFLOXACIN included, averaged over the 5 folds.
    `delta`
        the mean over the **50** paired (fold, drug) cells, LEVOFLOXACIN
        **excluded** -- the quantity the Wilcoxon p-value tests.

    They can disagree in sign, and for the canonical model they do.
    """
    T = V.table()
    base = T.loc[V.BASE]
    out = {
        "base_run": V.BASE,
        "canonical_run": CANONICAL,
        "n_runs": int(len(T)),
        "n_cells": int(base.n_cells),
        "excluded_drug": V.infeasible_drugs(),
        "drift": V.DRIFT,
        "base_params": int(base.n_params),
        "base_width": int(base.width),
        "base_cv_macro": float(base.cv_macro),
        "delta_is": "mean over the 50 paired (fold, drug) cells, "
                    "LEVOFLOXACIN excluded",
        "cv_macro_is": "macro over all 11 trained drugs, LEVOFLOXACIN included",
        "fold_sd_is": "sd over the 5 folds, ddof=1 (the JSON records ddof=0)",
        "mechanisms": {k: lbl.replace("\n", " ") for k, (lbl, _) in
                       V.MECHANISMS.items()},
        "audit": V.audit(),
        "runs": {},
    }
    for run, r in T.iterrows():
        out["runs"][run] = {
            "label": r.label,
            "width": int(r.width), "n_params": int(r.n_params),
            "d_params": int(r.d_params),
            "n_distance_channels": int(r.n_dist),
            "drug_repr": r["repr"], "n_drug_fields": int(r.n_fields),
            "drug_tower_width": int(r.d_tower),
            # pandas stores these as numpy bools, so compare by value
            "removed": [V.MECHANISMS[k][0].replace("\n", " ")
                        for k in V.MECHANISMS if not bool(r[k])],
            "cv_macro": float(r.cv_macro), "cv_fold_sd": float(r.cv_fold_sd),
            "test_macro": float(r.test_macro),
            "delta": float(r.delta), "hl": float(r.hl),
            "delta_fold_sd": float(r.delta_fold_sd),
            "p": float(r.p), "p_holm": float(r.p_holm),
            "p_holm_family": float(r.p_holm_family),
            "wins_of_cells": (None if not np.isfinite(r.wins)
                              else f"{int(r.wins)}/{int(r.n_cells)}"),
            "folds_paired_with_base": bool(r.folds_paired),
        }
    can, parts = out["runs"][CANONICAL], [out["runs"][p] for p in LEAN_PARTS]
    out["lean_is_conjunction_of"] = list(LEAN_PARTS)
    out["lean_removed"] = can["removed"]
    out["lean_parts_removed"] = sorted(m for p in parts for m in p["removed"])
    out["lean_d_params_additive"] = int(sum(p["d_params"] for p in parts))
    out["lean_d_params"] = can["d_params"]
    out["parameter_neutral_runs"] = [r for r, v in out["runs"].items()
                                     if v["d_params"] == 0 and r != V.BASE]
    out["significant_after_holm"] = [r for r, v in out["runs"].items()
                                     if np.isfinite(v["p_holm"])
                                     and v["p_holm"] < 0.05]
    return out


# ---- figure 1: what each variant removes -------------------------------------
def _draw_map():
    T = V.table()
    runs = list(T.index)
    keys = list(V.MECHANISMS)
    n_r, n_c = len(runs), len(keys)

    fig = plt.figure(figsize=(11.6, 4.6))
    gs = GridSpec(1, 2, width_ratios=[n_c, 3.4], wspace=0.04, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    axn = fig.add_subplot(gs[0, 1], sharey=ax)

    for i, run in enumerate(runs):
        for j, k in enumerate(keys):
            kept = bool(T.loc[run, k])
            col = _SIDE_COLOUR[V.MECHANISMS[k][1]]
            ax.add_patch(Rectangle((j - .42, i - .42), .84, .84,
                                   facecolor=col if kept else st.N["surface"],
                                   edgecolor=col if kept else st.N["axis"],
                                   lw=0.8, zorder=2))
    ax.set_xlim(-.6, n_c - .4)
    ax.set_ylim(n_r - .5, -.5)
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([V.MECHANISMS[k][0] for k in keys], fontsize=7.6)
    ax.set_yticks(range(n_r))
    ax.set_yticklabels([T.loc[r, "label"] for r in runs], fontsize=8.4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # the baseline, and the block boundary between the two towers' families
    for y in (0.5, runs.index("df_X_NOENC_A3_L2") - 0.5):
        ax.plot([-.6, n_c - .4], [y, y], color=st.N["axis"], lw=0.7, zorder=1)
    # which tower each column group belongs to
    sides = [V.MECHANISMS[k][1] for k in keys]
    for side, name in (("geno", "genotype tower"), ("drug", "drug tower")):
        cols = [j for j, s in enumerate(sides) if s == side]
        ax.plot([cols[0] - .42, cols[-1] + .42], [-1.05] * 2,
                color=_SIDE_COLOUR[side], lw=1.6, clip_on=False, zorder=3)
        ax.text(np.mean(cols), -1.22, name, ha="center", va="bottom",
                fontsize=8.6, color=_SIDE_COLOUR[side], fontweight="semibold")
    ax.set_title("Mechanisms present in each trained checkpoint", pad=26)
    fig.legend(handles=[Patch(facecolor=st.N["muted"], edgecolor=st.N["muted"],
                              label="present"),
                        Patch(facecolor=st.N["surface"], edgecolor=st.N["axis"],
                              label="absent")],
               loc="lower left", bbox_to_anchor=(0.19, 0.025), ncol=2,
               fontsize=8.2, handlelength=1.1, handleheight=1.1,
               columnspacing=1.2)

    # the numbers, as a right-hand column block
    heads = ["token\nwidth", "parameters", "change\nfrom A3"]
    xs = [0.16, 0.56, 0.93]
    for x, h in zip(xs, heads):
        axn.text(x, -0.72, h, ha="right", va="bottom", fontsize=7.6,
                 color=st.N["ink2"], transform=axn.get_yaxis_transform())
    for i, run in enumerate(runs):
        r = T.loc[run]
        dp = int(r.d_params)
        vals = [f"{int(r.width)}", st.fmt_params(r.n_params),
                "0" if dp == 0 else f"{dp:+,d}"]
        for x, v in zip(xs, vals):
            axn.text(x, i, v, ha="right", va="center", fontsize=8.2,
                     family="monospace",
                     color=st.N["ink"] if run != V.BASE else st.N["ink2"],
                     transform=axn.get_yaxis_transform())
    axn.set_xlim(0, 1)
    axn.set_xticks([])
    axn.tick_params(labelleft=False, length=0)
    for s in axn.spines.values():
        s.set_visible(False)
    for y in (0.5, runs.index("df_X_NOENC_A3_L2") - 0.5):
        axn.plot([0, 1], [y, y], color=st.N["axis"], lw=0.7)
    axn.set_title("Token width and parameter count", pad=26)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.84, bottom=0.19)
    return fig


# ---- figure 2: what each removal cost ----------------------------------------
def _draw_cost():
    T = V.table()
    S = T.drop(index=V.BASE).sort_values("delta", ascending=False)
    runs = list(S.index)
    n = len(runs)
    y = np.arange(n)
    d = S.delta.values
    e = np.nan_to_num(S.delta_fold_sd.values)
    colours = [_FAMILY_COLOUR[f] for f in S.family]
    sig = (S.p_holm.values < 0.05)

    fig = plt.figure(figsize=(11.2, 4.2))
    gs = GridSpec(1, 3, width_ratios=[5.2, 1.9, 3.0], wspace=0.08, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    axp = fig.add_subplot(gs[0, 1], sharey=ax)
    axq = fig.add_subplot(gs[0, 2], sharey=ax)

    # the drift band first, so the bars sit on top of it
    ax.axvspan(-V.DRIFT, V.DRIFT, color=st.N["grid"], zorder=0)
    ax.barh(y, d, 0.62, color=colours, zorder=3,
            edgecolor=[st.N["ink"] if s else "none" for s in sig],
            linewidth=[1.1 if s else 0 for s in sig])
    ax.errorbar(d, y, xerr=e, fmt="none", ecolor=st.N["ink2"], elinewidth=0.9,
                capsize=2.6, zorder=4)
    ax.axvline(0, color=st.N["ink"], lw=1.0, zorder=5)

    lo = float(np.nanmin(d - e)), float(np.nanmax(d + e))
    rng = max(lo[1] - lo[0], 2e-3)
    ax.set_xlim(lo[0] - rng * 0.30, lo[1] + rng * 0.30)
    for yi, v, err in zip(y, d, e):
        off = (rng * 0.035) * (1 if v >= 0 else -1)
        ax.text(v + (err + abs(off)) * (1 if v >= 0 else -1), yi,
                f"{v:+.4f}", va="center", fontsize=8.0,
                ha="left" if v >= 0 else "right", color=st.N["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels(S.label.values, fontsize=8.4)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlabel(f"change in CV AUC against A3, mean over "
                  f"{int(S.n_cells.max())} paired (fold, drug) cells")
    st.tidy(ax, spines=("top", "right", "left"))
    ax.tick_params(axis="y", length=0)
    ax.set_title("Change in CV AUC against A3, with fold spread", pad=10)
    handles = [Patch(facecolor=st.GENO, label="genotype-tower change"),
               Patch(facecolor=st.DRUG, label="drug-tower change"),
               Patch(facecolor=st.N["grid"],
                     label=f"±{V.DRIFT:.3f} run-to-run drift"),
               Patch(facecolor=st.N["surface"], edgecolor=st.N["ink"], lw=1.1,
                     label="Holm p < 0.05")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.20, 0.02),
               ncol=4, fontsize=8.0, handlelength=1.1, handleheight=1.1,
               columnspacing=1.3)

    # the statistics, as text on the same rows; the xlabel names the test
    for x, h in ((0.30, "p"), (0.66, "Holm p"), (1.00, "cells\nwon")):
        axp.text(x, -0.72, h, ha="right", va="bottom", fontsize=7.6,
                 color=st.N["ink2"], transform=axp.get_yaxis_transform())
    for yi, run in zip(y, runs):
        r = S.loc[run]
        for x, v, bold in ((0.30, _fmt_p(r.p), False),
                           (0.66, _fmt_p(r.p_holm), r.p_holm < 0.05),
                           (1.00, f"{int(r.wins)}/{int(r.n_cells)}", False)):
            axp.text(x, yi, v, ha="right", va="center", fontsize=8.0,
                     family="monospace",
                     fontweight="bold" if bold else "normal",
                     color=st.N["ink"] if bold else st.N["ink2"],
                     transform=axp.get_yaxis_transform())
    axp.set_xlim(0, 1)
    axp.set_xticks([])
    axp.set_xlabel("exact paired Wilcoxon")
    axp.tick_params(labelleft=False, length=0)
    for s in axp.spines.values():
        s.set_visible(False)

    dp = S.d_params.values.astype(float)
    axq.barh(y, dp, 0.62, color=colours, zorder=3)
    axq.axvline(0, color=st.N["ink"], lw=1.0, zorder=5)
    span = max(abs(dp.min()), abs(dp.max()), 1.0)
    axq.set_xlim(dp.min() - span * 0.42, span * 0.22)
    for yi, v in zip(y, dp):
        axq.text(v - span * 0.025 if v <= 0 else v + span * 0.025, yi,
                 "0" if v == 0 else f"{int(v):+,d}", va="center",
                 ha="right" if v <= 0 else "left", fontsize=8.0,
                 color=st.N["ink"])
    axq.set_xlabel("parameters, change from A3")
    axq.xaxis.set_major_locator(MaxNLocator(4))
    axq.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    axq.tick_params(labelleft=False, axis="y", length=0)
    st.tidy(axq, spines=("top", "right", "left"), grid="x")
    axq.set_title("Parameter count against A3", pad=10)
    fig.subplots_adjust(left=0.20, right=0.99, top=0.86, bottom=0.21)
    return fig


_DRAW = {"arch_variants_map": _draw_map, "arch_variants_cost": _draw_cost}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem]()


def main():
    f = facts()
    print(f"base {f['base_run']}: {f['base_width']} channels, "
          f"{st.fmt_params(f['base_params'])} parameters, "
          f"{f['n_cells']} paired cells, "
          f"{', '.join(f['excluded_drug'])} excluded")
    for run, r in f["runs"].items():
        print(f"  {run:<22} width {r['width']:>3}  "
              f"{st.fmt_params(r['n_params']):>9} ({r['d_params']:+,d})  "
              f"delta {r['delta']:+.4f}  HL {r['hl']:+.4f}  "
              f"p {_fmt_p(r['p']) or '-':>7}  holm {_fmt_p(r['p_holm']) or '-':>7}  "
              f"removed: {', '.join(r['removed']) or '-'}")
    print("audit:", *(f["audit"] or ["checkpoint and JSON agree"]), sep="\n  ")
    for stem in STEMS:
        fig = draw(stem)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
