"""Two figures: the real tensors of DrugFusion's genotype side, once per isolate.

    python -m models.drugfusion.arch.fig_genotype        # via job.sbatch

`arch_t_tokens`
    what enters stage 1, for one real test isolate. The occupied token slots
    only -- the 19 `[NULL]` summary tokens and the isolate's variant tokens, one
    row each, against the 49 channels of the canonical token, with the channel
    axis bracketed by group. Beside it the same rows as the model reads them,
    `LayerNorm(sum of the five addends) * valid`, and the L2 norm each addend
    contributes to a `[NULL]` and to a variant token.

`arch_t_stage1`
    what stage 1 does with them: the 19 locus vectors it emits, the same
    isolate minus itself with no variant tokens at all, and the per-locus
    magnitude of that difference. In this tokenizer a position equal to H37Rv
    emits no token, so "no variant tokens" is exactly "no changed positions";
    `trace.forward_trace` asserts the counterfactual is bit-identical whether
    or not the variant channel values are left in the masked slots.

Padding is not drawn in either figure: most of the 323 slots are empty for any
isolate, and `facts()` carries the count. Stage 1 has no drug axis in this
configuration -- no channel of the token is indexed by the drug set
(`--no-distance`) and `z` is (19, 128) for all eleven drugs -- so the drugs that
read `z` are listed beside it rather than drawn as a per-drug comparison the
model never computes.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T

STEMS = ("arch_t_tokens", "arch_t_stage1")

#: the five addends of a stage-1 token, in the order they are drawn, with the
#: module that produces each
ADDENDS = (("tok_proj", "channels"), ("pos_proj", "position"),
           ("locus_emb", "locus codebook"), ("null_emb", "[NULL] embedding"),
           ("null_proj", "occupancy"))

#: tick colours sampled from the one genotype ramp style.py defines
_LIGHT, _DARK = st.SEQ_GENO(0.45), st.SEQ_GENO(0.95)


# ---- the occupied slots ------------------------------------------------------
def _rows(tr):
    """(index pairs, row labels) for every occupied token slot, [NULL] first.

    `trace._token_rows` already walks the occupied slots in locus order with the
    locus's `[NULL]` summary token first; this only checks that it is exactly
    the `valid` mask and builds the labels.
    """
    idx = [(li, s) for li, s, _ in tr.token_rows]
    assert len(idx) == int(tr.valid.sum()), \
        f"{len(idx)} token rows for {int(tr.valid.sum())} occupied slots"
    assert all(bool(tr.valid[li, s]) for li, s in idx), "a token row is not valid"
    labels = [f"{tr.loci[li]}  {lab}" for li, _, lab in tr.token_rows]
    return idx, labels


def _gather(A, idx):
    """The occupied rows of an (L, T, k) tensor, in token-row order."""
    return np.stack([A[li, s] for li, s in idx])


def _chan_ticks(tr):
    """Individual channel names, group prefix dropped (the brackets carry it)."""
    return [c.split(":", 1)[1] if ":" in c else c for c in tr.channels]


def _addend_norms(tr, idx):
    """{addend: ((mean, sd) over [NULL] rows, (mean, sd) over variant rows)}."""
    is_null = np.array([s == 0 for _, s in idx])
    out = {}
    for key, _ in ADDENDS:
        n = np.linalg.norm(_gather(tr.addends[key], idx), axis=1)
        out[key] = tuple((float(n[m].mean()), float(n[m].std(ddof=1)))
                         for m in (is_null, ~is_null))
    return out


def _delta(tr):
    """z, the no-variant counterfactual, their difference and its per-locus size."""
    z, z0 = tr.z[0], tr.z_novariant[0]
    dz = z - z0
    nrm = np.linalg.norm(dz, axis=1)
    rel = nrm / np.linalg.norm(z, axis=1)
    nvar = tr.valid[:, 1:].sum(1).astype(int)
    return z, z0, dz, nrm, rel, nvar


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number the prose around these two figures may print.

    The two magnitudes of the counterfactual difference must not be confused:
    `dz_norm` is the L2 norm of the change in a locus's 128-d vector,
    `dz_relative` is that norm over the norm of the vector itself.
    """
    tr = T.load() if tr is None else tr
    idx, labels = _rows(tr)
    f0 = T.facts(tr)
    z, z0, dz, nrm, rel, nvar = _delta(tr)
    moved = [l for l, v in zip(tr.loci, nrm) if v > 0]
    still = [l for l, v in zip(tr.loci, nrm) if v == 0]
    drug_chan = [c for c in tr.channels if c.startswith("site_proximity")]

    out = {
        "run": T.RUN, "isolate": tr.isolate, "ckpt": str(tr.ckpt),
        "token_width": f0["token_width"], "d_model": f0["d_model"],
        "loci": list(tr.loci), "n_loci": f0["n_loci"],
        "slots_per_locus": f0["tokens"]["stage1_slots_per_locus"],
        "channel_groups": f0["channel_groups"],
        "channels": list(tr.channels),

        # what is drawn, and what is not
        "slots_total": f0["tokens"]["stage1_slots"],
        "slots_drawn": len(idx),
        "slots_null": f0["tokens"]["stage1_null"],
        "slots_variant": f0["tokens"]["stage1_variant"],
        "slots_padding": f0["tokens"]["stage1_padding"],
        "token_row_labels": labels,
        "changed_positions_per_locus": f0["changed_positions_per_locus"],
        "changed_columns_before_cap": f0["n_changed_columns_before_cap"],
        "kept_columns_per_locus": f0["kept_columns_per_locus"],

        # the token as a sum, and the scale of the values drawn
        "addend_norms": _addend_norms(tr, idx),
        "addends_sum_is_exact": tr.audit["addends_max_abs"],
        "x_max_abs": float(np.abs(_gather(tr.x, idx)).max()),
        "x_max_abs_by_group": {k: float(np.abs(_gather(tr.x, idx)[:, lo:hi]).max())
                               for k, lo, hi in tr.groups},
        "tok_emb_max_abs": float(np.abs(_gather(tr.tok_emb, idx)).max()),

        # stage 1 and the counterfactual
        "z_shape": list(tr.z.shape),
        "z_norm_per_locus": {l: float(v) for l, v
                             in zip(tr.loci, np.linalg.norm(z, axis=1))},
        "dz_norm": {l: float(v) for l, v in zip(tr.loci, nrm)},
        "dz_relative": {l: float(v) for l, v in zip(tr.loci, rel)},
        "dz_max_abs": float(np.abs(dz).max()),
        "loci_moved": moved,
        "loci_unchanged": still,
        "n_loci_moved": len(moved),
        "dz_max_abs_on_unchanged_loci": float(
            np.abs(dz[nrm == 0]).max() if (nrm == 0).any() else 0.0),
        "counterfactual": tr.audit["counterfactual"],

        # stage 1 is drug-independent in this configuration
        "stage1_calls_per_isolate": 1,
        "drugs_reading_z": list(tr.drugs),
        "n_drugs_reading_z": len(tr.drugs),
        "drug_indexed_channels": drug_chan,
        "n_drug_indexed_channels": len(drug_chan),
    }
    # the two claims the figures rest on, checked here rather than asserted in prose
    assert out["slots_drawn"] == out["slots_null"] + out["slots_variant"]
    assert out["slots_drawn"] + out["slots_padding"] == out["slots_total"]
    assert out["n_drug_indexed_channels"] == 0, \
        "a drug-indexed channel survived --no-distance; stage 1 is not drug-independent"
    assert len(out["z_shape"]) == 3 and out["z_shape"][1] == out["n_loci"], \
        f"z is {out['z_shape']}; stage 1 output should be (1, n_loci, d_model)"
    assert set(moved) <= set(f0["changed_positions_per_locus"]), \
        "a locus with no changed position moved in the counterfactual"
    return out


# ---- figure 1: what enters stage 1 -------------------------------------------
def _upright(ax):
    """Centre 90-degree rotated x tick labels (st.heat right-aligns them)."""
    for t in ax.get_xticklabels():
        t.set_ha("center")


def _channel_groups(ax, tr, y_line=-0.9, dy=3.2, fs=6.5):
    """Bracket each channel group above the matrix, staggered in two levels."""
    for i, (k, lo, hi) in enumerate(tr.groups):
        mid = (lo + hi - 1) / 2.0
        y = y_line - (0 if i % 2 == 0 else dy)
        ax.plot([lo - 0.45, hi - 0.55], [y, y], color=st.GENO, lw=1.4,
                clip_on=False, zorder=5)
        ax.text(mid, y - 0.25, st.GROUP_LABEL.get(k, k), ha="center", va="bottom",
                fontsize=fs, color=st.GENO, clip_on=False)


def _draw_tokens(tr):
    idx, labels = _rows(tr)
    X = _gather(tr.x, idx)
    E = _gather(tr.tok_emb, idx)
    is_null = np.array([s == 0 for _, s in idx])
    norms = _addend_norms(tr, idx)

    fig = plt.figure(figsize=(15.2, 7.0))
    gs = GridSpec(1, 3, width_ratios=[1.18, 1.0, 0.54], wspace=0.26, figure=fig)
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
    PAD = 56                            # clears the channel-group brackets

    # A -- the token tensor itself
    st.heat(axA, X, st.DIV_GENO, rows=labels, cols=_chan_ticks(tr), vcenter=True,
            cbar=True, label="channel value", rot=90, fs=6.2)
    _upright(axA)
    _channel_groups(axA, tr)
    axA.set_xlabel(f"{len(tr.channels)} token channels")
    st.panel(axA, "A", dx=-0.30, dy=1.17)
    axA.set_title(f"Occupied token slots, {X.shape[0]} x {X.shape[1]}", pad=PAD)

    # B -- the same rows, in the same order, as stage 1 reads them
    st.heat(axB, E, st.DIV_GENO, rows=[tr.loci[li] for li, _ in idx], cols=None,
            vcenter=True, every=16, cbar=True, label="embedded value", fs=6.2)
    axB.set_xlabel(f"{E.shape[1]} dimensions of the embedded token")
    st.panel(axB, "B", dx=-0.09, dy=1.17)
    axB.set_title(f"Embedded tokens, {E.shape[0]} x {E.shape[1]}", pad=PAD)

    # C -- the five addends the token sums to
    y = np.arange(len(ADDENDS))
    h = 0.34
    for off, col, lab, which in ((+h / 2, _DARK, f"[NULL] summary tokens "
                                  f"(n = {int(is_null.sum())})", 0),
                                 (-h / 2, _LIGHT, f"variant tokens "
                                  f"(n = {int((~is_null).sum())})", 1)):
        m = [norms[k][which][0] for k, _ in ADDENDS]
        e = [norms[k][which][1] for k, _ in ADDENDS]
        axC.barh(y + off, m, h, color=col, label=lab, zorder=3)
        axC.errorbar(m, y + off, xerr=e, fmt="none", ecolor=st.N["ink2"],
                     elinewidth=0.9, capsize=2.4, zorder=4)
    axC.set_yticks(y)
    axC.set_yticklabels([f"{human}\n({k})" for k, human in ADDENDS], fontsize=7.4)
    axC.set_ylim(len(ADDENDS) - 0.5, -0.5)
    axC.set_xlabel("L2 norm per token, mean ± 1 sd over tokens")
    axC.tick_params(axis="y", length=0)
    st.tidy(axC, spines=("top", "right", "left"), grid="x")
    axC.legend(loc="lower right", fontsize=7.4, handlelength=1.1, handleheight=1.1)
    st.panel(axC, "C", dx=-0.33, dy=1.17)
    axC.set_title("Addends of the embedded token", pad=PAD)

    fig.text(0.004, 0.004, f"isolate {tr.isolate}", fontsize=7.5,
             color=st.N["ink2"], ha="left", va="bottom")
    fig.subplots_adjust(left=0.135, right=0.965, top=0.80, bottom=0.145)
    return fig


# ---- figure 2: what stage 1 does ---------------------------------------------
def _drug_fan(ax, tr, pad=24):
    """The drugs that read this one `z`, as a bracketed list beside it."""
    n = len(tr.drugs)
    ys = np.linspace(0.04, 0.96, n)
    ax.plot([0.10, 0.10], [ys[0], ys[-1]], color=st.JOIN, lw=1.0)
    for y, d in zip(ys, tr.drugs):
        ax.plot([0.02, 0.10], [y, y], color=st.JOIN, lw=0.8)
        ax.text(0.15, y, st.dlab(d), fontsize=7.6, va="center", ha="left",
                color=st.DRUG)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.02, -0.02)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Drugs scored from this z (n = {n})", fontsize=9.6, pad=pad)
    return ax


def _draw_stage1(tr):
    z, z0, dz, nrm, rel, nvar = _delta(tr)
    loci = list(tr.loci)
    y = np.arange(len(loci))

    fig = plt.figure(figsize=(13.6, 6.6))
    gs = GridSpec(2, 2, width_ratios=[1.0, 0.46], height_ratios=[1.0, 1.0],
                  wspace=0.22, hspace=0.40, figure=fig)
    axA = fig.add_subplot(gs[0, 0])
    axF = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    PAD = 24

    # A -- the stage-1 output
    st.heat(axA, z, st.DIV_GENO, rows=loci, vcenter=True, every=16, cbar=True,
            label="value of z", fs=7.0)
    st.panel(axA, "A", dx=-0.075, dy=1.15)
    axA.set_title(f"Stage-1 locus vectors z, {z.shape[0]} x {z.shape[1]}, "
                  f"computed once per isolate", pad=PAD)

    _drug_fan(axF, tr, pad=PAD)

    # B -- minus the same isolate with no variant tokens
    st.heat(axB, dz, st.DIV_GENO, rows=loci, vcenter=True, every=16, cbar=True,
            label="change in z", fs=7.0)
    axB.set_xlabel(f"{z.shape[1]} dimensions of the locus vector")
    st.panel(axB, "B", dx=-0.075, dy=1.15)
    axB.set_title(f"z minus z with no variant tokens, {dz.shape[0]} x {dz.shape[1]}",
                  pad=PAD)

    # C -- a readable summary of that difference
    col = [st.GENO if v > 0 else st.N["axis"] for v in nrm]
    axC.barh(y, nrm, 0.68, color=col, zorder=3)
    axC.set_yticks(y)
    axC.set_yticklabels(loci, fontsize=7.0)
    axC.set_ylim(len(loci) - 0.5, -0.5)
    top = float(nrm.max()) if nrm.max() > 0 else 1.0
    axC.set_xlim(0, top * 1.62)
    for yi, v, k in zip(y, nrm, nvar):
        if v > 0:
            axC.text(v + top * 0.02, yi, f"{v:.2f}", va="center", ha="left",
                     fontsize=6.8, color=st.N["ink"])
        axC.text(0.995, yi, f"{int(k)}", va="center", ha="right", fontsize=6.8,
                 family="monospace", color=st.N["ink"] if k else st.N["muted"],
                 transform=axC.get_yaxis_transform())
    axC.text(0.995, -0.72, "changed\npositions", va="bottom", ha="right",
             fontsize=6.8, color=st.N["ink2"], transform=axC.get_yaxis_transform())
    axC.set_xlabel("L2 norm of the change in the locus vector")
    axC.tick_params(axis="y", length=0)
    st.tidy(axC, spines=("top", "right", "left"), grid="x")
    axC.legend(handles=[Patch(facecolor=st.GENO, label="locus with variant tokens"),
                        Patch(facecolor=st.N["axis"], label="locus with none")],
               loc="lower right", fontsize=7.2, handlelength=1.1, handleheight=1.1)
    st.panel(axC, "C", dx=-0.30, dy=1.15)
    axC.set_title("Size of the change, per locus", pad=PAD)

    fig.text(0.004, 0.004, f"isolate {tr.isolate}", fontsize=7.5,
             color=st.N["ink2"], ha="left", va="bottom")
    fig.subplots_adjust(left=0.075, right=0.965, top=0.90, bottom=0.115)
    return fig


_DRAW = {"arch_t_tokens": _draw_tokens, "arch_t_stage1": _draw_stage1}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](T.load() if tr is None else tr)


def main():
    tr = T.load()
    f = facts(tr)
    P = print
    P(f"{f['run']}  isolate {f['isolate']}")
    P(f"  token slots   {f['slots_total']} = {f['slots_drawn']} occupied "
      f"({f['slots_null']} [NULL] + {f['slots_variant']} variant) "
      f"+ {f['slots_padding']} padding")
    P(f"  token width   {f['token_width']} channels, "
      f"{' + '.join(f'{k} {w}' for k, w in f['channel_groups'])}")
    P(f"  drug-indexed channels {f['n_drug_indexed_channels']}; "
      f"z {f['z_shape']} serves {f['n_drugs_reading_z']} drugs, "
      f"stage 1 run {f['stage1_calls_per_isolate']}x per isolate")
    P(f"  value scale   max |channel| {f['x_max_abs']:.3f} "
      f"({f['x_max_abs_by_group']}), max |embedded| {f['tok_emb_max_abs']:.3f}")
    P(f"  addends sum to the token to {f['addends_sum_is_exact']:.1e}")
    P("  addend L2 norm per token      [NULL]            variant")
    for k, human in ADDENDS:
        (mn, sn), (mv, sv) = f["addend_norms"][k]
        P(f"    {human:<18s} ({k:<10s}) {mn:7.3f} ± {sn:5.3f}   "
          f"{mv:7.3f} ± {sv:5.3f}")
    P(f"  counterfactual: {f['counterfactual']}")
    P(f"  max |change in z| {f['dz_max_abs']:.4f}; "
      f"{f['n_loci_moved']} of {f['n_loci']} loci moved; "
      f"max |change| on an unchanged locus "
      f"{f['dz_max_abs_on_unchanged_loci']:.3e}")
    P("  per locus                changed  ||dz||   ||dz||/||z||")
    for l in f["loci"]:
        k = f["changed_positions_per_locus"].get(l, 0)
        P(f"    {l:<22s} {k:>5d}  {f['dz_norm'][l]:7.3f}   "
          f"{f['dz_relative'][l]:7.4f}")
    P(f"  loci unchanged: {', '.join(f['loci_unchanged']) or '-'}")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
