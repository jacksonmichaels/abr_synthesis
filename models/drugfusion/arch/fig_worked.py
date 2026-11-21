"""
One real isolate through all eleven drugs, on one page.

    python -m models.drugfusion.arch.fig_worked        # via job.sbatch

`arch_t_worked`
    the whole model as the tensors it actually computes, for the trained
    canonical checkpoint and one real TEST isolate: the 19 x 17 slot grid with
    one occupied slot's 49 channels pulled out (A), stage 1 as z (19 x 128)
    (B), the drug tower's real annotation values and u_d (C), FiLM, z', the
    readout attention and the logit (D), and the same isolate's eleven rescales
    and eleven logits (E).

Everything drawn is read from `trace.load()`: the weights are the run's own
best-fold checkpoint, the isolate is one row of the multi-drug token cache, and
the traced P(S) is asserted there to equal the run's saved test predictions.
Nothing is synthetic, no stage is re-implemented, and no number is typed in --
so a value on this page is a value the trained model produced.

Two disciplines make the page readable as one pass:

  * **one x-range for every 128-wide object.** `u_d`, `1 + gamma_d`, `beta_d`,
    the single-locus line plot, `z`, `z'` and the 11-drug rescale matrix all
    sit on `BAND`, so d_model channel k is at the same place on the page at
    every stage.
  * **two rates, two brackets.** A and B are computed once per isolate; C, D
    and E are recomputed for each of the eleven drugs. (The drug tower in C is
    the third rate -- once per drug, never per isolate -- which is why it sits
    under the per-drug bracket.)

Layout is absolute: every axes is placed by `_ax(fig, left, top_in, w, h_in)`,
inches from the top of a `FW x FH` page, because `GridSpec` cannot guarantee
the cross-panel column alignment the figure is built on.
"""
import textwrap

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from models.drugfusion import features as ft
from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T

STEMS = ("arch_t_worked",)

#: the locus pulled out in A and followed through D. Falls back to the first
#: locus with a changed position if this isolate has none here.
EXAMPLE_LOCUS = "katG"

# ---- the page ----------------------------------------------------------------
FW, FH = 15.0, 21.00            # inches
LEFT = 0.040                    # the left-hand text column
GRIDX = 0.060                   # the slot grid, clear of its own row labels
BAND = (0.335, 0.790)           # x-range of EVERY 128-wide object
CB, CBW = 0.800, 0.008          # the colour bar beside the band
ATT, ATTW = 0.830, 0.013        # the readout-attention strip, right of z'
TXT = 0.868                     # the readout text column
RIGHT = 0.985

#: inches from the top of the page, every row of the figure
Y = {
    "title": 0.46, "sub": 0.86, "prov": 1.14,
    # A
    "A": 1.62, "grid": 1.95, "grid_h": 2.25, "prof": 1.95, "prof_h": 1.50,
    "legend": 4.32, "changed": 4.45,
    # B
    "B": 5.08, "z": 5.40, "z_h": 2.25, "B_note": 5.45,
    # C
    "C": 8.00, "fieldcap": 8.40, "fields": 8.58, "rule1": 9.06,
    "gene0": 9.18, "gene_h": 0.52,
    "ctx_lab": 0.12, "ctx_val": 0.30, "rule3": 0.58,   # relative to the row rule
    "recipe": 0.72, "u": 1.32, "u_h": 0.24,
    # D
    "D": 12.30, "D_note": 12.68, "gamma": 12.72, "strip_h": 0.24,
    "beta": 13.22, "line": 13.90, "line_h": 1.05, "zp": 15.60,
    # E
    "E": 18.30, "mat": 18.82, "mat_h": 1.62,
}


def _ax(fig, left, top, w, h):
    """An axes placed by inches from the top of the page."""
    return fig.add_axes([left, 1.0 - (top + h) / FH, w, h / FH])


def _band_ax(fig, top, h):
    return _ax(fig, BAND[0], top, BAND[1] - BAND[0], h)


def _ty(top):
    """Figure-fraction y for inches from the top of the page."""
    return 1.0 - top / FH


def _cbar(fig, x, top, h, cmap, vmin, vmax, ticks, labels, w=CBW, fs=6.4):
    """A vertical colour bar as its own axes, so no panel is ever resized.

    `style.heat(cbar=True)` would steal space from the axes it annotates, and
    that would break the column alignment this figure is built on.
    """
    ax = _ax(fig, x, top, w, h)
    ax.imshow(np.linspace(vmax, vmin, 256).reshape(-1, 1), cmap=cmap,
              vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.yaxis.tick_right()
    ax.set_yticks([(vmax - t) / (vmax - vmin) * 255 for t in ticks])
    ax.set_yticklabels(labels, fontsize=fs)
    ax.tick_params(length=1.5, pad=1.5, colors=st.N["ink2"])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def _head(fig, top, letter, text, colour):
    """A panel letter and its subject, at a size `style.check` scans."""
    fig.text(LEFT, _ty(top), letter, ha="left", va="top", fontsize=13.5,
             fontweight="bold", color=colour)
    fig.text(LEFT + 0.019, _ty(top), text, ha="left", va="top", fontsize=13.0,
             color=st.N["ink"])


def _note(fig, top, text, x=LEFT, fs=8.0, colour=None, ha="left"):
    return fig.text(x, _ty(top), text, fontsize=fs, va="top", ha=ha,
                    color=colour or st.N["ink2"], linespacing=1.55)


def _rowlab(fig, top, h, text, fs=9.5):
    """A tensor's name, hung off the left edge of a band object."""
    fig.text(BAND[0] - 0.008, _ty(top + h / 2.0), text, fontsize=fs,
             va="center", ha="right", color=st.N["ink"], linespacing=1.4)


def _blockname(fig, top, text, fs=10.5):
    """A tensor's name above a band object."""
    fig.text(BAND[0], _ty(top), text, fontsize=fs, color=st.N["ink"], va="top")


def _rule(fig, x0, x1, top, colour=None, lw=0.7):
    fig.lines.append(Line2D([x0, x1], [_ty(top)] * 2, transform=fig.transFigure,
                            color=colour or st.N["grid"], lw=lw))


def _arrow(fig, p0, p1, colour, lw=1.1):
    fig.patches.append(FancyArrowPatch(
        p0, p1, transform=fig.transFigure, arrowstyle="-|>", color=colour,
        lw=lw, mutation_scale=11, shrinkA=0, shrinkB=0, zorder=6, clip_on=False))


def _bracket(fig, top0, top1, text, colour, x=0.0205):
    """A labelled bracket down the left edge, spanning inches top0 .. top1."""
    y0, y1 = _ty(top0), _ty(top1)
    fig.lines.append(Line2D([x, x], [y0, y1], transform=fig.transFigure,
                            color=colour, lw=1.8))
    for yy in (y0, y1):
        fig.lines.append(Line2D([x, x + 0.0055], [yy, yy],
                                transform=fig.transFigure, color=colour, lw=1.8))
    fig.text(x - 0.0078, (y0 + y1) / 2, text, rotation=90, ha="center",
             va="center", fontsize=9.5, color=colour)


# ---- what the figure reads off the trace -------------------------------------
def _example_slot(tr):
    """(locus index, slot, label) for the occupied slot pulled out in A."""
    rows = [r for r in tr.token_rows if r[2] != "[NULL]"]
    if not rows:
        raise RuntimeError(f"{tr.isolate} has no occupied variant slot")
    want = [r for r in rows if tr.loci[r[0]] == EXAMPLE_LOCUS]
    return (want or rows)[0]


def _enc(enc):
    """(layers, heads, FF width) of a transformer encoder, read off it."""
    lay = enc.layers[0]
    return (len(enc.layers), int(lay.self_attn.num_heads),
            int(lay.linear1.out_features))


def _cat_value(tr, field, idx):
    """The annotation value a categorical field index stands for."""
    vocab = list(tr.repr_.vocab[field])
    return vocab[idx] if idx < len(vocab) else "UNKNOWN"


def _num(v):
    """A continuous field value, without trailing zeros."""
    s = f"{float(v):.3f}".rstrip("0").rstrip(".")
    return s or "0"


def _pheno(v):
    return "R" if v == 0 else "S" if v == 1 else "not labelled"


def facts(tr=None):
    """Every number the prose around this figure may print."""
    tr = T.load() if tr is None else tr
    tf = T.facts(tr)
    li, slot, label = _example_slot(tr)
    x, j = tr.x[li, slot], tr.j
    attn, gam = tr.attn[tr.j], 1.0 + tr.gamma[tr.j]
    tower = tr.net.drug_tower
    return {
        "stem": STEMS[0], "figsize_in": [FW, FH],
        "run": T.RUN, "ckpt": str(tr.ckpt), "pred_csv": T.PRED.name,
        "isolate": tr.isolate, "drug": T.EXAMPLE_DRUG,
        "arm": tr.net.arm, "drug_repr": tr.net.repr_name,
        "n_loci": len(tr.loci), "n_drugs": len(tr.drugs),
        "n_slots": int(tr.valid.shape[1]), "token_width": int(tr.x.shape[-1]),
        "d_model": int(tr.net.d_model),
        "n_params": int(sum(p.numel() for p in tr.net.parameters())),

        # A -- the isolate
        "changed_positions": tf["n_changed_positions"],
        "changed_positions_per_locus": tf["changed_positions_per_locus"],
        "n_loci_changed": len(tf["changed_positions_per_locus"]),
        "slots": {"occupied": tf["tokens"]["stage1_occupied"],
                  "null": tf["tokens"]["stage1_null"],
                  "variant": tf["tokens"]["stage1_variant"],
                  "padding": tf["tokens"]["stage1_padding"]},
        "example_slot": {"locus": tr.loci[li], "slot": int(slot), "label": label,
                         "nonzero_channels": {tr.channels[c]: float(x[c])
                                              for c in np.flatnonzero(x)}},

        # B -- stage 1
        "stage1": dict(zip(("layers", "heads", "dim_ff"),
                           _enc(tr.net.geno.encoders[0]))),
        "z_abs_max": float(np.abs(tr.z[0]).max()),
        "colour_scale": "z and z' share one scale, clipped to the 99th "
                        "percentile of |value| over both",

        # C -- the drug
        "gene_tokens": {d: list(g) for d, g in zip(tr.drugs, tr.gene_names)},
        "cat_fields": list(tr.repr_.cat_names),
        "cont_fields": list(tr.repr_.cont_names),
        "drug_class": {d: ft.CLASSES[int(c)]
                       for d, c in zip(tr.drugs, tr.repr_.ctx_cat)},
        "chem_z": {n: float(v) for n, v in zip(ft.CHEM_NAMES,
                                               tr.repr_.ctx_cont[j])},
        "drug_tower": {"d_tower": int(tower.d_tower),
                       **dict(zip(("layers", "heads", "dim_ff"),
                                  _enc(tower.encoder)))},
        "u_d_abs_max": float(np.abs(tr.u_d[j]).max()),

        # D -- FiLM and the readout
        "film": {"gain_min": float(gam.min()), "gain_max": float(gam.max()),
                 "gain_below_one": int((gam < 1.0).sum()),
                 "beta_abs_max": float(np.abs(tr.beta[j]).max()),
                 "shared_over": f"all {len(tr.loci)} locus rows share one "
                                f"gamma_d and one beta_d"},
        "stage2": dict(zip(("layers", "heads", "dim_ff"),
                           _enc(tr.net.geno.fusion))),
        "readout": {"heads": int(tr.net.geno.pool_attn.num_heads),
                    "hidden": int(tr.net.geno.fc1.out_features)},
        "attention": {l: float(v) for l, v in zip(tr.loci, attn)},
        "attention_top_locus": tr.loci[int(attn.argmax())],
        "attention_on_example_locus": float(attn[li]),
        "example_row_abs_change": float(np.abs(tr.z_prime[j, li]
                                               - tr.z[0, li]).max()),

        # E -- the eleven drugs
        "logits": {d: float(v) for d, v in zip(tr.drugs, tr.logits)},
        "p_s": {d: float(v) for d, v in zip(tr.drugs, tr.p_s)},
        "phenotype": {d: _pheno(v) for d, v in zip(tr.drugs, tr.y)},
        "labelled_drugs": [d for d, b in zip(tr.drugs, tr.labelled) if b],
        "n_labelled": int(tr.labelled.sum()),
        "gain_range_over_drugs": [float((1.0 + tr.gamma).min()),
                                  float((1.0 + tr.gamma).max())],

        # provenance
        "p_s_vs_saved_max_abs": float(tr.audit["p_s_vs_saved_max_abs"]),
        "trace_vs_forward_max_abs": float(tr.audit["trace_vs_forward_max_abs"]),
    }


# ---- the figure --------------------------------------------------------------
def _draw_worked(tr):
    L, D = len(tr.loci), len(tr.drugs)
    Tn, C = int(tr.valid.shape[1]), int(tr.x.shape[-1])
    dm, j, loci = int(tr.net.d_model), tr.j, list(tr.loci)
    drug = T.EXAMPLE_DRUG
    li, slot, slot_label = _example_slot(tr)
    z, zp = tr.z[0], tr.z_prime[j]
    gam, bet, u, attn = 1.0 + tr.gamma[j], tr.beta[j], tr.u_d[j], tr.attn[j]
    n_params = int(sum(p.numel() for p in tr.net.parameters()))

    # z and z' have long tails; one shared scale for both so the two blocks are
    # directly comparable, and the bar ends say where it stops. 1 + gamma_d
    # shares one scale with panel E, so the row and the matrix are comparable.
    zlim = float(np.percentile(np.abs(np.concatenate([z, zp])), 99))
    ulim = float(np.abs(u).max())
    glim = float(np.abs(tr.gamma).max())
    blim = float(np.abs(bet).max())

    fig = plt.figure(figsize=(FW, FH))

    # ---- the header ----------------------------------------------------------
    fig.text(LEFT, _ty(Y["title"]), f"DrugFusion {tr.net.arm}, "
             f"{tr.net.repr_name}: one isolate through {D} drugs",
             fontsize=18, va="top", color=st.N["ink"])
    fig.text(LEFT, _ty(Y["sub"]),
             f"{L} loci  ·  {D} drugs  ·  genotype token {C} channels  ·  "
             f"d_model {dm}  ·  {st.fmt_params(n_params)} parameters",
             fontsize=10, va="top", color=st.N["ink2"])
    fig.text(RIGHT, _ty(Y["sub"]),
             f"--no-distance  ·  --locus-encoder {tr.cfg['locus_encoder']}  ·  "
             f"--summary-norm {tr.cfg['summary_norm']}",
             fontsize=9.5, va="top", ha="right", color=st.N["ink2"],
             family="monospace")
    fig.text(LEFT, _ty(Y["prov"]),
             f"trained checkpoint {T.RUN}, real test isolate {tr.isolate}:  "
             f"every value drawn here is one forward pass of the run's own "
             f"weights, and its P(S) equals the run's saved "
             f"{T.PRED.name} to {tr.audit['p_s_vs_saved_max_abs']:.1e}",
             fontsize=10, va="top", color=st.GENO)

    # =========================================================================
    # A  the isolate
    # =========================================================================
    _head(fig, Y["A"], "A",
          f"The isolate: {L} loci x {Tn} slots x {C} channels", st.GENO)

    # A1 the slot grid --------------------------------------------------------
    grid = np.where(tr.is_null, 2.0, np.where(tr.valid, 1.0, 0.0))
    gr = st.ps.ramp(st.GENO, 9)
    cm_slot = LinearSegmentedColormap.from_list(
        "slots", [st.N["grid"], gr[4], gr[0]])
    gw, gtop, gh = 0.205, Y["grid"], Y["grid_h"]
    ax = _ax(fig, GRIDX, gtop, gw, gh)
    ax.imshow(grid, cmap=cm_slot, vmin=0, vmax=2, aspect="auto",
              interpolation="nearest")
    ax.set_yticks(range(L))
    ax.set_yticklabels(loci, fontsize=6.8)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_xticklabels(["[NULL]", "slot 4", "8", "12", "16"], fontsize=7.2)
    ax.tick_params(length=1.5, pad=1.6, colors=st.N["ink2"])
    for s in ax.spines.values():
        s.set_visible(False)
    for xx in range(Tn + 1):
        ax.axvline(xx - 0.5, color="white", lw=0.5)
    for yy in range(L + 1):
        ax.axhline(yy - 0.5, color="white", lw=0.5)
    ax.add_patch(Rectangle((slot - 0.5, li - 0.5), 1, 1, fill=False,
                           ec=st.N["ink"], lw=1.4, zorder=6))
    st.shape(ax, f"{L} x {Tn}", x=1.012, y=0.03)

    for i, (c, lab) in enumerate([
            (gr[0], f"[NULL] summary slot  ({int(tr.is_null.sum())})"),
            (gr[4], f"occupied variant slot  ({int(tr.valid[:, 1:].sum())})"),
            (st.N["grid"], f"padding, masked out of attention  "
                           f"({int(tr.pad.sum())})")]):
        top = Y["legend"] + i * 0.185
        fig.patches.append(Rectangle((GRIDX, _ty(top + 0.095)), 0.0072, 0.0058,
                                     transform=fig.transFigure, fc=c, ec="none",
                                     clip_on=False))
        fig.text(GRIDX + 0.0112, _ty(top + 0.09), lab, fontsize=7.8,
                 color=st.N["ink2"], va="center")

    # A2 that slot's 49 channels ---------------------------------------------
    xtok = tr.x[li, slot]
    ptop, ph = Y["prof"], Y["prof_h"]
    ax_t = _band_ax(fig, ptop, ph)
    gcol = st.ps.ramp(st.GENO, len(tr.groups) + 1)
    cols = np.empty(C, object)
    for gi, (_, lo, hi) in enumerate(tr.groups):
        cols[lo:hi] = gcol[gi]
    ax_t.bar(np.arange(C), xtok, width=0.74, color=list(cols), lw=0)
    ax_t.axhline(0, color=st.N["axis"], lw=0.8)
    ax_t.set_xlim(-0.9, C - 0.1)
    ax_t.set_ylim(min(-1.45, float(xtok.min()) * 1.3), 3.0)
    ax_t.set_yticks([-1, 0, 1])
    ax_t.set_yticklabels(["-1", "0", "1"], fontsize=7.2)
    ax_t.tick_params(axis="y", length=1.5, pad=2, colors=st.N["ink2"])
    ax_t.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax_t.spines[s].set_visible(False)
    ax_t.spines["left"].set_color(st.N["axis"])
    ax_t.set_ylabel("channel value", fontsize=8.0, labelpad=2)
    _blockname(fig, Y["A"], f"one occupied slot:  {loci[li]} slot {slot}, "
               f"{slot_label}")
    st.shape(ax_t, f"{C}", x=1.006, y=0.08)

    bl = ax_t.get_xaxis_transform()
    for gi, (name, lo, hi) in enumerate(tr.groups):
        mid = (lo + hi - 1) / 2.0
        ax_t.annotate(f"{st.GROUP_LABEL[name]}\n{hi - lo}", xy=(mid, -0.01),
                      xytext=(mid, -0.075 - 0.225 * (gi % 2)), xycoords=bl,
                      textcoords=bl, ha="center", va="top", fontsize=7.4,
                      color=st.N["ink2"], annotation_clip=False,
                      linespacing=1.35,
                      arrowprops=dict(arrowstyle="-", lw=0.5,
                                      color=st.N["axis"], shrinkA=1, shrinkB=1))
    # the one-hot channels are named on two levels INSIDE the axes, so a long
    # name can neither reach the panel title above nor its neighbour beside it
    onehot = [int(c) for c in np.flatnonzero(xtok) if float(xtok[c]) == 1.0]
    for k, c in enumerate(onehot):
        ax_t.annotate(tr.channels[c], xy=(c, 1.04),
                      xytext=(c, 1.40 + 0.95 * (k % 2)),
                      rotation=0, ha="center", va="bottom", fontsize=7.4,
                      color=st.N["ink"],
                      arrowprops=dict(arrowstyle="-", lw=0.5,
                                      color=st.N["axis"], shrinkA=1, shrinkB=1))
    for c in np.flatnonzero(xtok):
        v = float(xtok[c])
        if v != 1.0:
            ax_t.text(c, v + (0.08 if v >= 0 else -0.08), f"{v:+.2f}",
                      rotation=90, ha="center", fontsize=6.6,
                      va="bottom" if v >= 0 else "top", color=st.N["ink2"])
    _arrow(fig, (GRIDX + gw + 0.006, _ty(gtop + gh * (li + 0.5) / L)),
           (BAND[0] - 0.036, _ty(ptop + ph * 0.55)), st.N["axis"], lw=0.9)

    chg = {l: int(v) for l, v in zip(loci, tr.valid[:, 1:].sum(1)) if v}
    _note(fig, Y["changed"], x=BAND[0], fs=8.0, text=(
        f"{sum(chg.values())} changed positions, in {len(chg)} of {L} loci:   "
        + textwrap.fill("   ".join(f"{l} {n}" for l, n in chg.items()), 92)))

    # =========================================================================
    # B  stage 1
    # =========================================================================
    _head(fig, Y["B"], "B", "Stage 1: one vector per locus", st.GENO)
    nl, nh, nf = _enc(tr.net.geno.encoders[0])
    _note(fig, Y["B_note"],
          f"within-locus transformer, one shared encoder\n"
          f"{nl} layers, {nh} heads, FF {nf}\n\n"
          f"{L} x {Tn} = {L * Tn} token slots  ->  {L} x {dm}\n"
          f"z is the [NULL] slot's output row")
    ztop, zh = Y["z"], Y["z_h"]
    ax_z = _band_ax(fig, ztop, zh)
    st.heat(ax_z, z, st.DIV_GENO, rows=loci, every=16, fs=6.8).set_clim(-zlim, zlim)
    _blockname(fig, Y["B"], f"z   ({L} x {dm})")
    fig.text(BAND[1], _ty(Y["B"]), f"d_model channel 0 ... {dm - 1}",
             fontsize=8.0, color=st.N["ink2"], va="top", ha="right")
    _cbar(fig, CB, ztop, zh, st.DIV_GENO, -zlim, zlim, [-zlim, 0, zlim],
          [f"{-zlim:.1f}", "0", f"{zlim:.1f}"])

    # =========================================================================
    # C  the drug
    # =========================================================================
    genes = list(tr.gene_names[j])
    cat, cont = tr.repr_.cat[j], tr.repr_.cont[j]
    cat_names, cont_names = list(tr.repr_.cat_names), list(tr.repr_.cont_names)
    fields = cat_names + cont_names
    _head(fig, Y["C"], "C", f"The drug: {st.dlab(drug)}, {len(genes)} gene "
          f"tokens, one per target gene", st.DRUG)

    xs = [0.118 + i * 0.0867 for i in range(len(fields))]
    fig.text(xs[0], _ty(Y["fieldcap"]), f"{len(cat_names)} categorical fields, "
             f"each an index into a learned embedding", fontsize=7.8,
             color=st.DRUG, va="top")
    fig.text(xs[len(cat_names)], _ty(Y["fieldcap"]),
             f"{len(cont_names)} continuous fields", fontsize=7.8,
             color=st.DRUG, va="top")
    for i, name in enumerate(fields):
        fig.text(xs[i], _ty(Y["fields"]), st.FIELD_LABEL[name], fontsize=7.4,
                 color=st.N["ink2"], va="top", linespacing=1.3)
    _rule(fig, LEFT, RIGHT, Y["rule1"], st.N["axis"])
    for t, gene in enumerate(genes):
        top = Y["gene0"] + t * Y["gene_h"]
        fig.text(LEFT, _ty(top), gene, fontsize=9.5, color=st.DRUG, va="top",
                 fontweight="bold")
        for i, name in enumerate(fields):
            v = (_cat_value(tr, name, int(cat[t, i])) if i < len(cat_names)
                 else _num(cont[t, i - len(cat_names)]))
            fig.text(xs[i], _ty(top), textwrap.fill(v, 17), fontsize=7.6,
                     color=st.N["ink"], va="top", linespacing=1.3)
    rule2 = Y["gene0"] + len(genes) * Y["gene_h"]
    _rule(fig, LEFT, RIGHT, rule2)

    chem = tr.repr_.ctx_cont[j]
    _note(fig, rule2 + Y["ctx_lab"], "drug context,\nadded to every\ngene token",
          fs=7.8)
    fig.text(xs[0], _ty(rule2 + Y["ctx_lab"]), "class", fontsize=7.4,
             color=st.N["ink2"], va="top")
    fig.text(xs[0], _ty(rule2 + Y["ctx_val"]),
             ft.CLASSES[int(tr.repr_.ctx_cat[j])], fontsize=8.4,
             color=st.N["ink"], va="top")
    fig.text(xs[2], _ty(rule2 + Y["ctx_lab"]), "chemistry z-scores",
             fontsize=7.4, color=st.N["ink2"], va="top")
    fig.text(xs[2], _ty(rule2 + Y["ctx_val"]),
             "      ".join(f"{n} {v:+.2f}" for n, v in zip(ft.CHEM_NAMES, chem)),
             fontsize=8.4, color=st.N["ink"], va="top")
    _rule(fig, LEFT, RIGHT, rule2 + Y["rule3"])

    tower = tr.net.drug_tower
    dl, dh, df = _enc(tower.encoder)
    dt = int(tower.d_tower)
    _note(fig, rule2 + Y["recipe"],
          f"gene token  =  sum of {len(cat_names)} field embeddings  +  "
          f"Linear({len(cont_names)} -> {dt})  +  "
          f"Linear({dt + len(chem)} -> {dt}) for the drug context\n"
          f"then LayerNorm, {dl} layer x {dh} heads, FF {df}, masked mean over "
          f"the {len(genes)} gene tokens, Linear({dt} -> {dm})")
    utop, uh = rule2 + Y["u"], Y["u_h"]
    ax_u = _band_ax(fig, utop, uh)
    st.heat(ax_u, u.reshape(1, -1), st.DIV_DRUG).set_clim(-ulim, ulim)
    _rowlab(fig, utop, uh, f"u_d   ({dm})")
    _cbar(fig, CB, utop, uh, st.DIV_DRUG, -ulim, ulim, [-ulim, 0, ulim],
          [f"{-ulim:.1f}", "0", f"{ulim:.1f}"], fs=6.0)

    # =========================================================================
    # D  FiLM and the readout
    # =========================================================================
    _head(fig, Y["D"], "D", f"FiLM and the readout, for {st.dlab(drug)}",
          st.DRUG)
    _note(fig, Y["D_note"],
          f"Linear({dm} -> {2 * dm}) on u_d, split in two\n"
          f"z'  =  z x (1 + gamma_d)  +  beta_d\n"
          f"all {L} locus rows share one gamma_d and one beta_d")

    sh = Y["strip_h"]
    ax_g = _band_ax(fig, Y["gamma"], sh)
    st.heat(ax_g, gam.reshape(1, -1), st.DIV_DRUG).set_clim(1 - glim, 1 + glim)
    _rowlab(fig, Y["gamma"], sh, "1 + gamma_d")
    _cbar(fig, CB, Y["gamma"], sh, st.DIV_DRUG, 1 - glim, 1 + glim,
          [1 - glim, 1, 1 + glim],
          [f"{1 - glim:.2f}", "1.00", f"{1 + glim:.2f}"], fs=6.0)

    ax_b = _band_ax(fig, Y["beta"], sh)
    st.heat(ax_b, bet.reshape(1, -1), st.DIV_DRUG).set_clim(-blim, blim)
    _rowlab(fig, Y["beta"], sh, "beta_d")
    _cbar(fig, CB, Y["beta"], sh, st.DIV_DRUG, -blim, blim, [-blim, 0, blim],
          [f"{-blim:.2f}", "0", f"{blim:.2f}"], fs=6.0)

    # the example locus row, before and after the rescale
    ltop, lh = Y["line"], Y["line_h"]
    ax_p = _band_ax(fig, ltop, lh)
    ch = np.arange(dm)
    ax_p.plot(ch, z[li], color=st.GENO, lw=0.95, label=f"z, {loci[li]} row")
    ax_p.plot(ch, zp[li], color=st.DRUG, lw=0.95, label=f"z', {loci[li]} row")
    ax_p.set_xlim(-0.5, dm - 0.5)
    ax_p.set_ylabel("value", fontsize=8.0, labelpad=2)
    ax_p.set_xticks(range(0, dm, 16))
    ax_p.tick_params(labelsize=7.2, length=1.8, pad=1.6, colors=st.N["ink2"])
    st.tidy(ax_p)
    for sp in ("left", "bottom"):
        ax_p.spines[sp].set_color(st.N["axis"])
    ax_p.legend(fontsize=8.0, loc="upper left", ncol=2, handlelength=1.5,
                columnspacing=1.4, borderaxespad=0.2, bbox_to_anchor=(0.0, 1.20))
    # clear of the axes' own ylabel and tick labels, which sit at BAND[0]
    fig.text(0.292, _ty(ltop + lh / 2.0), f"z and z',\n{loci[li]} row",
             fontsize=8.5, va="center", ha="right", color=st.N["ink"],
             linespacing=1.4)

    # z', with the readout attention on its rows
    zptop = Y["zp"]
    ax_zp = _band_ax(fig, zptop, zh)
    st.heat(ax_zp, zp, st.DIV_DRUG, rows=loci, every=16,
            fs=6.8).set_clim(-zlim, zlim)
    _blockname(fig, zptop - 0.32, f"z'   ({L} x {dm})")
    _cbar(fig, CB, zptop, zh, st.DIV_DRUG, -zlim, zlim, [-zlim, 0, zlim],
          [f"{-zlim:.1f}", "0", f"{zlim:.1f}"])

    ax_a = _ax(fig, ATT, zptop, ATTW, zh)
    amax = float(attn.max())
    st.heat(ax_a, attn.reshape(-1, 1), st.SEQ_DRUG).set_clim(0.0, amax)
    # the weights are near zero off katG, so the strip needs an edge to read
    # as a 19-row tensor rather than as blank page
    ax_a.add_patch(Rectangle((-0.5, -0.5), 1, L, fill=False,
                             ec=st.N["axis"], lw=0.7, zorder=6))
    _cbar(fig, ATT + ATTW + 0.005, zptop, zh, st.SEQ_DRUG, 0.0, amax,
          [0.0, amax], ["0", f"{amax:.3f}"], w=0.0065, fs=6.0)
    fig.text(ATT + ATTW / 2, _ty(zptop - 0.10), "readout\nattention",
             fontsize=8.0, color=st.N["ink"], va="bottom", ha="center",
             linespacing=1.3)

    fl, fh_, ff = _enc(tr.net.geno.fusion)
    _note(fig, zptop + 0.06, x=TXT, text=(
        f"stage 2, across-locus\ntransformer\n{fl} layers, {fh_} heads, "
        f"FF {ff}\n\nreadout: one query\nq_d = Linear(u_d)\nx {L} keys, "
        f"{int(tr.net.geno.pool_attn.num_heads)} heads,\nthen LayerNorm and\n"
        f"{dm} -> {int(tr.net.geno.fc1.out_features)} -> 1"))
    fig.text(TXT, _ty(zptop + 1.74),
             f"logit  {tr.logits[j]:+.3f}\nP(S)   {tr.p_s[j]:.4f}\n"
             f"phenotype  {_pheno(tr.y[j])}",
             fontsize=10.5, color=st.N["ink"], va="top", linespacing=1.7)
    _arrow(fig, (ATT + ATTW + 0.022, _ty(zptop + 1.30)),
           (TXT - 0.006, _ty(zptop + 1.66)), st.DRUG)

    # =========================================================================
    # E  the eleven drugs
    # =========================================================================
    _head(fig, Y["E"], "E",
          f"The same z, {D} drug vectors, {D} rescales, {D} logits", st.DRUG)
    mtop, mh = Y["mat"], Y["mat_h"]
    ax_G = _band_ax(fig, mtop, mh)
    st.heat(ax_G, 1.0 + tr.gamma, st.DIV_DRUG, every=16,
            fs=7.2).set_clim(1 - glim, 1 + glim)
    for yy in range(D + 1):
        ax_G.axhline(yy - 0.5, color="white", lw=0.6)
    ax_G.add_patch(Rectangle((-0.5, j - 0.5), dm, 1, fill=False,
                             ec=st.N["ink"], lw=1.3, zorder=6))
    ax_G.set_xlabel("d_model channel", fontsize=8.5, labelpad=4)
    _blockname(fig, mtop - 0.32, f"1 + gamma_d   ({D} x {dm})")
    _cbar(fig, CB, mtop, mh, st.DIV_DRUG, 1 - glim, 1 + glim,
          [1 - glim, 1, 1 + glim],
          [f"{1 - glim:.2f}", "1.00", f"{1 + glim:.2f}"])

    for x, h, ha in ((LEFT, "drug", "left"), (0.150, "target genes", "left"),
                     (0.858, "logit", "right"), (0.908, "P(S)", "right"),
                     (0.918, "phenotype", "left")):
        fig.text(x, _ty(mtop - 0.32), h, fontsize=7.8, color=st.N["ink2"],
                 va="top", ha=ha)
    rh = mh / D
    for i, d in enumerate(tr.drugs):
        top = mtop + (i + 0.5) * rh
        bold = "bold" if i == j else "normal"
        col = st.N["ink"] if i == j else st.N["ink2"]
        fig.text(LEFT, _ty(top), st.dlab(d), fontsize=8.2, va="center",
                 color=col, fontweight=bold)
        fig.text(0.150, _ty(top), ", ".join(tr.gene_names[i]), fontsize=7.8,
                 va="center", color=col)
        fig.text(0.858, _ty(top), f"{tr.logits[i]:+.3f}", fontsize=8.2,
                 va="center", ha="right", color=col, fontweight=bold)
        fig.text(0.908, _ty(top), f"{tr.p_s[i]:.4f}", fontsize=8.2,
                 va="center", ha="right", color=col, fontweight=bold)
        fig.text(0.918, _ty(top), _pheno(tr.y[i]), fontsize=8.2, va="center",
                 ha="left", style="normal" if tr.labelled[i] else "italic",
                 color=st.N["ink"] if tr.labelled[i] else st.N["muted"])

    # ---- the two rates -------------------------------------------------------
    _bracket(fig, 1.50, ztop + zh + 0.05, "computed once per isolate", st.GENO)
    _bracket(fig, 7.88, mtop + mh, f"recomputed for each of the {D} drugs",
             st.DRUG)
    return fig


_DRAW = {"arch_t_worked": _draw_worked}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](T.load() if tr is None else tr)


def main():
    tr = T.load()
    f = facts(tr)
    print(f"{f['run']}  arm {f['arm']}  {f['drug_repr']}  "
          f"{st.fmt_params(f['n_params'])} parameters  "
          f"page {f['figsize_in'][0]} x {f['figsize_in'][1]} in")
    print(f"isolate {f['isolate']}: {f['changed_positions']} changed positions "
          f"in {f['n_loci_changed']} of {f['n_loci']} loci; slots "
          f"{f['slots']}")
    print(f"  per locus {f['changed_positions_per_locus']}")
    print(f"example slot: {f['example_slot']['locus']} slot "
          f"{f['example_slot']['slot']}, {f['example_slot']['label']}")
    for k, v in f["example_slot"]["nonzero_channels"].items():
        print(f"    {k:<28s} {v:+.4f}")
    print(f"{f['drug']}: gene tokens {f['gene_tokens'][f['drug']]}, class "
          f"{f['drug_class'][f['drug']]}")
    print(f"  chemistry z {f['chem_z']}")
    print(f"  gain {f['film']['gain_min']:.3f} .. {f['film']['gain_max']:.3f} "
          f"({f['film']['gain_below_one']} of {f['d_model']} channels below 1)"
          f", |beta| max {f['film']['beta_abs_max']:.3f}, "
          f"|z' - z| max on the {f['example_slot']['locus']} row "
          f"{f['example_row_abs_change']:.3f}")
    print(f"  readout attends {f['attention_top_locus']} most; "
          f"{f['example_slot']['locus']} gets "
          f"{f['attention_on_example_locus']:.3f}")
    print(f"  gain over all drugs {f['gain_range_over_drugs'][0]:.3f} .. "
          f"{f['gain_range_over_drugs'][1]:.3f}")
    for d in f["logits"]:
        print(f"  {d:<16s} logit {f['logits'][d]:+.3f}  "
              f"P(S) {f['p_s'][d]:.4f}  {f['phenotype'][d]}")
    print(f"  {f['n_labelled']} of {f['n_drugs']} drugs labelled: "
          f"{', '.join(f['labelled_drugs'])}")
    print(f"traced P(S) == {f['pred_csv']} to {f['p_s_vs_saved_max_abs']:.2e}; "
          f"trace == net.forward to {f['trace_vs_forward_max_abs']:.2e}")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
