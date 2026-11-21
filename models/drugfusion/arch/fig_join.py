"""Two figures: where the drug meets the genotype in arm A3.

    python -m models.drugfusion.arch.fig_join        # via job.sbatch

`arch_t_film`
    the join itself, `z' = (1 + gamma_d) * z + beta_d`, as the real numbers of
    one forward pass: the FiLM parameters of all eleven drugs, one drug's two
    128-wide strips drawn column-aligned directly over the locus-vector matrix
    they modify, the move `z' - z` that two different drugs make to the same
    isolate, and one locus row of `z` and `z'` plotted channel by channel.

`arch_t_readout`
    the other side of the join: the stage-2 output, the readout attention of one
    query per drug over the nineteen locus keys with each drug's target loci
    outlined, and the outcome row -- logit, P(S), the run's own saved P(S), and
    the phenotype as it actually is, three of eleven drugs labelled.

Everything is read from `trace.load()`: the trained canonical checkpoint and one
real isolate. Colour carries the side a tensor belongs to -- `z` is the genotype
tower's output and is copper; `gamma`, `beta`, `z'`, the stage-2 output and the
attention are all conditioned on the drug and are dusty pink.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T

STEMS = ("arch_t_film", "arch_t_readout")

#: how a phenotype cell is drawn. `y` is 0 = R, 1 = S, -1 = no label, and an
#: unlabelled drug is drawn as unlabelled rather than dropped or guessed.
PHENO = {0.0: "R", 1.0: "S"}
UNLABELLED = "no label"


#: colour-range percentile: a handful of extreme channels otherwise set the
#: scale and leave every other cell near white. Cells beyond it saturate.
PCT = 99.5


def _clim(*mats, pct=PCT):
    """One symmetric colour range over several matrices, so they compare."""
    a = np.concatenate([np.abs(np.asarray(m, float)).ravel() for m in mats])
    v = float(np.nanpercentile(a, pct)) or float(np.nanmax(a)) or 1.0
    return -v, v


def _cbar(fig, im, cax, label, fs=6.4):
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fs, length=0)
    cb.set_label(label, fontsize=fs + 0.8)
    return cb


def _target_idx(tr, drug):
    return [tr.loci.index(l) for l in tr.targets[drug]]


def _example_locus(tr, j):
    """The index of the drug's own target locus its readout attends most.

    For ISONIAZID this is katG and for RIFAMPICIN rpoB; both are chosen from the
    trace, not typed in.
    """
    return max(_target_idx(tr, tr.drugs[j]), key=lambda i: float(tr.attn[j, i]))


def _col_block(ax, headers, xs, rows, fs=8.0):
    """A column of per-drug numbers on the shared drug axis, as `fig_variants`
    draws its statistics: x in axes coordinates, y in data (row) coordinates."""
    for x, h in zip(xs, headers):
        ax.text(x, -0.75, h, ha="right", va="bottom", fontsize=7.4,
                color=st.N["ink2"], transform=ax.get_yaxis_transform())
    for i, vals in enumerate(rows):
        for x, (v, col, weight) in zip(xs, vals):
            ax.text(x, i, v, ha="right", va="center", fontsize=fs,
                    family="monospace", color=col, fontweight=weight,
                    transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(labelleft=False, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number the prose around these two figures may print.

    All of it comes from one forward pass of the trained canonical model on one
    isolate, so every quantity here is that pair, never an average over a test
    set. `attn` is the readout attention averaged over the pooling heads.
    """
    tr = T.load() if tr is None else tr
    z = tr.z[0]
    L, d = z.shape
    g1 = 1.0 + tr.gamma
    nz = float(np.linalg.norm(z))

    film = {}
    for k, dr in enumerate(tr.drugs):
        dz = tr.z_prime[k] - z
        film[dr] = {
            "scale_min": float(g1[k].min()), "scale_max": float(g1[k].max()),
            "scale_mean": float(g1[k].mean()), "scale_sd": float(g1[k].std(ddof=1)),
            # a channel with 1 + gamma < 0 has its sign reversed by the drug
            "n_channels_scale_negative": int((g1[k] < 0).sum()),
            "shift_min": float(tr.beta[k].min()), "shift_max": float(tr.beta[k].max()),
            "shift_mean": float(tr.beta[k].mean()), "shift_sd": float(tr.beta[k].std(ddof=1)),
            "rel_move_of_z": float(np.linalg.norm(dz) / nz),
            "largest_moved_locus": tr.loci[int(np.linalg.norm(dz, axis=1).argmax())],
        }

    # how much the eleven drugs' FiLM parameters differ from each other
    def _cos(M):
        U = M / np.linalg.norm(M, axis=1, keepdims=True)
        C = U @ U.T
        off = C[~np.eye(len(M), dtype=bool)]
        return {"min": float(off.min()), "max": float(off.max()),
                "mean": float(off.mean()),
                f"{tr.drugs[tr.j]}_vs_{tr.drugs[tr.j2]}": float(C[tr.j, tr.j2])}

    rows = {}
    for k, dr in enumerate(tr.drugs):
        tgt = _target_idx(tr, dr)
        top = int(tr.attn[k].argmax())
        rows[dr] = {
            "top_locus": tr.loci[top], "top_weight": float(tr.attn[k, top]),
            "top_locus_is_a_target": tr.loci[top] in tr.targets[dr],
            "target_loci": list(tr.targets[dr]),
            "attention_on_target_loci": float(tr.attn[k, tgt].sum()),
            "uniform_share_of_targets": len(tgt) / L,
            "attention_on_target_loci_over_uniform":
                float(tr.attn[k, tgt].sum()) / (len(tgt) / L),
            "logit": float(tr.logits[k]), "p_s": float(tr.p_s[k]),
            "p_s_saved": float(tr.p_s_saved[k]),
            "phenotype": PHENO.get(float(tr.y[k])),
        }

    ex = {}
    for k in (tr.j, tr.j2):
        li = _example_locus(tr, k)
        row, rowp = z[li], tr.z_prime[k][li]
        c = int(np.abs(rowp - row).argmax())
        ex[tr.drugs[k]] = {
            "locus": tr.loci[li], "n_channels": int(d),
            "largest_change_channel": c,
            "z_at_that_channel": float(row[c]), "z_prime_at_that_channel": float(rowp[c]),
            "n_channels_sign_changed": int((np.sign(row) != np.sign(rowp)).sum()),
            "rel_move_of_this_row": float(np.linalg.norm(rowp - row) / np.linalg.norm(row)),
        }

    lab = [dr for k, dr in enumerate(tr.drugs) if tr.labelled[k]]
    return {
        "run": T.RUN, "isolate": tr.isolate, "arm": tr.net.arm,
        "film_is": "z' = (1 + gamma_d) * z + beta_d, elementwise over the "
                   f"{d} channels of every one of the {L} locus vectors",
        "rate": "once per (isolate, drug) pair",
        "d_model": int(d), "n_loci": int(L), "n_drugs": len(tr.drugs),
        "film_params": int(sum(p.numel() for p in tr.net.film.parameters())),
        "q_proj_params": int(sum(p.numel() for p in tr.net.q_proj.parameters())),
        "readout_heads": int(tr.net.geno.pool_attn.num_heads),
        "attn_is": "readout cross-attention of one query per drug over the "
                   f"{L} locus keys, averaged over the pooling heads",
        "film": film,
        "film_scale_cosine_across_drugs": _cos(tr.gamma),
        "film_shift_cosine_across_drugs": _cos(tr.beta),
        "example_rows": ex,
        "readout": rows,
        "attention_top_locus": {dr: r["top_locus"] for dr, r in rows.items()},
        "drugs_whose_top_locus_is_not_a_target":
            [dr for dr, r in rows.items() if not r["top_locus_is_a_target"]],
        "labelled_drugs": lab,
        "n_labelled": int(tr.labelled.sum()),
        "phenotype": {dr: rows[dr]["phenotype"] for dr in tr.drugs},
        "p_s_vs_saved_max_abs": float(np.abs(tr.p_s - tr.p_s_saved).max()),
        "p_s_space": tr.audit["p_s_space"],
    }


# ---- figure 1: the FiLM join -------------------------------------------------
def _draw_film(tr):
    j, j2 = tr.j, tr.j2
    d1, d2 = tr.drugs[j], tr.drugs[j2]
    z = tr.z[0]
    L, d = z.shape
    g1 = 1.0 + tr.gamma
    rows_d = [st.dlab(x) for x in tr.drugs]
    xlab = f"channel of the locus vector (d = {d})"

    fig = plt.figure(figsize=(14.8, 11.6))
    outer = GridSpec(3, 2, width_ratios=[1.04, 1.0], height_ratios=[1.0, 0.95, 1.0],
                     hspace=0.52, wspace=0.30, figure=fig)

    # ---- A: the FiLM parameters of every drug --------------------------------
    gA = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], hspace=0.62)
    axg, axb = fig.add_subplot(gA[0]), fig.add_subplot(gA[1])
    st.heat(axg, g1, st.DIV_DRUG, rows=rows_d, vcenter=True, every=16,
            cbar=True, label="1 + γ", fs=7.2)
    st.panel(axg, "A", f"FiLM scale 1 + γ, {len(tr.drugs)} drugs × {d} channels")
    st.heat(axb, tr.beta, st.DIV_DRUG, rows=rows_d, vcenter=True, every=16,
            cbar=True, label="β", fs=7.2)
    axb.set_title(f"FiLM shift β, {len(tr.drugs)} drugs × {d} channels")
    axb.set_xlabel(xlab, fontsize=8)

    # ---- B: one drug's strips, column-aligned over the matrix they modify ----
    # The colourbars live in their own gridspec column so that every matrix axes
    # keeps the identical left and right edge: a `colorbar(ax=...)` would steal
    # width from the axes it belongs to and break the column alignment that is
    # the whole point of this panel.
    gB = GridSpecFromSubplotSpec(4, 2, subplot_spec=outer[:, 1],
                                 height_ratios=[1, 1, 19, 19],
                                 width_ratios=[1, 0.032], hspace=0.07, wspace=0.018)
    axB = [fig.add_subplot(gB[i, 0]) for i in range(4)]
    caxB = [fig.add_subplot(gB[i, 1]) for i in range(4)]
    zp = tr.z_prime[j]
    lo, hi = _clim(z, zp)
    ims = [st.heat(axB[0], g1[j:j + 1], st.DIV_DRUG, rows=["1 + γ"], vcenter=True, fs=8),
           st.heat(axB[1], tr.beta[j:j + 1], st.DIV_DRUG, rows=["β"], vcenter=True, fs=8),
           st.heat(axB[2], z, st.DIV_GENO, rows=tr.loci, fs=6.6),
           st.heat(axB[3], zp, st.DIV_DRUG, rows=tr.loci, every=16, fs=6.6)]
    ims[2].set_clim(lo, hi)
    ims[3].set_clim(lo, hi)
    for im, cax, lab in zip(ims, caxB, ("1 + γ", "β", "z", "z′")):
        _cbar(fig, im, cax, lab)
    axB[2].set_ylabel(f"z\n{L} × {d}", rotation=0, labelpad=24, fontsize=9.5,
                      linespacing=1.5)
    axB[3].set_ylabel(f"z′\n{L} × {d}", rotation=0, labelpad=24, fontsize=9.5,
                      linespacing=1.5)
    axB[3].set_xlabel(xlab, fontsize=8)
    st.panel(axB[0], "B", f"{st.dlab(d1)}: z′ = (1 + γ) ⊙ z + β", dy=1.15)

    # ---- C: the move two drugs make to the same isolate ----------------------
    gC = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1, 0],
                                 width_ratios=[1, 1, 0.042], wspace=0.10)
    ax1, ax2, caxc = (fig.add_subplot(gC[0]), fig.add_subplot(gC[1]),
                      fig.add_subplot(gC[2]))
    D1, D2 = tr.z_prime[j] - z, tr.z_prime[j2] - z
    lo2, hi2 = _clim(D1, D2)
    im1 = st.heat(ax1, D1, st.DIV_DRUG, rows=tr.loci, every=32, fs=6.6)
    im2 = st.heat(ax2, D2, st.DIV_DRUG, every=32, fs=6.6)
    im1.set_clim(lo2, hi2)
    im2.set_clim(lo2, hi2)
    _cbar(fig, im2, caxc, "z′ − z")
    st.panel(ax1, "C", f"z′ − z: {st.dlab(d1)}")
    ax2.set_title(f"z′ − z: {st.dlab(d2)}")
    for ax in (ax1, ax2):
        ax.set_xlabel(xlab, fontsize=8)

    # ---- D: one locus row, channel by channel --------------------------------
    gD = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2, 0], hspace=0.62)
    for n, (k, letter) in enumerate(((j, "D"), (j2, "E"))):
        ax = fig.add_subplot(gD[n])
        li = _example_locus(tr, k)
        ax.axhline(0, color=st.N["axis"], lw=0.7, zorder=1)
        ax.plot(z[li], color=st.N["muted"], lw=1.0, zorder=2, label="z")
        ax.plot(tr.z_prime[k][li], color=st.DRUG, lw=1.2, zorder=3, label="z′")
        ax.set_xlim(0, d - 1)
        ax.set_xticks(range(0, d, 16))
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel("value", fontsize=8)
        st.tidy(ax, grid="y")
        ax.legend(ncol=2, fontsize=8, loc="upper right", handlelength=1.4)
        st.panel(ax, letter,
                 f"{tr.loci[li]} locus vector before and after FiLM: "
                 f"{st.dlab(tr.drugs[k])}")
    fig.subplots_adjust(left=0.085, right=0.965, top=0.945, bottom=0.055)
    return fig


# ---- figure 2: the readout ---------------------------------------------------
def _draw_readout(tr):
    j, j2 = tr.j, tr.j2
    L, d = tr.z[0].shape
    nD = len(tr.drugs)
    y = np.arange(nD)
    rows_d = [st.dlab(x) for x in tr.drugs]
    heads = int(tr.net.geno.pool_attn.num_heads)
    dmax = float(np.abs(tr.p_s - tr.p_s_saved).max())

    fig = plt.figure(figsize=(15.0, 9.8))
    outer = GridSpec(2, 1, height_ratios=[1.0, 1.30], hspace=0.40, figure=fig)

    # ---- A: the stage-2 output, for the same two drugs as the FiLM figure ----
    gA = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0],
                                 width_ratios=[1, 1, 0.030], wspace=0.07)
    ax1, ax2, caxa = (fig.add_subplot(gA[0]), fig.add_subplot(gA[1]),
                      fig.add_subplot(gA[2]))
    F1, F2 = tr.fused[j], tr.fused[j2]
    lo, hi = _clim(F1, F2)
    im1 = st.heat(ax1, F1, st.DIV_DRUG, rows=tr.loci, every=16, fs=6.6)
    im2 = st.heat(ax2, F2, st.DIV_DRUG, every=16, fs=6.6)
    im1.set_clim(lo, hi)
    im2.set_clim(lo, hi)
    _cbar(fig, im2, caxa, "stage-2 output")
    st.panel(ax1, "A", f"Stage-2 output, {L} loci × {d} channels: "
                       f"{st.dlab(tr.drugs[j])}")
    ax2.set_title(f"Stage-2 output: {st.dlab(tr.drugs[j2])}")
    for ax in (ax1, ax2):
        ax.set_xlabel(f"channel of the locus vector (d = {d})", fontsize=8)

    # ---- B-D: one query per drug over 19 locus keys, through to the logit ----
    gB = GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1],
                                 width_ratios=[6.4, 0.11, 2.2, 2.6, 0.95, 1.30],
                                 wspace=0.11)
    axa = fig.add_subplot(gB[0])
    caxb = fig.add_subplot(gB[1])
    axm = fig.add_subplot(gB[2], sharey=axa)
    axp = fig.add_subplot(gB[3], sharey=axa)
    axn = fig.add_subplot(gB[4], sharey=axa)
    axy = fig.add_subplot(gB[5], sharey=axa)

    ima = st.heat(axa, tr.attn, st.SEQ_DRUG, rows=rows_d, cols=tr.loci, rot=90, fs=8)
    # the name goes above the bar, not beside it: the axes to its right is drawn
    # after it and paints over anything in the usual label position
    _cbar(fig, ima, caxb, "")
    caxb.set_title("attention\nweight", fontsize=7.2, loc="center",
                   fontweight="normal", color=st.N["ink2"], pad=5)
    for i, dr in enumerate(tr.drugs):                 # each drug's target loci
        for c in _target_idx(tr, dr):
            axa.add_patch(Rectangle((c - .5, i - .5), 1, 1, fill=False,
                                    edgecolor=st.N["ink"], lw=1.3, zorder=6))
        # the row's own maximum, which the shared colour scale leaves pale for
        # the drugs whose attention is spread
        axa.plot(int(tr.attn[i].argmax()), i, ls="none", marker="o", ms=4.4,
                 mfc=st.N["ink"], mec=st.N["surface"], mew=0.9, zorder=7)
    axa.set_xlabel("locus key", fontsize=9)
    st.panel(axa, "B", f"Readout attention, {nD} drugs × {L} loci, "
                       f"mean over {heads} heads")

    # attention mass the drug puts on its own target loci
    mass = np.array([float(tr.attn[i, _target_idx(tr, dr)].sum())
                     for i, dr in enumerate(tr.drugs)])
    unif = np.array([len(tr.targets[dr]) / L for dr in tr.drugs])
    axm.barh(y, mass, 0.62, color=st.DRUG, zorder=3)
    axm.plot(unif, y, ls="none", marker="|", ms=11, mew=1.4, color=st.N["ink2"],
             zorder=4, label=f"uniform share of {L} loci")
    axm.set_xlim(0, max(float(mass.max()), float(unif.max())) * 1.34)
    for i, v in enumerate(mass):
        axm.text(v * 1.04 + 0.004, i, f"{v:.2f}", va="center", ha="left",
                 fontsize=7.6, color=st.N["ink"])
    axm.set_xlabel("attention mass on\nthe drug's target loci", fontsize=8)
    axm.tick_params(labelleft=False, axis="y", length=0)
    st.tidy(axm, spines=("top", "right", "left"), grid="x")
    axm.set_title("Target loci", fontsize=9.6)

    # the outcome: P(S) of this pass, and the run's own saved P(S)
    axp.barh(y, tr.p_s, 0.62, color=st.DRUG, zorder=3)
    axp.plot(tr.p_s_saved, y, ls="none", marker="o", ms=4.2, mfc="none",
             mec=st.N["ink"], mew=1.0, zorder=5,
             label=f"saved test prediction (max |Δ| {dmax:.1e})")
    axp.set_xlim(0, 1.0)
    axp.set_xticks([0, 0.5, 1.0])
    for i, v in enumerate(tr.p_s):
        inside = v > 0.5
        axp.text(v - 0.03 if inside else v + 0.03, i, f"{v:.4f}", va="center",
                 ha="right" if inside else "left", fontsize=7.6,
                 color=st.N["surface"] if inside else st.N["ink"], zorder=6)
    axp.set_xlabel("P(S) = sigmoid(logit)", fontsize=8)
    axp.tick_params(labelleft=False, axis="y", length=0)
    st.tidy(axp, spines=("top", "right", "left"), grid="x")
    axp.set_title("P(susceptible)", fontsize=9.6)

    # the logit, and the phenotype as it actually is
    ink, ink2, mut = st.N["ink"], st.N["ink2"], st.N["muted"]
    _col_block(axn, ["logit"], [0.95],
               [[(f"{v:+.3f}", ink, "normal")] for v in tr.logits])
    _col_block(axy, ["phenotype"], [0.86],
               [[(PHENO.get(float(v), UNLABELLED),
                  ink if float(v) in PHENO else mut,
                  "bold" if float(v) in PHENO else "normal")] for v in tr.y])
    axy.set_xlabel(f"{int(tr.labelled.sum())} of {nD} drugs labelled", fontsize=8)
    axa.set_ylim(nD - 0.5, -0.5)

    fig.legend(handles=[
        Patch(facecolor="none", edgecolor=ink, lw=1.3, label="target locus of the drug"),
        Line2D([], [], ls="none", marker="o", ms=4.4, mfc=ink, mec=st.N["surface"],
               mew=0.9, label="most-attended locus"),
        Line2D([], [], ls="none", marker="|", ms=11, mew=1.4, color=ink2,
               label=f"uniform share of {L} loci"),
        Line2D([], [], ls="none", marker="o", ms=4.2, mfc="none", mec=ink, mew=1.0,
               label=f"saved test prediction (max |Δ| {dmax:.1e})")],
        loc="lower left", bbox_to_anchor=(0.085, 0.005), ncol=4, fontsize=8.4,
        handlelength=1.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.945, bottom=0.085)
    return fig


_DRAW = {"arch_t_film": _draw_film, "arch_t_readout": _draw_readout}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](T.load() if tr is None else tr)


def main():
    tr = T.load()
    f = facts(tr)
    P = print
    P(f"{f['arm']} ({f['run']}), isolate {f['isolate']}: the join")
    P(f"  FiLM {st.fmt_params(f['film_params'])} params, q_proj "
      f"{st.fmt_params(f['q_proj_params'])}, {f['readout_heads']} readout heads, "
      f"{f['rate']}")
    P(f"  {f['film_is']}")
    P("")
    P(f"  {'drug':<16s} {'1+γ range':>16s} {'1+γ<0':>6s} {'β range':>16s} "
      f"{'‖z′−z‖/‖z‖':>11s} {'moved most':>11s}")
    for dr in tr.drugs:
        v = f["film"][dr]
        scale = f"{v['scale_min']:+.2f} .. {v['scale_max']:+.2f}"
        shift = f"{v['shift_min']:+.2f} .. {v['shift_max']:+.2f}"
        P(f"  {dr:<16s} {scale:>16s} {v['n_channels_scale_negative']:>6d} "
          f"{shift:>16s} {v['rel_move_of_z']:>11.3f} "
          f"{v['largest_moved_locus']:>11s}")
    P(f"  cosine between drugs' γ: {f['film_scale_cosine_across_drugs']}")
    P(f"  cosine between drugs' β: {f['film_shift_cosine_across_drugs']}")
    for dr, v in f["example_rows"].items():
        P(f"  {dr} {v['locus']}: largest change at channel {v['largest_change_channel']}, "
          f"{v['z_at_that_channel']:+.3f} -> {v['z_prime_at_that_channel']:+.3f}; "
          f"{v['n_channels_sign_changed']} of {v['n_channels']} channels change sign; "
          f"row moves {v['rel_move_of_this_row']:.3f} of its norm")
    P("")
    P(f"  {'drug':<16s} {'top locus':>10s} {'w':>6s} {'target?':>8s} "
      f"{'on targets':>11s} {'uniform':>8s} {'logit':>8s} {'P(S)':>8s} "
      f"{'saved':>8s} {'label':>9s}")
    for dr in tr.drugs:
        r = f["readout"][dr]
        P(f"  {dr:<16s} {r['top_locus']:>10s} {r['top_weight']:>6.3f} "
          f"{str(r['top_locus_is_a_target']):>8s} "
          f"{r['attention_on_target_loci']:>11.3f} "
          f"{r['uniform_share_of_targets']:>8.3f} {r['logit']:>8.3f} "
          f"{r['p_s']:>8.4f} {r['p_s_saved']:>8.4f} "
          f"{(r['phenotype'] or UNLABELLED):>9s}")
    P(f"  top-attended locus is not a target for: "
      f"{', '.join(f['drugs_whose_top_locus_is_not_a_target']) or 'no drug'}")
    P(f"  labelled: {', '.join(f['labelled_drugs'])} "
      f"({f['n_labelled']} of {f['n_drugs']})")
    P(f"  traced vs saved P(S), max |Δ| {f['p_s_vs_saved_max_abs']:.2e}")
    P("")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
