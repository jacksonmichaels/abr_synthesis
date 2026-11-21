"""One figure: the canonical DrugFusion model on one page, laid out by rate.

    python -m models.drugfusion.arch.fig_overview        # via job.sbatch

`arch_overview`
    the whole of `df_Z_LEAN_L2` (arm A3, `genes_dense`, the three removals) as
    three regions, one per rate:

      1. once per isolate   -- the genotype tokens and stage 1,
      2. once per drug      -- the drug tower, which never sees an isolate,
      3. once per (isolate, drug) pair -- FiLM, stage 2, the readout, the logit.

    The geometry is the statement: stage 1, the 323-slot transformer, sits in
    region 1 with no drug arrow reaching it, and everything the drug conditions
    sits in region 3, drawn as a stack of eleven. That is what dropping the
    binding-site distance channels buys -- with nothing in the genotype token
    indexed by the drug set, stage 1 runs once per isolate and is reused for all
    eleven drugs instead of once per pair.

Every count, shape, vocabulary size and parameter block is read from
`trace.facts()` or off `tr` itself: the slot grid is this isolate's own
occupancy and the gene-token grid each drug's own genes.
"""
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from models.drugfusion import features as ft
from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T

STEMS = ("arch_overview",)

#: the page, and the canvas: one axes, 0-100 in both directions
FIGSIZE = (17.5, 14.6)

#: the three region panels, (x0, y0, x1, y1)
R1 = (1.0, 54.0, 53.0, 94.0)
R2 = (55.0, 54.0, 99.0, 94.0)
R3 = (1.0, 12.0, 99.0, 44.5)
#: the band the two towers hand over in
HANDOVER_Y = (46.6, 52.4)

_G = lambda t: st.SEQ_GENO(t)                                        # noqa: E731
_D = lambda t: st.SEQ_DRUG(t)                                        # noqa: E731


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number this figure draws, so the prose can quote the same ones.

    All of it is `trace.facts()`; the keys added here are the three sums the
    figure itself stands on -- the channel groups add to the token width, the
    slot classes add to the 19 x 17 grid, and the four parameter blocks add to
    the total.
    """
    tr = T.load() if tr is None else tr
    f = T.facts(tr)
    tok, par = f["tokens"], f["params"]
    out = {k: f[k] for k in
           ("run", "arm", "drug_repr", "isolate", "n_drugs", "n_loci",
            "token_width", "channel_groups", "d_model", "max_variants",
            "stage1", "stage2", "drug_transformer", "readout", "drug_tower",
            "tokens", "params", "params_unread_by_A3", "removals", "rates",
            "n_changed_positions", "changed_positions_per_locus")}
    out["slot_classes"] = {"[NULL] summary slot": tok["stage1_null"],
                           "variant token": tok["stage1_variant"],
                           "empty slot": tok["stage1_padding"]}
    out["channel_groups_sum"] = sum(w for _, w in f["channel_groups"])
    out["slot_classes_sum"] = sum(out["slot_classes"].values())
    out["params_sum"] = sum(v for k, v in par.items() if k != "total")
    out["drug_token_slots_used"] = f"{tok['drug_tokens_used']} of {tok['drug_token_slots']}"
    out["stage_token_counts"] = {"stage 1": tok["stage1_slots"], "stage 2": tok["stage2"],
                                 "readout keys": tok["stage2"]}
    out["chem_fields"] = list(ft.CHEM_NAMES)
    assert out["channel_groups_sum"] == f["token_width"], "channel groups miscount"
    assert out["slot_classes_sum"] == tok["stage1_slots"], "slot classes miscount"
    assert out["params_sum"] == par["total"], "parameter blocks miscount"
    assert len(out["chem_fields"]) == f["drug_tower"]["n_chem"]
    return out


# ---- drawing primitives ------------------------------------------------------
def _box(ax, x, y, w, h, fc, ec, lw=1.0, z=3, round_=True, alpha=1.0):
    if round_:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
                           alpha=alpha)
    else:
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
                      zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def _module(ax, x, y, w, h, title, lines, colour, stack=0, fs=7.3, lead=2.15,
            badge=None):
    """A learned module: a filled box in its side's colour, white type.

    `stack` draws that many copies behind it, for a stage that runs once per
    drug rather than once.
    """
    for k in range(stack, 0, -1):
        _box(ax, x + 0.7 * k, y + 0.7 * k, w, h, "white", colour, lw=0.9, z=2)
        _box(ax, x + 0.7 * k, y + 0.7 * k, w, h, colour, colour, lw=0.9, z=2,
             alpha=0.30)
    _box(ax, x, y, w, h, colour, colour, lw=1.0, z=4)
    if badge:
        ax.text(x + w + 0.7 * stack + 0.5, y + h + 0.7 * stack, badge, ha="left",
                va="top", fontsize=8.6, fontweight="bold", color=colour, zorder=5)
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=fs + 1.5,
            fontweight="bold", color="white", zorder=5)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.1 - lead * i, s, ha="center", va="top",
                fontsize=fs, color="white", zorder=5)


def _tensor(ax, x, y, w, h, name, shape, note=None):
    """A tensor: a white box named with its real shape."""
    _box(ax, x, y, w, h, "white", st.N["ink"], lw=1.2, z=4)
    fr = (0.74, 0.46, 0.18) if note else (0.64, 0.32, None)
    ax.text(x + w / 2, y + h * fr[0], name, ha="center", va="center", fontsize=10,
            fontweight="bold", color=st.N["ink"], zorder=5)
    ax.text(x + w / 2, y + h * fr[1], shape, ha="center", va="center",
            fontsize=8.2, family="monospace", color=st.N["ink2"], zorder=5)
    if note:
        ax.text(x + w / 2, y + h * fr[2], note, ha="center", va="center",
                fontsize=7.0, color=st.N["ink2"], zorder=5)


def _arrow(ax, pts, colour, lw=1.3, ls="-", z=6, head=True):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=lw, ls=ls,
            zorder=z, solid_capstyle="round")
    if head:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=z,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.65",
                                    color=colour, lw=lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=13))


def _swatch(ax, x, y, label, fc, ec=None, lw=1.0, fs=7.6, w=1.7, h=1.2):
    _box(ax, x, y - h / 2, w, h, fc, ec or fc, lw=lw, z=4, round_=False)
    ax.text(x + w + 1.0, y, label, ha="left", va="center", fontsize=fs,
            color=st.N["ink"])


def _region(ax, rect, idx, rate, colour, wrap=56):
    """A rate region: a tinted panel, its number, its name, its call count."""
    x0, y0, x1, y1 = rect
    _box(ax, x0, y0, x1 - x0, y1 - y0, colour, colour, lw=1.2, z=0, alpha=0.055)
    _box(ax, x0, y0, x1 - x0, y1 - y0, "none", colour, lw=1.2, z=1)
    ax.text(x0 + 1.5, y1 - 1.5, str(idx), ha="left", va="top", fontsize=15,
            fontweight="bold", color=colour, zorder=5)
    ax.text(x0 + 3.8, y1 - 1.7, rate["rate"], ha="left", va="top", fontsize=12,
            fontweight="bold", color=colour, zorder=5)
    ax.text(x0 + 3.8, y1 - 4.5, textwrap.fill(rate["runs"], wrap), ha="left",
            va="top", fontsize=8.0, color=st.N["ink2"], zorder=5,
            linespacing=1.35)
    ax.text(x1 - 1.6, y1 - 1.7, f"×{rate['calls']}", ha="right", va="top",
            fontsize=12, fontweight="bold", color=colour, zorder=5)


# ---- region 1: once per isolate ----------------------------------------------
def _channel_bar(ax, f, x0, x1, y, h):
    """The genotype token's channels, in their eight named groups."""
    u = (x1 - x0) / f["token_width"]
    x = x0
    for k, (name, w) in enumerate(f["channel_groups"]):
        t = 0.36 + 0.60 * (k / max(len(f["channel_groups"]) - 1, 1))
        _box(ax, x, y, u * w, h, _G(t), "white", lw=0.8, z=4, round_=False)
        lab = st.GROUP_LABEL.get(name, name).replace("\n", " ")
        drop = 1.9 + 2.5 * (k % 2)
        ax.plot([x + u * w / 2] * 2, [y - 0.3, y - drop + 0.45],
                color=st.N["axis"], lw=0.6, zorder=3)
        ax.text(x + u * w / 2, y - drop, f"{lab} {w}", ha="center", va="top",
                fontsize=6.2, color=st.N["ink2"], zorder=5)
        x += u * w


def _slot_grid(ax, tr, f, x0, y0, x1, y1):
    """This isolate's 19 x 17 slot grid; column 0 is the [NULL] summary slot."""
    L, Tn = tr.valid.shape
    cw, ch = (x1 - x0) / Tn, (y1 - y0) / L
    for i in range(L):
        yy = y1 - (i + 1) * ch
        for s in range(Tn):
            occ, null = bool(tr.valid[i, s]), bool(tr.is_null[i, s])
            fc = _G(0.95) if null else (_G(0.60) if occ else "white")
            _box(ax, x0 + s * cw + 0.05, yy + 0.07, cw - 0.10, ch - 0.14, fc,
                 fc if occ else st.N["axis"], lw=0.4, z=3, round_=False)
        ax.text(x0 - 0.7, yy + ch / 2, tr.loci[i], ha="right", va="center",
                fontsize=5.9, zorder=5,
                color=st.N["ink"] if tr.valid[i, 1:].any() else st.N["ink2"])
    ax.plot([x0 + 0.05, x0 + cw - 0.1], [y0 - 0.45] * 2, color=st.N["ink2"], lw=1.0)
    ax.text(x0 + cw / 2, y0 - 1.1, "slot 0", ha="center", va="top", fontsize=6.4,
            color=st.N["ink2"])
    ax.plot([x0 + cw + 0.05, x1 - 0.1], [y0 - 0.45] * 2, color=st.N["ink2"], lw=1.0)
    ax.text(x0 + cw + (x1 - x0 - cw) / 2, y0 - 1.1,
            f"slots 1 to {Tn - 1}   (max_variants {f['max_variants']})",
            ha="center", va="top", fontsize=6.4, color=st.N["ink2"])


def _draw_region1(ax, tr, f):
    x0, y0, x1, y1 = R1
    _region(ax, R1, 1, f["rates"][0], st.GENO, wrap=70)
    d, tok = f["d_model"], f["tokens"]

    # what one token holds
    ax.text(x0 + 4.0, 85.6, "the genotype token", ha="left", va="bottom",
            fontsize=8.8, fontweight="bold", color=st.N["ink"])
    ax.text(x0 + 19.0, 85.7, f"x ({f['n_loci']}, {tok['stage1_slots_per_locus']}, "
            f"{f['token_width']})   {f['token_width']} channels in "
            f"{len(f['channel_groups'])} groups", ha="left", va="bottom",
            fontsize=7.6, family="monospace", color=st.N["ink2"])
    _channel_bar(ax, f, x0 + 4.5, x1 - 2.5, 82.4, 2.6)

    # which slots this isolate fills
    gx0, gx1, gy0, gy1 = x0 + 3.0, x0 + 23.0, 58.6, 74.6
    ax.text(gx0 - 2.0, gy1 + 0.9,
            f"{f['n_loci']} loci × {tok['stage1_slots_per_locus']} slots = "
            f"{tok['stage1_slots']} token slots", ha="left", va="bottom",
            fontsize=8.8, fontweight="bold", color=st.N["ink"])
    _slot_grid(ax, tr, f, gx0, gy0, gx1, gy1)
    for k, (lab, n) in enumerate(f["slot_classes"].items()):
        fc = (_G(0.95), _G(0.60), "white")[k]
        _swatch(ax, 2.0 + 12.0 * k, 56.0, f"{lab}  {n}", fc,
                fc if k < 2 else st.N["axis"], fs=7.0)

    # stage 1
    s1 = f["stage1"]
    mx0, mw, my0, mh = x0 + 27.0, 23.0, 62.0, 11.4
    _module(ax, mx0, my0, mw, mh, "stage 1: within-locus",
            [f"token Linear {f['token_width']} → {d}, + locus codebook",
             f"{s1['layers']} layers, {s1['heads']} heads, FF {s1['dim_ff']}",
             f"{tok['stage1_slots']} slots, {tok['stage1_padding']} masked as padding",
             f"{st.fmt_params(s1['params'])} parameters"], st.GENO, lead=2.05)
    _arrow(ax, [(gx1 + 0.8, my0 + mh / 2), (mx0 - 0.7, my0 + mh / 2)], st.N["ink2"])
    zx = mx0 + mw / 2
    _arrow(ax, [(zx, my0), (zx, HANDOVER_Y[1] + 0.2)], st.GENO)
    return zx


# ---- region 2: once per drug -------------------------------------------------
def _gene_grid(ax, tr, lx, x0, x1, y0, y1):
    """The real gene-token grid: one row per drug, its own genes in its slots."""
    D, G = tr.drug_tok_mask.shape
    rh, cw = (y1 - y0) / D, (x1 - x0) / G
    for i, drug in enumerate(tr.drugs):
        yy = y1 - (i + 1) * rh
        ax.text(lx, yy + rh / 2, st.dlab(drug), ha="right", va="center",
                fontsize=7.0, color=st.N["ink"], zorder=5)
        for g in range(G):
            used = bool(tr.drug_tok_mask[i, g])
            fc = _D(0.52) if used else "white"
            _box(ax, x0 + g * cw + 0.12, yy + 0.14, cw - 0.24, rh - 0.28, fc,
                 fc if used else st.N["axis"], lw=0.7, z=3, round_=False)
            if used:
                ax.text(x0 + (g + 0.5) * cw, yy + rh / 2, tr.gene_names[i][g],
                        ha="center", va="center", fontsize=6.6, color="white",
                        fontweight="bold", zorder=5)


def _field_rows(ax, x0, x1, ytop, rows, fs=6.8, lead=1.95):
    for k, (lab, rhs) in enumerate(rows):
        y = ytop - lead * k
        ax.text(x0, y, lab, ha="left", va="top", fontsize=fs, color=st.N["ink"],
                zorder=5)
        if rhs:
            ax.text(x1, y, rhs, ha="right", va="top", fontsize=fs - 0.2,
                    family="monospace", color=st.N["ink2"], zorder=5)
    return ytop - lead * len(rows)


def _draw_region2(ax, tr, f):
    x0, y0, x1, y1 = R2
    _region(ax, R2, 2, f["rates"][1], st.DRUG, wrap=92)
    d, dt = f["d_model"], f["drug_tower"]
    G = tr.drug_tok_mask.shape[1]

    # the gene tokens that exist
    gx0, gx1, gy0, gy1 = 64.0, 71.0, 69.0, 85.5
    ax.text(x0 + 1.5, 85.9, f"gene tokens, {f['drug_token_slots_used']} slots used",
            ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=st.N["ink"])
    _gene_grid(ax, tr, gx0 - 0.8, gx0, gx1, gy0, gy1)

    # what each of those tokens holds
    ax0, ax1 = 73.0, 86.5
    _box(ax, ax0, 67.0, ax1 - ax0, 18.6, "white", st.N["axis"], lw=0.9, z=3)
    ax.text(ax0 + 1.0, 84.9, "per gene token", ha="left", va="top", fontsize=8.0,
            fontweight="bold", color=st.N["ink"])
    y = _field_rows(ax, ax0 + 1.2, ax1 - 1.0, 82.9,
                    [(st.FIELD_LABEL.get(n, n).replace("\n", " "), f"{s} → {d}")
                     for n, s in zip(dt["cat_fields"], dt["cat_sizes"])])
    ax.plot([ax0 + 1.2, ax1 - 1.0], [y - 0.1] * 2, color=st.N["grid"], lw=0.9, zorder=3)
    _field_rows(ax, ax0 + 1.2, ax1 - 1.0, y - 1.1,
                [(f"{len(dt['cont_fields'])} continuous fields",
                  f"Linear {len(dt['cont_fields'])} → {d}")])
    ax.text(ax0 + 1.2, y - 3.0, textwrap.fill(
        ", ".join(st.FIELD_LABEL.get(n, n).replace("\n", " ")
                  for n in dt["cont_fields"]), 34), ha="left", va="top",
        fontsize=6.6, color=st.N["ink"], linespacing=1.3)

    # the drug context, added to every one of them
    bx0, bx1 = 88.0, 98.5
    _box(ax, bx0, 71.6, bx1 - bx0, 14.0, "white", st.N["axis"], lw=0.9, z=3)
    ax.text(bx0 + 1.0, 84.9, "drug context", ha="left", va="top", fontsize=8.0,
            fontweight="bold", color=st.N["ink"])
    ax.text(bx0 + 1.0, 83.0, "added to every gene token", ha="left", va="top",
            fontsize=6.8, color=st.N["ink2"])
    _field_rows(ax, bx0 + 1.2, bx1 - 1.0, 81.0,
                [("drug class", f"{dt['n_classes']} → {dt['d_tower']}")])
    ax.text(bx0 + 1.2, 79.0, f"chemistry z-scores, {dt['n_chem']}", ha="left",
            va="top", fontsize=6.8, color=st.N["ink"])
    ax.text(bx0 + 1.2, 77.2, textwrap.fill(", ".join(f["chem_fields"]), 26),
            ha="left", va="top", fontsize=6.6, family="monospace",
            color=st.N["ink2"], linespacing=1.3)
    ax.text(bx0 + 1.2, 74.4, f"[ class {dt['d_tower']} | chemistry {dt['n_chem']} ]",
            ha="left", va="top", fontsize=6.6, color=st.N["ink"])
    ax.text(bx1 - 1.0, 72.8, f"Linear {dt['d_tower'] + dt['n_chem']} "
            f"→ {dt['d_tower']}", ha="right", va="top", fontsize=6.6,
            family="monospace", color=st.N["ink2"])

    # one used slot is one token; the two blocks are what it sums
    _arrow(ax, [(gx1 + 0.6, 77.0), (ax0 - 0.7, 77.0)], st.N["ink2"], lw=1.0)
    sx, sy = 79.75, 65.3
    _arrow(ax, [(sx, 66.8), (sx, sy + 0.9)], st.N["ink2"], lw=1.0)
    _arrow(ax, [(93.25, 71.4), (93.25, sy), (sx + 1.2, sy)], st.N["ink2"], lw=1.0)
    ax.plot([sx], [sy], marker="o", ms=11, mfc="white", mec=st.N["ink"], mew=1.2,
            zorder=6)
    ax.text(sx, sy, "+", ha="center", va="center", fontsize=9.5, zorder=7,
            color=st.N["ink"])
    ax.text(sx - 1.4, sy, f"sum in R^{d}", ha="right", va="center", fontsize=7.2,
            color=st.N["ink2"])

    # the drug tower
    dtf = f["drug_transformer"]
    mx0, mx1, my0, mh = x0 + 4.0, x1 - 4.0, 54.2, 9.2
    enc = (f"LayerNorm, {dtf['layers']} layer, {dtf['heads']} heads, "
           f"FF {dtf['dim_ff']}" if dtf else "LayerNorm")
    _module(ax, mx0, my0, mx1 - mx0, mh, "drug tower",
            [f"gene tokens ({f['n_drugs']}, {G}, {dt['d_tower']}), "
             f"empty slots masked   —   {enc}",
             f"masked mean over each drug's genes, then Linear "
             f"{dt['d_tower']} → {dt['d_model_out']}",
             f"{st.fmt_params(f['params']['drug_tower'])} parameters"],
            st.DRUG, lead=2.0)
    _arrow(ax, [(sx, sy - 0.9), (sx, my0 + mh)], st.N["ink2"], lw=1.0)
    ux = (mx0 + mx1) / 2
    _arrow(ax, [(ux, my0), (ux, HANDOVER_Y[1] + 0.2)], st.DRUG)
    return ux


# ---- region 3: once per (isolate, drug) pair ---------------------------------
def _draw_region3(ax, tr, f, zx, ux):
    x0, y0, x1, y1 = R3
    _region(ax, R3, 3, f["rates"][2], st.DRUG, wrap=92)
    d, D, L = f["d_model"], f["n_drugs"], f["n_loci"]
    by0, bh, nst = 15.5, 12.0, 2

    cols = [(6.0, 16.0), (29.0, 20.0), (56.0, 20.0), (83.0, 14.0)]
    (fx0, fw), (s2x0, s2w), (rox0, row), (ox0, ow) = cols

    _module(ax, fx0, by0, fw, bh, "FiLM (arm A3)",
            ["z ⊙ (1 + γ) + β",
             f"Linear {d} → {2 * d}, zero-init",
             f"{st.fmt_params(f['params']['film'])} parameters"],
            st.DRUG, stack=nst, badge=f"\u00d7{D}")
    s2 = f["stage2"]
    _module(ax, s2x0, by0, s2w, bh, "stage 2: across-locus",
            [f"{s2['layers']} layers, {s2['heads']} heads, FF {s2['dim_ff']}",
             f"{L} locus vectors, nothing masked",
             f"{st.fmt_params(s2['params'])} parameters"], st.DRUG, stack=nst,
            badge=f"\u00d7{D}")
    ro = f["readout"]
    _module(ax, rox0, by0, row, bh, "readout cross-attention",
            [f"1 query × {L} keys, {ro['heads']} heads",
             f"MLP {ro['d_model']} → {ro['hidden']} → 1",
             f"q_proj: {st.fmt_params(f['params']['q_proj'])} parameters"],
            st.DRUG, stack=nst, badge=f"\u00d7{D}")
    _tensor(ax, ox0, by0 + 1.6, ow, bh - 3.2, "sigmoid", f"({D},)",
            "P(S | isolate, drug)")

    ym, top = by0 + bh / 2, by0 + bh + 0.7 * nst
    for (x, w), (nx, _), (name, shape) in zip(
            cols[:-1], cols[1:],
            [("z′", f"{tuple(tr.z_prime.shape)}"),
             ("fused", f"{tuple(tr.fused.shape)}"), ("logits", f"({D},)")]):
        xa, xb = x + w + 0.7 * nst + 0.6, nx - 0.7
        _arrow(ax, [(xa, ym), (xb, ym)], st.N["ink2"])
        ax.text((xa + xb) / 2, ym + 1.0, name, ha="center", va="bottom",
                fontsize=7.0, color=st.N["ink2"])
        ax.text((xa + xb) / 2, ym - 1.2, shape, ha="center", va="top",
                fontsize=6.0, color=st.N["ink2"], family="monospace")

    # z arrives from region 1; the drug vector taps the band twice
    ztap, utap, qtap = fx0 + 4.0, fx0 + 11.0, rox0 + 8.0
    _arrow(ax, [(zx, HANDOVER_Y[0]), (zx, 36.0), (ztap, 36.0), (ztap, top + 0.3)],
           st.GENO)
    _arrow(ax, [(ux, HANDOVER_Y[0]), (ux, 32.5), (utap, 32.5), (utap, top + 0.3)],
           st.DRUG)
    _arrow(ax, [(qtap, 32.5), (qtap, top + 0.3)], st.DRUG)
    ax.text(ztap - 0.9, top + 1.2, f"z {tuple(tr.z.shape[1:])}", ha="right",
            va="bottom", fontsize=7.4, color=st.GENO, fontweight="bold")
    ax.text(utap + 0.9, top + 1.2, "γ, β", ha="left", va="bottom",
            fontsize=7.4, color=st.DRUG, fontweight="bold")
    ax.text(qtap + 0.9, top + 1.2, "q_d = q_proj(u_d)", ha="left",
            va="bottom", fontsize=7.4, color=st.DRUG, fontweight="bold")


# ---- the page ----------------------------------------------------------------
def _footer(ax, f):
    par = f["params"]
    ax.plot([1, 99], [10.4, 10.4], color=st.N["axis"], lw=0.8)
    _swatch(ax, 1.5, 8.4, "learned module, genotype side", st.GENO)
    _swatch(ax, 1.5, 6.2, "learned module, drug side", st.DRUG)
    _swatch(ax, 1.5, 4.0, "tensor, named with its real shape", "white", st.N["ink"],
            lw=1.2)
    ax.plot([1.5, 3.2], [1.8, 1.8], color=st.DRUG, lw=1.6, zorder=4)
    ax.annotate("", xy=(3.2, 1.8), xytext=(2.6, 1.8), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.65",
                                color=st.DRUG, lw=1.6, shrinkA=0, shrinkB=0,
                                mutation_scale=13))
    ax.text(4.2, 1.8, "drug-conditioned path", ha="left", va="center", fontsize=7.6,
            color=st.N["ink"])

    px = 33.0
    ax.text(px, 9.5, "parameters", ha="left", va="top", fontsize=8.4,
            fontweight="bold", color=st.N["ink"])
    parts = [("genotype tower", par["genotype_tower"], st.GENO),
             ("drug tower", par["drug_tower"], st.DRUG),
             ("FiLM", par["film"], st.DRUG),
             ("query projection", par["q_proj"], st.DRUG)]
    x = px
    for k, (lab, v, col) in enumerate(parts):
        if k:
            ax.text(x - 1.1, 6.4, "+", ha="center", va="center", fontsize=9,
                    color=st.N["ink2"])
        ax.text(x, 7.4, lab, ha="left", va="center", fontsize=7.4, color=col)
        ax.text(x, 5.4, st.fmt_params(v), ha="left", va="center", fontsize=8.6,
                family="monospace", color=st.N["ink"])
        x += max(len(lab) * 0.40, len(st.fmt_params(v)) * 0.58) + 2.6
    ax.text(x - 1.3, 6.4, "=", ha="center", va="center", fontsize=9, color=st.N["ink2"])
    ax.text(x, 6.4, st.fmt_params(par["total"]), ha="left", va="center",
            fontsize=11, family="monospace", fontweight="bold", color=st.N["ink"])
    k, v = next(iter(f["params_unread_by_A3"].items()))
    ax.text(px, 3.2, textwrap.fill(
        f"{st.fmt_params(v)} of them are {k}, inside the genotype tower and "
        f"counted in the total; arm A3 builds the readout query from u_d and "
        f"never reads them.", 92), ha="left", va="top", fontsize=7.2,
        color=st.N["ink2"], linespacing=1.4)

    cx = 78.0
    ax.text(cx, 9.5, "configuration", ha="left", va="top", fontsize=8.4,
            fontweight="bold", color=st.N["ink"])
    ax.text(cx, 7.5, f["removals"]["flags"].replace(" --", "\n--"), ha="left",
            va="top", fontsize=7.8, family="monospace", color=st.N["ink"],
            linespacing=1.5)
    ax.text(cx, 3.2, textwrap.fill(f["removals"]["distance_channels"], 46),
            ha="left", va="top", fontsize=7.0, color=st.N["ink2"], linespacing=1.4)


def _draw_overview(tr):
    f = facts(tr)
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    par = f["params"]
    fig.text(0.012, 0.986,
             f"DrugFusion {f['arm']} ({f['run']}): the canonical model at three rates",
             ha="left", va="top", fontsize=16.5, fontweight="bold", color=st.N["ink"])
    ax.text(1.2, 95.9, "   |   ".join(
        [f"arm {f['arm']}", f"drug representation {f['drug_repr']}",
         f"{f['n_loci']} loci", f"{f['n_drugs']} drugs",
         f"token width {f['token_width']}", f"d_model {f['d_model']}",
         f"{st.fmt_params(par['total'])} parameters", f"isolate {f['isolate']}"]),
        ha="left", va="top", fontsize=9.2, color=st.N["ink2"])

    zx = _draw_region1(ax, tr, f)
    ux = _draw_region2(ax, tr, f)
    y0, y1 = HANDOVER_Y
    _tensor(ax, zx - 10.0, y0, 20.0, y1 - y0, "z", f"{tuple(tr.z.shape[1:])}",
            "one vector per locus")
    _tensor(ax, ux - 10.0, y0, 20.0, y1 - y0, "u_d", f"{tuple(tr.u_d.shape)}",
            "one vector per drug")
    _draw_region3(ax, tr, f, zx, ux)
    _footer(ax, f)
    return fig


_DRAW = {"arch_overview": _draw_overview}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](T.load() if tr is None else tr)


def main():
    tr = T.load()
    f = facts(tr)
    print(f"{f['run']} arm {f['arm']} ({f['drug_repr']}), isolate {f['isolate']}")
    for r in f["rates"]:
        print(f"  {r['rate']:<32s} x{r['calls']:<3d} {r['runs']}")
    print(f"  token width {f['token_width']} = "
          f"{' + '.join(f'{k} {w}' for k, w in f['channel_groups'])}")
    print(f"  slots {f['slot_classes']}, sum {f['slot_classes_sum']}")
    print(f"  gene-token slots {f['drug_token_slots_used']}")
    print(f"  params {f['params']} (blocks sum {f['params_sum']})")
    print(f"  unread by A3 {f['params_unread_by_A3']}")
    print(f"  configuration {f['removals']['flags']}")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
