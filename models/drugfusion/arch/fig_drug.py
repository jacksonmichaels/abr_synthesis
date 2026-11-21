"""One figure: the drug side of the real forward pass, with trained weights.

    python -m models.drugfusion.arch.fig_drug        # via job.sbatch

`arch_t_drugtower`
    the whole drug tower on one page. The gene tokens entering the tower's
    transformer layer and leaving it, on one shared symmetric scale, with the
    per-slot cosine between the two; `u_d`, one 128-vector per drug; and the
    11 x 11 cosine matrix between those vectors with each drug's target loci
    beside it and the pairwise cosine against the number of shared target loci.

The property the figure exists to make visible is the **rate**: the tower is
batched over all eleven drugs and runs once per drug, so no panel here has an
isolate axis. `u_d` is a property of the drug alone and is the same eleven
vectors for every isolate in the study.

Three details that the drawing is careful about:

* **Masked slots are not data.** The representation pads every drug to three
  gene-token slots and the tower masks the padding out of its attention and out
  of its mean, but `norm_in` still computes a vector for a padded slot (the
  categorical embeddings are indexed at 0, not skipped). Those rows are drawn as
  hatched blanks, never as values.
* **One scale for the two token panels.** `style.heat(vcenter=True)` picks a
  symmetric scale per matrix; the two token panels are then re-clipped to a
  shared scale, so "what the layer does" is a comparison and not two
  independently normalised pictures.
* **The cosine panel keeps white at exactly zero.** `st.DIV_DRUG` with
  `vcenter=True` on a matrix whose diagonal is 1 gives the scale [-1, 1], which
  is the natural range of the quantity.

`facts(tr)` carries the shuffled-feature control (`I-SHUF` against arm A2),
computed from the two runs' own results JSONs through `variants.paired`. It is
the caveat that qualifies every reading of the cosine panel, and it belongs in
the notebook prose, not drawn inside the image.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace
from models.drugfusion.arch import variants as V

STEMS = ("arch_t_drugtower",)

#: the shuffled-feature control and the arm it is paired against. Both are runs
#: of `variants.py`'s own accuracy layer, so the numbers are read, never typed.
SHUF_RUN, SHUF_BASE = "df_I_SHUF_A2_L2", "df_I_A2_L2"

#: panel titles are set below the rcParam size: seven of them share one page
TITLE = 10.5


# ---- order, geometry ---------------------------------------------------------
def _order(tr):
    """Display order of the drugs, and the group index of each ordered drug.

    Drugs are grouped by the loci they target: two drugs join the same group
    when their target-locus lists overlap (`tr.targets`), transitively. Groups
    run in the order of their first member in the model's own drug order, and
    inside a group the model's order is kept -- so the rows are the model's
    drugs re-blocked by prior knowledge, never reordered by a result.
    """
    D = len(tr.drugs)
    sets = [set(tr.targets[d]) for d in tr.drugs]
    parent = list(range(D))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(D):
        for j in range(i + 1, D):
            if sets[i] & sets[j]:
                ri, rj = find(i), find(j)
                parent[max(ri, rj)] = min(ri, rj)
    members = {}
    for i in range(D):
        members.setdefault(find(i), []).append(i)
    roots = sorted(members)
    order = [i for r in roots for i in members[r]]
    gid = {i: k for k, r in enumerate(roots) for i in members[r]}
    return order, [gid[i] for i in order]


def _cos(M):
    """Row-wise cosine similarity matrix of M (n, d)."""
    M = np.asarray(M, float)
    U = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return U @ U.T


def _row_cos(A, B):
    """Cosine between matching rows of two (n, d) matrices."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    num = (A * B).sum(1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return num / np.maximum(den, 1e-12)


def _slots(tr, order):
    """The gene-token slots in display order: labels, the two matrices, the mask.

    A masked slot's row is NaN in both matrices, so nothing the tower discards
    is drawn as a value.
    """
    G = tr.drug_tokens_in.shape[1]
    labels, mask, rows_in, rows_out = [], [], [], []
    for i in order:
        names = tr.gene_names[i]
        for t in range(G):
            real = bool(tr.drug_tok_mask[i, t])
            gene = names[t] if t < len(names) else None
            labels.append(f"{st.dlab(tr.drugs[i])} · {gene}" if real
                          else f"{st.dlab(tr.drugs[i])} · –")
            mask.append(real)
            for dst, src in ((rows_in, tr.drug_tokens_in),
                             (rows_out, tr.drug_tokens_out)):
                dst.append(np.asarray(src[i, t], float) if real
                           else np.full(src.shape[-1], np.nan))
    return labels, np.array(mask), np.array(rows_in), np.array(rows_out)


def _spec(tr):
    """The drug tower's own dimensions and parameter counts, read from it."""
    tower = tr.net.drug_tower
    enc = tower.encoder
    out = {"d_tower": int(tower.d_tower), "d_model_out": int(tower.out.out_features),
           "tower_params": int(sum(p.numel() for p in tower.parameters())),
           "has_encoder": enc is not None}
    if enc is not None:
        layer = enc.layers[0]
        out.update(layers=len(enc.layers), heads=int(layer.self_attn.num_heads),
                   dim_ff=int(layer.linear1.out_features),
                   enc_params=int(sum(p.numel() for p in enc.parameters())),
                   norm_first=bool(layer.norm_first))
    return out


def _pairs(tr, order):
    """Every unordered drug pair in display order: indices, shared target loci,
    cosine, and whether the two target lists are identical."""
    C = _cos(tr.u_d)
    out = []
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            i, j = order[a], order[b]
            si, sj = set(tr.targets[tr.drugs[i]]), set(tr.targets[tr.drugs[j]])
            out.append({"a": a, "b": b, "i": i, "j": j,
                        "drugs": (tr.drugs[i], tr.drugs[j]),
                        "shared": sorted(si & sj), "same_list": si == sj,
                        "cos": float(C[i, j])})
    return out


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number the prose around this figure may print.

    The caveat that governs the cosine panel is `shuffled_control`: the
    shuffled-feature control `I-SHUF` is paired against arm A2 over the same
    (fold, drug) cells, and the two are indistinguishable -- so the geometry
    drawn here is read by the model largely as a drug identifier rather than as
    chemistry. It is stated here and in the notebook prose, never inside the
    image.
    """
    tr = trace.load() if tr is None else tr
    order, groups = _order(tr)
    labels, mask, A, B = _slots(tr, order)
    spec = _spec(tr)
    C = _cos(tr.u_d)
    pairs = _pairs(tr, order)
    tok_cos = _row_cos(A[mask], B[mask])
    norms = np.linalg.norm(tr.u_d, axis=1)

    shared = [p for p in pairs if p["shared"]]
    disjoint = [p for p in pairs if not p["shared"]]
    same = [p for p in pairs if p["same_list"]]
    ranked = sorted(pairs, key=lambda p: -p["cos"])

    from scipy.stats import spearmanr
    rho, p_rho = spearmanr([len(p["shared"]) for p in pairs],
                           [p["cos"] for p in pairs])

    sh = V.paired(SHUF_RUN, base=SHUF_BASE)
    nearest = {}
    for i, d in enumerate(tr.drugs):
        o = [(float(C[i, j]), tr.drugs[j]) for j in range(len(tr.drugs)) if j != i]
        o.sort(reverse=True)
        nearest[d] = {"drug": o[0][1], "cos": o[0][0]}

    f = {
        "run": trace.RUN, "arm": tr.net.arm, "drug_repr": tr.net.repr_name,
        "n_drugs": len(tr.drugs),
        "rate": {"rate": "once per drug", "calls": len(tr.drugs),
                 "reads": "the drug representation only; the tower takes no "
                          "isolate tensor and no genotype token",
                 "u_d_is": "a property of the drug alone -- the same "
                           f"{len(tr.drugs)} vectors for every isolate"},
        "order": [tr.drugs[i] for i in order],
        "order_is": "grouped by the loci a drug targets (transitive overlap of "
                    "`tr.targets`), groups in the order of their first member "
                    "in the model's own drug order, model order within a group",
        "order_groups": {k: [tr.drugs[i] for i, g in zip(order, groups) if g == k]
                         for k in sorted(set(groups))},

        # shapes and sizes, read from the tensors and the modules
        "shapes": {"drug_tokens_in": tuple(tr.drug_tokens_in.shape),
                   "drug_tokens_out": tuple(tr.drug_tokens_out.shape),
                   "u_d": tuple(tr.u_d.shape)},
        "tower": spec,
        "slots": {"total": int(tr.drug_tok_mask.size),
                  "real": int(tr.drug_tok_mask.sum()),
                  "masked": int(tr.drug_tok_mask.size - tr.drug_tok_mask.sum()),
                  "per_drug": {d: int(m.sum())
                               for d, m in zip(tr.drugs, tr.drug_tok_mask)}},
        "gene_tokens": {d: list(n) for d, n in zip(tr.drugs, tr.gene_names)},
        "targets": {d: list(v) for d, v in tr.targets.items()},

        # what the one transformer layer does to the tokens
        "token_cosine_in_out": {"n": int(mask.sum()), "min": float(tok_cos.min()),
                                "median": float(np.median(tok_cos)),
                                "max": float(tok_cos.max())},
        "token_value_range": {"in": [float(np.nanmin(A)), float(np.nanmax(A))],
                              "out": [float(np.nanmin(B)), float(np.nanmax(B))]},

        # the geometry of u_d
        "u_d_norm": {d: float(v) for d, v in zip(tr.drugs, norms)},
        "cosine": {di: {dj: float(C[i, j]) for j, dj in enumerate(tr.drugs)}
                   for i, di in enumerate(tr.drugs)},
        "cosine_offdiag": {
            "min": float(C[~np.eye(len(tr.drugs), dtype=bool)].min()),
            "mean": float(C[~np.eye(len(tr.drugs), dtype=bool)].mean()),
            "max": float(C[~np.eye(len(tr.drugs), dtype=bool)].max())},
        "nearest_neighbour": nearest,
        "closest_pairs": [{"drugs": p["drugs"], "cos": p["cos"],
                           "shared": p["shared"]} for p in ranked[:5]],
        "farthest_pairs": [{"drugs": p["drugs"], "cos": p["cos"],
                            "shared": p["shared"]} for p in ranked[-3:]],
        "same_target_list_pairs": [
            {"drugs": p["drugs"], "loci": p["shared"], "cos": p["cos"],
             "rank_of_55": 1 + ranked.index(p)} for p in same],
        "cos_by_shared_loci": {
            "shares a target locus": {"n": len(shared),
                                      "mean": float(np.mean([p["cos"] for p in shared]))},
            "shares none": {"n": len(disjoint),
                            "mean": float(np.mean([p["cos"] for p in disjoint]))}},
        "spearman_cos_vs_shared_loci": {"rho": float(rho), "p": float(p_rho),
                                        "n_pairs": len(pairs)},

        # the caveat, read from the two runs' JSONs
        "shuffled_control": {
            "run": SHUF_RUN, "base": SHUF_BASE, "n_cells": sh["n_cells"],
            "delta": sh["delta"], "hl": sh["hl"], "p": sh["p"],
            "folds_paired": sh["folds_paired"],
            "reading": "the shuffled-feature control is indistinguishable from "
                       "the arm it shuffles, so these drug vectors are read "
                       "largely as an identifier rather than as chemistry",
            "drift": V.DRIFT},
    }
    assert f["slots"]["real"] == int(mask.sum())
    return f


# ---- the figure --------------------------------------------------------------
def _draw_drugtower(tr):
    order, groups = _order(tr)
    labels, mask, A, B = _slots(tr, order)
    spec = _spec(tr)
    drugs = [tr.drugs[i] for i in order]
    names = [st.dlab(d) for d in drugs]
    C = _cos(tr.u_d)[np.ix_(order, order)]
    U = tr.u_d[order]
    norms = np.linalg.norm(U, axis=1)
    pairs = _pairs(tr, order)
    tok_cos = _row_cos(A, B)                    # NaN on the masked rows
    bounds = [k for k in range(1, len(groups)) if groups[k] != groups[k - 1]]
    masked_rows = np.flatnonzero(~mask)
    cmap = st.DIV_DRUG.with_extremes(bad=st.N["surface"])

    fig = plt.figure(figsize=(13.0, 11.8))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.42, 0.46, 1.30], hspace=0.33,
                             left=0.135, right=0.975, top=0.893, bottom=0.055)
    top = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.09)
    mid = outer[1].subgridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.09)
    # four columns: the matrix, its colorbar, the target loci, the scatter
    bot = outer[2].subgridspec(1, 4, width_ratios=[1.22, 0.035, 0.46, 0.90],
                               wspace=0.16)

    # ---- A, B: the gene tokens either side of the transformer layer ----------
    axa = fig.add_subplot(top[0, 0])
    axb = fig.add_subplot(top[0, 1], sharey=axa)
    # both panels are given the row labels: `sharey` shares the tick locator, so
    # drawing the second one with `rows=None` would clear the first one's labels.
    # Both panels carry a colorbar of the same shared scale, which is redundant
    # but keeps the two matrices exactly as wide as each other -- the figure
    # invites a column-by-column comparison between them.
    ima = st.heat(axa, A, cmap, rows=labels, every=16, vcenter=True, fs=7.0,
                  cbar=True)
    imb = st.heat(axb, B, cmap, rows=labels, every=16, vcenter=True, fs=7.0,
                  cbar=True, label="token value")
    v = float(np.nanmax(np.abs(np.concatenate([A, B]))))
    for im in (ima, imb):                       # one shared symmetric scale
        im.set_clim(-v, v)
    for ax in (axa, axb):
        ax.set_xlabel(f"drug-tower channel (d_tower = {spec['d_tower']}) · "
                      f"tensor {tuple(tr.drug_tokens_in.shape)}", fontsize=8)
        for y in bounds:
            ax.axhline(3 * y - 0.5, color=st.N["axis"], lw=0.7)
        for r in masked_rows:
            ax.add_patch(Rectangle((-0.5, r - 0.5), A.shape[1], 1.0, zorder=3,
                                   facecolor=st.N["surface"], edgecolor=st.N["axis"],
                                   hatch="///", lw=0.5))
    axb.tick_params(labelleft=False)
    st.panel(axa, "A", dx=-0.02)
    st.panel(axb, "B", dx=-0.02)
    axa.set_title("Gene tokens entering the transformer layer", fontsize=TITLE)
    axb.set_title("Gene tokens after the transformer layer", fontsize=TITLE)

    # ---- C: how far the layer moved each token ------------------------------
    axc = fig.add_subplot(top[0, 2], sharey=axa)
    y = np.arange(len(labels))
    axc.axvline(1.0, color=st.N["grid"], lw=1.0, zorder=1)
    axc.barh(y[mask], tok_cos[mask], 0.72, color=st.DRUG, zorder=3)
    lo = float(np.nanmin(tok_cos))
    axc.set_xlim(min(lo - 0.04, 0.0), 1.04)
    axc.set_xlabel("cosine, token before vs. after", fontsize=8)
    axc.tick_params(labelleft=False, length=0)
    axc.set_ylim(len(labels) - 0.5, -0.5)
    for yy in bounds:
        axc.axhline(3 * yy - 0.5, color=st.N["axis"], lw=0.7)
    st.tidy(axc, spines=("top", "right", "left"), grid="x")
    st.panel(axc, "C", dx=-0.09)
    axc.set_title("Cosine across the layer", fontsize=TITLE)

    # ---- D: u_d, one vector per drug ----------------------------------------
    axd = fig.add_subplot(mid[0, 0:2])
    st.heat(axd, U, st.DIV_DRUG, rows=names, every=16, vcenter=True, fs=8.0,
            cbar=True, label="u_d value")
    axd.set_xlabel(f"d_model channel (d_model = {spec['d_model_out']}) · "
                   f"tensor {tuple(tr.u_d.shape)}", fontsize=8)
    for yy in bounds:
        axd.axhline(yy - 0.5, color=st.N["axis"], lw=0.7)
    st.panel(axd, "D", dx=-0.02)
    axd.set_title("The drug vector u_d", fontsize=TITLE)

    # ---- E: its length ------------------------------------------------------
    axe = fig.add_subplot(mid[0, 2], sharey=axd)
    axe.barh(np.arange(len(drugs)), norms, 0.72, color=st.DRUG, zorder=3)
    axe.set_xlim(0, norms.max() * 1.26)
    for i, nv in enumerate(norms):
        axe.text(nv + norms.max() * 0.03, i, f"{nv:.1f}", va="center", fontsize=7.4,
                 color=st.N["ink"])
    axe.set_xlabel("‖u_d‖", fontsize=8)
    axe.tick_params(labelleft=False, length=0)
    for yy in bounds:
        axe.axhline(yy - 0.5, color=st.N["axis"], lw=0.7)
    st.tidy(axe, spines=("top", "right", "left"), grid="x")
    st.panel(axe, "E", dx=-0.09)
    axe.set_title("Length of u_d", fontsize=TITLE)

    # ---- F: the cosine matrix between the eleven drug vectors ---------------
    # The colorbar gets a column of the gridspec rather than `heat(cbar=True)`:
    # letting it steal space from the axes put it on top of the target-loci
    # column, which shares this row.
    axf = fig.add_subplot(bot[0, 0])
    imf = st.heat(axf, C, st.DIV_DRUG, rows=names, cols=names, vcenter=True,
                  rot=45, fs=8.0)
    axcb = fig.add_subplot(bot[0, 1])
    cb = fig.colorbar(imf, cax=axcb)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.set_label("cosine", fontsize=7)
    for i in range(len(drugs)):
        for j in range(len(drugs)):
            val = C[i, j]
            axf.text(j, i, f"{val:.2f}".replace("0.", ".").replace("1.00", "1"),
                     ha="center", va="center", fontsize=6.6,
                     color=st.N["surface"] if abs(val) > 0.62 else st.N["ink"])
    for k in bounds:
        axf.axhline(k - 0.5, color=st.N["axis"], lw=0.8)
        axf.axvline(k - 0.5, color=st.N["axis"], lw=0.8)
    for p in pairs:                             # identical target-locus lists
        if p["same_list"]:
            for (r, c) in ((p["a"], p["b"]), (p["b"], p["a"])):
                axf.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, zorder=4,
                                        facecolor="none", edgecolor=st.N["ink"],
                                        lw=1.4))
    st.panel(axf, "F", dx=-0.02)
    axf.set_title(f"Cosine between the {len(drugs)} drug vectors", fontsize=TITLE)

    # ---- the target loci, on the same rows ----------------------------------
    axt = fig.add_subplot(bot[0, 2], sharey=axf)
    for i, d in enumerate(drugs):
        axt.text(0.04, i, ", ".join(tr.targets[d]), va="center", ha="left",
                 fontsize=7.4, family="monospace", color=st.N["ink"],
                 transform=axt.get_yaxis_transform())
    axt.set_xlim(0, 1)
    axt.set_xticks([])
    axt.tick_params(labelleft=False, length=0)
    for s in axt.spines.values():
        s.set_visible(False)
    axt.set_title("Target loci", fontsize=TITLE)

    # ---- G: pairwise cosine against the shared target loci ------------------
    axg = fig.add_subplot(bot[0, 3])
    sh = np.array([len(p["shared"]) for p in pairs])
    cs = np.array([p["cos"] for p in pairs])
    same = np.array([p["same_list"] for p in pairs])
    jit = np.random.default_rng(0).uniform(-0.16, 0.16, len(pairs))
    axg.scatter(sh[~same] + jit[~same], cs[~same], s=26, color=st.DRUG,
                alpha=0.85, linewidths=0, zorder=3)
    axg.scatter(sh[same] + jit[same], cs[same], s=40, facecolor=st.DRUG,
                edgecolor=st.N["ink"], linewidths=1.4, zorder=4)
    axg.axhline(0.0, color=st.N["ink"], lw=0.9, zorder=2)
    axg.set_xticks(sorted(set(sh.tolist())))
    axg.set_xlim(sh.min() - 0.45, sh.max() + 0.45)
    axg.margins(y=0.10)
    axg.set_xlabel("target loci shared by the pair")
    axg.set_ylabel("cosine between u_d")
    from scipy.stats import spearmanr
    rho, p_rho = spearmanr(sh, cs)
    axg.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}, p = {p_rho:.3f}, n = {len(pairs)}",
             transform=axg.transAxes, fontsize=7.6, color=st.N["ink2"], va="top")
    st.tidy(axg, grid="y")
    st.panel(axg, "G", dx=-0.17)
    axg.set_title("Pairwise cosine and shared target loci", fontsize=TITLE)

    # ---- titles and the two legend entries ----------------------------------
    enc = (f"transformer {spec['layers']} layer, {spec['heads']} heads, "
           f"FF {spec['dim_ff']}, {st.fmt_params(spec['enc_params'])} params · "
           if spec["has_encoder"] else "")
    fig.suptitle(f"The drug tower of {trace.RUN}", x=0.135, ha="left", y=0.986,
                 fontsize=13)
    fig.text(0.135, 0.952, f"gene tokens, u_d, and the cosine geometry of the "
                           f"{len(drugs)} drug vectors",
             fontsize=9.6, color=st.N["ink2"], va="bottom")
    fig.text(0.135, 0.930,
             f"arm {tr.net.arm} · {tr.net.repr_name} · tower "
             f"{st.fmt_params(spec['tower_params'])} params · {enc}"
             f"computed once per drug over all {len(drugs)} drugs, "
             f"with no isolate input",
             fontsize=8.0, family="monospace", color=st.N["ink2"], va="bottom")
    fig.legend(handles=[Patch(facecolor=st.N["surface"], edgecolor=st.N["axis"],
                              hatch="///", label="slot with no gene token"),
                        Patch(facecolor="none", edgecolor=st.N["ink"], lw=1.4,
                              label="drugs with the same target loci")],
               loc="upper right", bbox_to_anchor=(0.975, 1.0), ncol=2,
               fontsize=8.2, handlelength=1.3, handleheight=1.3,
               columnspacing=1.4)
    return fig


_DRAW = {"arch_t_drugtower": _draw_drugtower}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](trace.load() if tr is None else tr)


def main():
    tr = trace.load()
    f = facts(tr)
    P = print
    P(f"drug tower of {f['run']} (arm {f['arm']}, {f['drug_repr']})")
    P(f"  rate                 {f['rate']['rate']}, x{f['rate']['calls']}; "
      f"{f['rate']['reads']}")
    P(f"  tower                {f['tower']}")
    P(f"  shapes               {f['shapes']}")
    P(f"  slots                {f['slots']['real']} real of "
      f"{f['slots']['total']} ({f['slots']['masked']} masked)")
    P(f"  display order        {', '.join(f['order'])}")
    P(f"  order is             {f['order_is']}")
    for k, v in f["order_groups"].items():
        P(f"    group {k}            {', '.join(v)}")
    P(f"  token cosine in/out  {f['token_cosine_in_out']}")
    P(f"  token value range    {f['token_value_range']}")
    P("")
    P("  u_d geometry")
    P(f"    off-diagonal cosine  {f['cosine_offdiag']}")
    for k, v in f["cos_by_shared_loci"].items():
        P(f"    {k:<22s} n {v['n']:>2d}  mean cosine {v['mean']:+.3f}")
    P(f"    spearman             {f['spearman_cos_vs_shared_loci']}")
    for p in f["same_target_list_pairs"]:
        P(f"    same target list     {p['drugs']}  {p['loci']}  "
          f"cosine {p['cos']:+.3f}  rank {p['rank_of_55']} of "
          f"{f['spearman_cos_vs_shared_loci']['n_pairs']}")
    P("    closest pairs")
    for p in f["closest_pairs"]:
        P(f"      {p['drugs'][0]:<14s} {p['drugs'][1]:<14s} {p['cos']:+.3f}  "
          f"shared {p['shared'] or '-'}")
    P("    farthest pairs")
    for p in f["farthest_pairs"]:
        P(f"      {p['drugs'][0]:<14s} {p['drugs'][1]:<14s} {p['cos']:+.3f}  "
          f"shared {p['shared'] or '-'}")
    P("    nearest neighbour of each drug")
    for d, nb in f["nearest_neighbour"].items():
        P(f"      {d:<14s} {nb['drug']:<14s} {nb['cos']:+.3f}")
    P(f"    ‖u_d‖                "
      + ", ".join(f"{d.lower()} {v:.1f}" for d, v in f["u_d_norm"].items()))
    P("")
    sc = f["shuffled_control"]
    P(f"  caveat: {sc['run']} vs {sc['base']} over {sc['n_cells']} paired cells: "
      f"delta {sc['delta']:+.4f}, HL {sc['hl']:+.4f}, exact Wilcoxon p "
      f"{sc['p']:.3f} (folds paired {sc['folds_paired']}, drift ±{sc['drift']})")
    P(f"          {sc['reading']}")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
