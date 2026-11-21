"""Two figures: what actually enters DrugFusion, on the genotype side and on
the drug side.

    python -m models.drugfusion.arch.fig_inputs        # via job.sbatch

`arch_genotype_channels`
    the genotype token as the trained model reads it. The eight channel groups
    at true proportional width with every channel named; the eleven
    `site_proximity:<DRUG>` channels the 60-channel A3 baseline appended, drawn
    hollow because this model has none of them; the 19 x 17 slot grid of the
    traced isolate marked [NULL] / changed position / padding with the changed
    count per locus; and one real occupied slot as all 49 of its channel
    values.

`arch_drug_fields`
    the drug side, with no isolate in it. Every field of all 33 gene-token
    slots -- five categorical fields printed as the vocabulary value the index
    selects, five continuous ones as the number the tower projects -- then the
    drug context (class and six chemistry z-scores) for all eleven drugs, then
    the drug pair that shares a WHO gene list, field by field.

Both figures read the canonical checkpoint and the traced forward pass through
`trace.py`; nothing here is typed in. The one non-`trace` import is
`models.locusfusion.layout.channel_names`, called with this model's own drug
list to recover the channel names the A3 baseline had and this model does not;
`facts()` asserts its first 49 names are the model's own.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle

from models.drugfusion import features as ft
from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T
from models.locusfusion.layout import channel_names

STEMS = ("arch_genotype_channels", "arch_drug_fields")

#: the slot-grid codes, in the order the discrete colour map takes them
PAD, CHANGED, NULL = 0, 1, 2


# ---- small helpers -----------------------------------------------------------
def _short(name):
    """A channel's own name inside its group: `residue:A` -> `A`."""
    if name.startswith("site_proximity:"):
        return st.dlab(name.split(":", 1)[1])
    return name.split(":", 1)[1] if ":" in name else name


def _num(v, binary):
    return f"{int(round(v))}" if binary else f"{v:.3f}"


def _group_labels(ax, spans, y0, drop=0.70, fs=8.0, color=None):
    """Group names under a channel axis, centred on the group.

    A name wider than its own group drops to a second tier with a connector,
    which is what keeps the one-channel `is_null` group readable next to the
    23-channel `residue` group.
    """
    color = color or st.N["ink"]
    w_in = ax.figure.get_size_inches()[0] * ax.get_position().width
    x0, x1 = ax.get_xlim()
    per_pt = (x1 - x0) / (w_in * 72.0)
    prev, last = None, 0
    for k, (lo, hi, label) in enumerate(spans):
        need = max(len(s) for s in label.split("\n")) * 0.58 * fs * per_pt
        if need > (hi - lo) * 0.98:
            # a group too narrow for its name drops a tier, and a narrow group
            # directly after another drops one further, so neighbours never
            # share a line
            tier = 2 if (prev == k - 1 and last == 1) else 1
            prev, last = k, tier
        else:
            tier = 0
        y = y0 - tier * drop
        if tier:
            ax.plot([(lo + hi) / 2] * 2, [y0 + 0.05, y + 0.03], color=st.N["axis"],
                    lw=0.6, clip_on=False, zorder=1)
        ax.text((lo + hi) / 2, y, label, ha="center", va="top", fontsize=fs,
                color=color, linespacing=1.15)


def _bracket(ax, lo, hi, y, text, color, fs=8.4, lw=1.5):
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt",
            clip_on=False, zorder=3)
    ax.text((lo + hi) / 2, y + 0.07, text, ha="center", va="bottom", fontsize=fs,
            color=color, fontweight="semibold")


# ---- facts -------------------------------------------------------------------
def facts(tr=None):
    """Every number the prose around these two figures may print.

    Two things here are easy to state wrongly and are therefore stated from the
    arrays:

    `distance_channels`
        this model has **none**. The 60-channel A3 baseline appended one
        `site_proximity:<DRUG>` channel per drug; `--no-distance` removed all
        eleven, and no remaining channel is indexed by the drug set. The
        `geno.prox` buffer is still PRESENT in the state_dict -- the parent
        class always registers it -- and empty, shape (0, 19, 1).

    `shared_gene_list`
        the drug pairs that carry the same gene list, found by comparing the
        token labels rather than asserted from the catalogue, with
        `shared_gene_list_identical_fields` naming the fields whose values are
        equal across the pair.
    """
    tr = T.load() if tr is None else tr
    f = T.facts(tr)
    width, D = f["token_width"], f["n_drugs"]
    L, Tn = tr.valid.shape

    base = channel_names(tr.drugs)                 # what A3 read: 49 + 11
    assert base[:width] == list(tr.channels), \
        "the baseline layout's first channels are not this model's channels"
    removed = base[width:]
    assert all(n.startswith("site_proximity:") for n in removed) and len(removed) == D

    lo = 0
    groups = []
    for name, w in f["channel_groups"]:
        groups.append({"group": name, "label": st.GROUP_LABEL[name], "lo": lo,
                       "hi": lo + w, "width": w, "share": w / width,
                       "channels": [_short(c) for c in tr.channels[lo:lo + w]]})
        lo += w
    assert lo == width, f"the channel groups cover {lo} of {width} channels"

    # one real occupied slot: the first changed position, preferring the locus
    # with the most of them so the pulled-out slot is not an isolated one
    rows = [(li, s, lab) for li, s, lab in tr.token_rows if lab != "[NULL]"]
    busiest = int(np.argmax(tr.valid[:, 1:].sum(1)))
    li, slot, lab = next((r for r in rows if r[0] == busiest), rows[0])
    prof = tr.x[li, slot]

    cat, cont = tr.repr_.cat, tr.repr_.cont
    cat_names, cont_names = list(tr.repr_.cat_names), list(tr.repr_.cont_names)
    vocab = tr.repr_.vocab
    chem = tr.repr_.ctx_cont
    chem_names = [_short(n) for n in tr.repr_.field_names
                  if n.startswith("chem:")]
    # the class vocabulary the `ctx_cat` index points into, and its width is
    # the class embedding's own row count
    classes = list(ft.CLASSES)
    assert len(classes) == f["drug_tower"]["n_classes"], \
        f"{len(classes)} drug classes, the class embedding has " \
        f"{f['drug_tower']['n_classes']} rows"
    assert len(chem_names) == f["drug_tower"]["n_chem"]

    # the drug pairs that carry the same gene list, found from the token labels
    # rather than asserted from the catalogue, and for each the fields whose
    # values are identical across the two drugs
    shared, same_fields = [], {}
    for a in range(D):
        for b in range(a + 1, D):
            if tr.gene_names[a] != tr.gene_names[b] or not tr.gene_names[a]:
                continue
            shared.append((tr.drugs[a], tr.drugs[b]))
            same_fields[f"{tr.drugs[a]} | {tr.drugs[b]}"] = (
                [n for k, n in enumerate(cat_names)
                 if np.array_equal(cat[a, :, k], cat[b, :, k])]
                + [n for k, n in enumerate(cont_names)
                   if np.array_equal(cont[a, :, k], cont[b, :, k])]
                + (["class"] if tr.repr_.ctx_cat[a] == tr.repr_.ctx_cat[b] else [])
                + [n for k, n in enumerate(chem_names) if chem[a, k] == chem[b, k]])
    assert shared, "no two drugs share a gene list"

    out = {
        "run": f["run"], "isolate": f["isolate"], "arm": f["arm"],
        "drug_repr": f["drug_repr"], "drugs": list(tr.drugs), "n_drugs": D,

        # ---- the genotype token
        "token_width": width,
        "channel_groups": groups,
        "channels": list(tr.channels),
        "n_distance_channels": len(tr.net.geno.dist_drugs),
        "channels_indexed_by_a_drug": sum(
            1 for c in tr.channels if any(d in c for d in tr.drugs)),
        "baseline_token_width": len(base),
        "removed_channels": removed,
        "distance_flag": "--no-distance",
        "prox_buffer": f["removals"]["prox_buffer"],

        # ---- the slot grid of this isolate
        "slots": {"loci": L, "slots_per_locus": Tn, "total": L * Tn,
                  "null": f["tokens"]["stage1_null"],
                  "changed": f["tokens"]["stage1_variant"],
                  "padding": f["tokens"]["stage1_padding"],
                  "occupied": f["tokens"]["stage1_occupied"]},
        "changed_positions_per_locus": dict(f["changed_positions_per_locus"]),
        "n_loci_with_changes": len(f["changed_positions_per_locus"]),
        "changed_columns_before_cap": f["n_changed_columns_before_cap"],
        "example_slot": {
            "locus": tr.loci[li], "slot": int(slot), "label": lab,
            "kind": tr.locus_kind[li],
            "nonzero": {c: round(float(v), 4) for c, v in zip(tr.channels, prof)
                        if v != 0},
        },

        # ---- the drug side
        "gene_token_slots": f["tokens"]["drug_token_slots"],
        "gene_tokens_used": f["tokens"]["drug_tokens_used"],
        "gene_tokens_unused": (f["tokens"]["drug_token_slots"]
                               - f["tokens"]["drug_tokens_used"]),
        "genes_per_drug": {d: list(g) for d, g in zip(tr.drugs, tr.gene_names)},
        "targets": f["targets"],
        "cat_fields": cat_names,
        "cat_sizes": f["drug_tower"]["cat_sizes"],
        "cat_vocabulary": {k: list(vocab[k]) + ["UNKNOWN"] for k in cat_names
                           if k in vocab},
        "cont_fields": cont_names,
        "cont_range": {n: [round(float(cont[..., k][tr.drug_tok_mask].min()), 4),
                           round(float(cont[..., k][tr.drug_tok_mask].max()), 4)]
                       for k, n in enumerate(cont_names)},
        "chem_fields": chem_names,
        "n_chem": f["drug_tower"]["n_chem"],
        "n_classes": f["drug_tower"]["n_classes"],
        "classes": classes,
        "drug_class": {d: classes[int(c)]
                       for d, c in zip(tr.drugs, tr.repr_.ctx_cat)},
        "chem_z": {d: {n: round(float(v), 3) for n, v in zip(chem_names, row)}
                   for d, row in zip(tr.drugs, chem)},
        "shared_gene_list": [list(p) for p in shared],
        "shared_gene_list_identical_fields": same_fields,
        "shared_gene_list_chem_delta": {
            f"{a} - {b}": {n: round(float(chem[tr.drugs.index(a), k]
                                         - chem[tr.drugs.index(b), k]), 3)
                           for k, n in enumerate(chem_names)}
            for a, b in shared},
    }
    assert out["n_distance_channels"] == 0, "this model reads binding-site distances"
    assert out["channels_indexed_by_a_drug"] == 0, \
        "a remaining channel is indexed by the drug set"
    return out


# ---- figure 1: the genotype token --------------------------------------------
def _draw_channel_strip(ax, F):
    """The 49 channels at true proportional width, plus the 11 removed ones."""
    width, base = F["token_width"], F["baseline_token_width"]
    names = [_short(c) for c in F["channels"]]
    removed = [_short(c) for c in F["removed_channels"]]

    ax.set_xlim(-0.6, base + 0.6)
    ax.set_ylim(-1.95, 4.0)
    ax.axis("off")

    # the kept channels: one cell each, grouped. Two shades of the genotype
    # colour alternate so neighbouring groups separate without implying an order.
    shades = [st.SEQ_GENO(0.80 if i % 2 == 0 else 0.52)
              for i in range(len(F["channel_groups"]))]
    for g, col in zip(F["channel_groups"], shades):
        for c in range(g["lo"], g["hi"]):
            ax.add_patch(Rectangle((c + 0.06, 0), 0.88, 0.8, facecolor=col,
                                   edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((g["lo"] + 0.02, -0.02), g["width"] - 0.04, 0.84,
                               facecolor="none", edgecolor=st.GENO, lw=0.9, zorder=3))
    # the channels the A3 baseline appended and this model does not have
    for k in range(len(removed)):
        ax.add_patch(Rectangle((width + k + 0.06, 0), 0.88, 0.8,
                               facecolor=st.N["surface"], edgecolor=st.N["axis"],
                               lw=0.8, ls=(0, (1.6, 1.4)), zorder=2))

    for c, n in enumerate(names + removed):
        ax.text(c + 0.5, 0.92, n, rotation=90, ha="center", va="bottom",
                fontsize=5.6, color=st.N["ink"] if c < width else st.N["muted"])

    spans = [(g["lo"], g["hi"], f"{g['label']}\n{g['width']}") for g in F["channel_groups"]]
    spans.append((width, base, f"{st.GROUP_LABEL['prox']}\n{base - width}"))
    _group_labels(ax, spans, -0.16, drop=0.66, fs=7.6)

    _bracket(ax, 0.02, width - 0.02, 3.42,
             f"{width} channels, every token of this model", st.GENO)
    _bracket(ax, width + 0.02, base - 0.02, 3.42,
             f"{base - width} channels, {F['distance_flag']}", st.N["muted"])
    ax.text(width + (base - width) / 2, -1.25, F["prox_buffer"], ha="center",
            va="top", fontsize=7.0, family="monospace", color=st.N["muted"])
    ax.set_title("Channel groups of the genotype token, at proportional width",
                 pad=4)


def _draw_slot_grid(axo, axn, tr, F):
    """The 19 x 17 slot grid of the traced isolate, and its changed counts."""
    L, Tn = tr.valid.shape
    code = np.full((L, Tn), PAD)
    code[tr.valid] = CHANGED
    code[tr.is_null] = NULL
    cmap = ListedColormap([st.N["surface"], st.SEQ_GENO(0.55), st.GENO])

    st.heat(axo, code, cmap, rows=list(tr.loci),
            cols=["[NULL]"] + [str(s) for s in range(1, Tn)], fs=7.4)
    for y in range(L + 1):
        axo.plot([-0.5, Tn - 0.5], [y - 0.5] * 2, color=st.N["grid"], lw=0.5, zorder=3)
    for x in range(Tn + 1):
        axo.plot([x - 0.5] * 2, [-0.5, L - 0.5], color=st.N["grid"], lw=0.5, zorder=3)
    axo.set_xlabel("token slot within the locus")
    s = F["slots"]
    axo.legend(handles=[
        Patch(facecolor=st.GENO, label=f"[NULL] summary slot ({s['null']})"),
        Patch(facecolor=st.SEQ_GENO(0.55), label=f"changed position ({s['changed']})"),
        Patch(facecolor=st.N["surface"], edgecolor=st.N["axis"],
              label=f"padding ({s['padding']} of {s['total']})")],
        loc="upper left", bbox_to_anchor=(0.0, -0.155), ncol=3, fontsize=8.0,
        handlelength=1.1, handleheight=1.1, columnspacing=1.4)
    axo.set_title(f"Token slots of isolate {F['isolate']}")

    per = F["changed_positions_per_locus"]
    v = np.array([per.get(locus, 0) for locus in tr.loci], float)
    axn.barh(np.arange(L), v, 0.62, color=st.SEQ_GENO(0.55), zorder=3)
    for i, n in enumerate(v):
        if n:
            axn.text(n + v.max() * 0.04, i, f"{int(n)}", va="center", ha="left",
                     fontsize=7.8, family="monospace", color=st.N["ink"], zorder=4)
    axn.set_xlim(0, v.max() * 1.42)
    axn.set_xticks([0, v.max()])
    axn.set_xticklabels(["0", f"{int(v.max())}"], fontsize=7.4)
    axn.set_xlabel(f"changed positions (n = {F['slots']['changed']} over "
                   f"{F['n_loci_with_changes']} loci)")
    axn.tick_params(labelleft=False, axis="y", length=0)
    st.tidy(axn, spines=("top", "right", "left"), grid="x")


def _draw_slot_profile(ax, tr, F):
    """One real occupied slot, as all 49 of its channel values."""
    e = F["example_slot"]
    li = tr.loci.index(e["locus"])
    v = tr.x[li, e["slot"]]
    width = F["token_width"]
    x = np.arange(width)
    ax.bar(x, v, 0.76, color=[st.GENO if t >= 0 else st.N["muted"] for t in v],
           zorder=3)
    ax.axhline(0, color=st.N["ink"], lw=0.9, zorder=4)
    for g in F["channel_groups"][1:]:
        ax.axvline(g["lo"] - 0.5, color=st.N["grid"], lw=0.8, zorder=1)
    span = float(np.abs(v).max()) or 1.0
    ax.set_ylim(-span * 1.30, span * 1.42)
    for xi, t in zip(x, v):
        if t != 0:
            ax.text(xi, t + np.sign(t) * span * 0.05, f"{t:.2f}", ha="center",
                    va="bottom" if t > 0 else "top", fontsize=6.0,
                    color=st.N["ink"], rotation=90)
    ax.set_xlim(-0.8, width - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(c) for c in F["channels"]], rotation=90, fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylabel("channel value")
    st.tidy(ax, spines=("top", "right", "bottom"), grid="y")
    # the group names go below the rotated channel names, whose height depends
    # on the longest name, so the offset is measured rather than guessed
    h_in = ax.figure.get_size_inches()[1] * ax.get_position().height
    per_pt = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (h_in * 72.0)
    longest = max(len(_short(c)) for c in F["channels"])
    y0 = ax.get_ylim()[0] - (longest * 0.58 * 5.8 + 14) * per_pt
    _group_labels(ax, [(g["lo"] - 0.5, g["hi"] - 0.5, g["label"])
                       for g in F["channel_groups"]],
                  y0, drop=22 * per_pt, fs=7.6)
    ax.set_title(f"Channel values of one occupied slot: {e['locus']} slot "
                 f"{e['slot']}, {e['label']}")
    st.shape(ax, f"x[{li}, {e['slot']}]  ({width},)", x=1.004, y=0.92)


def _draw_genotype_channels(tr):
    F = facts(tr)
    fig = plt.figure(figsize=(13.8, 11.9))
    gs = GridSpec(3, 1, height_ratios=[2.05, 4.15, 3.05], hspace=0.50,
                  left=0.075, right=0.975, top=0.950, bottom=0.075, figure=fig)
    axc = fig.add_subplot(gs[0])
    g1 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[12, 4.6],
                                 wspace=0.035)
    axo = fig.add_subplot(g1[0])
    axn = fig.add_subplot(g1[1], sharey=axo)
    axp = fig.add_subplot(gs[2])

    _draw_channel_strip(axc, F)
    _draw_slot_grid(axo, axn, tr, F)
    _draw_slot_profile(axp, tr, F)
    for ax, letter in ((axc, "a"), (axo, "b"), (axp, "c")):
        st.panel(ax, letter, dx=-0.055, dy=1.04)
    return fig


# ---- figure 2: the drug side -------------------------------------------------
#: x spans of the gene-token table's columns, in axes data units
_COLS = [("drug", 0.000, 0.098), ("gene", 0.098, 0.162),
         ("ec1", 0.162, 0.214), ("ec2", 0.214, 0.276), ("ec3", 0.276, 0.346),
         ("category", 0.346, 0.556), ("essential", 0.556, 0.620),
         ("is_target", 0.620, 0.684), ("is_activator", 0.684, 0.756),
         ("has_structure", 0.756, 0.828), ("prox_closest", 0.828, 0.912),
         ("frac_within_8A", 0.912, 1.000)]


def _draw_gene_tokens(ax, tr, F):
    """All 33 gene-token slots, every categorical and continuous field."""
    cat, cont = tr.repr_.cat, tr.repr_.cont
    mask = tr.drug_tok_mask
    D, G = mask.shape
    cat_names, cont_names = F["cat_fields"], F["cont_fields"]
    vocab = F["cat_vocabulary"]
    binary = {n: bool(np.isin(cont[..., k][mask], (0.0, 1.0)).all())
              for k, n in enumerate(cont_names)}
    cmax = {n: float(cont[..., k][mask].max()) or 1.0
            for k, n in enumerate(cont_names)}
    x = {k: (lo, hi) for k, lo, hi in _COLS}

    ax.set_xlim(0, 1)
    ax.set_ylim(D * G - 0.5, -0.5)
    ax.axis("off")

    for key, lo, hi in _COLS:
        label = {"drug": "drug", "gene": "gene"}.get(key) or st.FIELD_LABEL[key]
        ax.text((lo + hi) / 2, -0.95, label, ha="center", va="bottom", fontsize=7.6,
                color=st.N["ink2"], linespacing=1.1)
    ax.plot([0, 1], [-0.62] * 2, color=st.N["axis"], lw=0.8, clip_on=False)
    for lo, name in ((x["ec1"][0], f"{len(cat_names)} categorical fields"),
                     (x["is_target"][0], f"{len(cont_names)} continuous fields")):
        hi = x["essential"][1] if "categorical" in name else 1.0
        ax.text((lo + hi) / 2, -2.95, name, ha="center", va="bottom", fontsize=8.6,
                color=st.DRUG, fontweight="semibold")
        ax.plot([lo, hi], [-2.85] * 2, color=st.DRUG, lw=1.4, solid_capstyle="butt",
                clip_on=False)

    for i in range(D):
        for t in range(G):
            r = i * G + t
            if t == 0:
                ax.text(x["drug"][0], r, st.dlab(tr.drugs[i]), ha="left",
                        va="center", fontsize=8.0, color=st.N["ink"])
                if i:
                    ax.plot([0, 1], [r - 0.5] * 2, color=st.N["axis"], lw=0.6)
            if not mask[i, t]:
                ax.text(np.mean(x["gene"]), r, "(no token)", ha="center",
                        va="center", fontsize=7.2, color=st.N["axis"], style="italic")
                continue
            ax.text(np.mean(x["gene"]), r, tr.gene_names[i][t], ha="center",
                    va="center", fontsize=8.0, color=st.N["ink"], style="italic")
            for k, n in enumerate(cat_names):
                v = vocab.get(n, [])
                idx = int(cat[i, t, k])
                s = v[idx] if idx < len(v) else "UNKNOWN"
                if not s:
                    s = "(blank)"
                ax.text(np.mean(x[n]), r, s, ha="center", va="center",
                        fontsize=6.3 if n == "category" else 7.4,
                        color=st.N["ink"] if idx < len(v) - 1 else st.N["muted"])
            for k, n in enumerate(cont_names):
                val = float(cont[i, t, k])
                lo, hi = x[n]
                shade = val / cmax[n]
                ax.add_patch(Rectangle((lo + 0.004, r - 0.42), hi - lo - 0.008, 0.84,
                                       facecolor=st.SEQ_DRUG(0.12 + 0.80 * shade),
                                       edgecolor="none", zorder=1))
                ax.text((lo + hi) / 2, r, _num(val, binary[n]), ha="center",
                        va="center", fontsize=7.4, zorder=2,
                        color=st.N["surface"] if shade > 0.62 else st.N["ink"])
    ax.set_title(f"Every field of all {F['gene_token_slots']} gene-token slots "
                 f"({F['gene_tokens_used']} carry a gene)", pad=64)


def _draw_drug_context(axk, axh, tr, F):
    """The drug context: class and the six chemistry z-scores, 11 drugs."""
    chem = tr.repr_.ctx_cont
    names = F["chem_fields"]
    D = len(tr.drugs)

    axk.set_xlim(0, 1)
    axk.set_ylim(D - 0.5, -0.5)
    axk.axis("off")
    axk.text(0.0, -0.80, "drug", ha="left", va="bottom", fontsize=7.6,
             color=st.N["ink2"])
    axk.text(0.56, -0.80, "drug class", ha="left", va="bottom", fontsize=7.6,
             color=st.N["ink2"])
    for i, d in enumerate(tr.drugs):
        axk.text(0.0, i, st.dlab(d), ha="left", va="center", fontsize=8.2,
                 color=st.N["ink"])
        axk.text(0.56, i, str(F["drug_class"][d]), ha="left", va="center",
                 fontsize=7.6, color=st.DRUG)
    axk.set_title(f"Drug context: class and {len(names)} chemistry z-scores", pad=16)

    st.heat(axh, chem, st.DIV_DRUG, rows=None, cols=names, vcenter=True,
            cbar=True, label="z-score over the 11 drugs", fs=7.6)
    span = float(np.abs(chem).max()) or 1.0
    for i in range(D):
        for k in range(chem.shape[1]):
            v = float(chem[i, k])
            axh.text(k, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.0,
                     color=st.N["surface"] if abs(v) > 0.66 * span else st.N["ink"])
    axh.tick_params(labelleft=False)
    axh.set_title(f"ctx_cont  {tuple(chem.shape)}", loc="right", fontsize=7.5,
                  fontweight="normal", family="monospace", color=st.N["ink2"],
                  pad=6)


def _draw_shared_pair(axm, axb, tr, F):
    """A drug pair that shares a gene list, field by field."""
    a, b = F["shared_gene_list"][0]
    ia, ib = tr.drugs.index(a), tr.drugs.index(b)
    cat, cont, chem = tr.repr_.cat, tr.repr_.cont, tr.repr_.ctx_cont
    genes = tr.gene_names[ia]
    cols = ([(n, np.array_equal(cat[ia, :, k], cat[ib, :, k]))
             for k, n in enumerate(F["cat_fields"])]
            + [(n, bool(np.allclose(cont[ia, :, k], cont[ib, :, k])))
               for k, n in enumerate(F["cont_fields"])]
            + [("class", F["drug_class"][a] == F["drug_class"][b])]
            + [(n, bool(chem[ia, k] == chem[ib, k]))
               for k, n in enumerate(F["chem_fields"])])

    axm.set_xlim(-0.5, len(cols) - 0.5)
    axm.set_ylim(len(genes) - 0.5, -0.5)
    axm.set_aspect("equal", adjustable="box", anchor="N")
    for j, (n, same) in enumerate(cols):
        for i in range(len(genes)):
            axm.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84,
                                    facecolor=st.DRUG if same else st.N["surface"],
                                    edgecolor=st.DRUG if same else st.N["axis"],
                                    lw=0.8, zorder=2))
    axm.set_xticks(range(len(cols)))
    axm.set_xticklabels([n for n, _ in cols], rotation=90, fontsize=7.0)
    axm.set_yticks(range(len(genes)))
    axm.set_yticklabels(genes, fontsize=8.2, style="italic")
    axm.tick_params(length=0)
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.legend(handles=[Patch(facecolor=st.DRUG, label="identical in both drugs"),
                        Patch(facecolor=st.N["surface"], edgecolor=st.N["axis"],
                              label="differs between the two drugs")],
               loc="upper left", bbox_to_anchor=(0.0, -1.65), ncol=2, fontsize=8.0,
               handlelength=1.1, handleheight=1.1, columnspacing=1.4)
    axm.set_title(f"{st.dlab(a)} against {st.dlab(b)}, field by field "
                  f"(gene tokens: {', '.join(genes)})", pad=8)

    names = F["chem_fields"]
    x = np.arange(len(names))
    for off, i, col in ((-0.20, ia, st.DRUG), (0.20, ib, st.SEQ_DRUG(0.52))):
        axb.bar(x + off, chem[i], 0.38, color=col, label=st.dlab(tr.drugs[i]),
                zorder=3)
    for off, i in ((-0.20, ia), (0.20, ib)):
        for xi, v in zip(x, chem[i]):
            axb.text(xi + off, v + np.sign(v) * 0.08, f"{v:+.2f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=6.6,
                     color=st.N["ink"], rotation=90)
    axb.axhline(0, color=st.N["ink"], lw=0.9, zorder=4)
    axb.set_xticks(x)
    axb.set_xticklabels(names, fontsize=7.6)
    axb.set_ylabel("z-score over the 11 drugs")
    lim = float(np.abs(chem[[ia, ib]]).max()) or 1.0
    axb.set_ylim(-lim * 1.65, lim * 1.65)
    axb.legend(loc="upper left", fontsize=8.0, ncol=2, handlelength=1.1)
    st.tidy(axb, grid="y")
    axb.set_title("Chemistry z-scores of the two drugs", pad=8)


def _draw_drug_fields(tr):
    F = facts(tr)
    D, G = tr.drug_tok_mask.shape
    fig = plt.figure(figsize=(14.2, 14.8))
    gs = GridSpec(3, 1, height_ratios=[D * G, 14, 12], hspace=0.30,
                  left=0.055, right=0.975, top=0.958, bottom=0.055, figure=fig)
    axt = fig.add_subplot(gs[0])
    g1 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.0, 2.1],
                                 wspace=0.06)
    axk, axh = fig.add_subplot(g1[0]), fig.add_subplot(g1[1])
    g2 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[1.55, 1.0],
                                 wspace=0.20)
    axm, axb = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])

    _draw_gene_tokens(axt, tr, F)
    _draw_drug_context(axk, axh, tr, F)
    _draw_shared_pair(axm, axb, tr, F)
    st.panel(axt, "a", dx=-0.032, dy=1.055)
    st.panel(axk, "b", dx=-0.075, dy=1.055)
    st.panel(axm, "c", dx=-0.045, dy=1.055)
    return fig


_DRAW = {"arch_genotype_channels": _draw_genotype_channels,
         "arch_drug_fields": _draw_drug_fields}


def draw(stem, tr=None):
    if stem not in _DRAW:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _DRAW[stem](T.load() if tr is None else tr)


def main():
    tr = T.load()
    F = facts(tr)
    print(f"{F['run']} ({F['arm']}, {F['drug_repr']}), isolate {F['isolate']}")
    print(f"  token width {F['token_width']} = "
          + " + ".join(f"{g['group']} {g['width']}" for g in F["channel_groups"]))
    print(f"  distance channels {F['n_distance_channels']}; the "
          f"{F['baseline_token_width']}-channel baseline had "
          f"{len(F['removed_channels'])} ({F['distance_flag']})")
    print(f"  channels naming a drug {F['channels_indexed_by_a_drug']}; "
          f"{F['prox_buffer']}")
    s = F["slots"]
    print(f"  slots {s['total']} = {s['null']} [NULL] + {s['changed']} changed "
          f"+ {s['padding']} padding, over {F['n_loci_with_changes']} loci "
          f"({F['changed_columns_before_cap']} changed columns before the cap)")
    print(f"  per locus {F['changed_positions_per_locus']}")
    e = F["example_slot"]
    print(f"  example slot {e['locus']} {e['slot']} ({e['label']}): "
          f"{len(e['nonzero'])} non-zero channels {e['nonzero']}")
    print(f"  gene tokens {F['gene_tokens_used']} of {F['gene_token_slots']} slots; "
          f"categorical {list(zip(F['cat_fields'], F['cat_sizes']))}")
    print(f"  continuous {F['cont_range']}")
    print(f"  chemistry {F['chem_fields']}, {F['n_classes']} classes")
    print(f"  shared gene lists {F['shared_gene_list']}")
    print(f"  identical fields  {F['shared_gene_list_identical_fields']}")
    print(f"  chemistry deltas  {F['shared_gene_list_chem_delta']}")
    for stem in STEMS:
        fig = draw(stem, tr)
        st.save(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
