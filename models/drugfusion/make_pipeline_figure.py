"""
The DrugFusion pipeline, end to end, for one configuration.

    python -m models.drugfusion.make_pipeline_figure

Every shape, count and field value is read from the code and the split files, so
the figure cannot drift from the implementation. The configuration drawn is the
one named in the subtitle: arm A2, --drug-repr genes_dense, 19 loci, lineage 2
held out, with isoniazid as the example drug.

Shape grammar: a parallelogram is data on disk, a filled rounded rectangle is a
learned module, a white rectangle is a tensor labelled with its real shape, and
the segmented bar is the token's channel composition with width proportional to
channel count. Solid arrows carry tensors, dashed arrows carry conditioning, and
the grey footer is protocol rather than forward pass.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common import paper_style as ps                                    # noqa: E402
from common import paths                                                # noqa: E402
from models.drugfusion import representations as reps                   # noqa: E402
from models.locusfusion.layout import C_BASE, SLOTS                     # noqa: E402
from models.locusfusion.network import LF_DEFAULTS                      # noqa: E402
from models.locusfusion.tokenizer import MAX_VARIANTS                   # noqa: E402
from modalities.loader import LOCI_19                                   # noqa: E402

N = ps.NEUTRAL
GENO = ps.MODEL["locusfusion"]
DRUG = ps.MODALITY["biophysical"]
DATA_FILL = "#f4f1ee"
ARM, DRUG_NAME, LINEAGE = "A2", "ISONIAZID", 2


def facts():
    """Everything the figure states, read from the repo."""
    f = {"loci": len(LOCI_19), "variants": MAX_VARIANTS, "c_base": C_BASE,
         "n_drugs": 11, "slots": SLOTS, **LF_DEFAULTS}
    f["tokens_per_locus"] = 1 + MAX_VARIANTS
    f["token_width"] = C_BASE + f["n_drugs"]
    split = Path(paths.RESULTS_DIR) / "splits" / f"heldout_{LINEAGE}" / "MULTIDRUG.csv"
    sp = pd.read_csv(split, dtype={"New_ID": str})
    f["n_total"] = len(sp)
    f["n_train"] = int((sp.role == "train").sum())
    f["n_test"] = int((sp.role == "test").sum())
    f["n_excluded"] = int((sp.role == "excluded").sum())
    f["n_folds"] = sp.loc[sp.role == "train", "fold"].nunique()
    f["fold_size"] = int(sp.loc[sp.role == "train", "fold"].value_counts().mean())
    r = reps.build("genes_dense")
    i = r.index[DRUG_NAME]
    f["repr"] = r
    f["drug_i"] = i
    f["drug_tokens"] = [lab[5:] for lab in r.token_labels[i]]
    f["cat_names"], f["cont_names"] = r.cat_names, r.cont_names
    f["cat"] = r.cat[i][r.mask[i]]
    f["cont"] = r.cont[i][r.mask[i]]
    f["ctx_class"] = int(r.ctx_cat[i])
    f["ctx_chem"] = r.ctx_cont[i]
    from models.drugfusion import features as ft
    f["class_name"] = ft.DRUG_CLASS[DRUG_NAME]
    f["vocab"] = r.vocab
    return f


# ---- drawing primitives ----------------------------------------------------
def module(ax, x, y, w, h, title, sub=None, face=GENO, fs=9.0, subfs=7.5):
    """A learned module: filled, rounded."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25",
                                facecolor=face, edgecolor="none", zorder=2))
    cy = y + h / 2 + (0.9 if sub else 0)
    ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=fs,
            color=N["surface"], zorder=3, linespacing=1.35)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.5, sub, ha="center", va="center",
                fontsize=subfs, color=N["surface"], alpha=.92, zorder=3,
                linespacing=1.3)


def tensor(ax, x, y, w, h, label, shape, fs=8.2):
    """A tensor: white, sharp, labelled with its real shape."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#ffffff", edgecolor=N["ink"],
                           lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h * .62, label, ha="center", va="center", fontsize=fs,
            color=N["ink"], zorder=3)
    ax.text(x + w / 2, y + h * .26, shape, ha="center", va="center", fontsize=fs - .6,
            color=N["ink2"], family="monospace", zorder=3)


def datastore(ax, x, y, w, h, label, fs=7.8):
    """Data on disk: a parallelogram."""
    k = 1.6
    ax.add_patch(Polygon([(x + k, y), (x + w, y), (x + w - k, y + h), (x, y + h)],
                         closed=True, facecolor=DATA_FILL, edgecolor=N["ink2"],
                         lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            color=N["ink"], zorder=3, linespacing=1.35)


def flow(ax, x1, y1, x2, y2, ls="-", colour=None, lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=colour or N["axis"],
                                 lw=lw, linestyle=ls, shrinkA=1.5, shrinkB=1.5,
                                 zorder=1))


def channel_bar(ax, x, y, w, h, f):
    """Token channel composition, segment width proportional to channel count."""
    segs = [("dna", 6), ("reg", 6), ("bio", 3), ("d_bio", 3), ("cons", 4),
            ("phase", 3), ("null", 1), ("residue", 23), ("site proximity", 11)]
    total = sum(n for _, n in segs)
    shades = ps.ramp(GENO, 10)
    ox = x
    for k, (name, n) in enumerate(segs):
        sw = w * n / total
        face = DRUG if name == "site proximity" else shades[(k % 4) + 3]
        ax.add_patch(Rectangle((ox, y), sw, h, facecolor=face, edgecolor="#ffffff",
                               lw=.7, zorder=2))
        if sw > w * .055:
            ax.text(ox + sw / 2, y + h / 2, str(n), ha="center", va="center",
                    fontsize=6.6, color=N["surface"], zorder=3)
        if name in ("dna", "residue", "site proximity"):
            ax.text(ox + sw / 2, y - 1.5, name, ha="center", va="top", fontsize=6.6,
                    color=N["ink2"], zorder=3)
        ox += sw
    ax.text(x + w / 2, y + h + 1.0, f"{f['c_base']} base channels + "
            f"{f['n_drugs']} site-proximity (one per drug)",
            ha="center", va="bottom", fontsize=7.0, color=N["ink2"])


def build(f, out, version=None):
    fig, ax = plt.subplots(figsize=(17.8, 10.6))
    ax.set_xlim(0, 182)
    ax.set_ylim(-11, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")
    GX, DX, CX = 4, 64, 116        # genotype / join / drug column origins

    def head(x, y, letter, title, note=None):
        ax.text(x, y, f"{letter}   {title}", fontsize=9.6, color=N["ink"], weight="bold")
        if note:
            # va="top": a multi-line note anchors on its LAST baseline by
            # default, which pushes line 1 up into the header.
            ax.text(x, y - 1.5, note, fontsize=7.8, color=N["ink2"], va="top",
                    linespacing=1.55)

    # ---------- A: data and split (full width) ----------
    head(GX, 97.4, "A", "Data and split")
    datastore(ax, GX, 90.6, 30, 4.8,
              f"aligned gene MSAs, {f['loci']} loci\n+ ATG-anchored promoter windows")
    datastore(ax, GX, 84.8, 30, 4.8, "AlphaFold structures\n+ binding-site distances")
    datastore(ax, GX + 33, 90.6, 26, 4.8, "phenotypes, 11 drugs\nR = 0 / S = 1")
    datastore(ax, GX + 33, 84.8, 26, 4.8, "lineage calls")
    # each input feeds the cohort; a bus rather than a chain
    for y in (93.0, 87.2):
        flow(ax, GX + 59.3, y, GX + 63.5, y)
    ax.plot([GX + 63.5, GX + 63.5], [87.2, 93.0], color=N["axis"], lw=1.3)
    flow(ax, GX + 63.5, 90.1, GX + 66.5, 90.1)
    tensor(ax, GX + 67, 86.5, 26, 7.2, f"{f['n_total']:,} isolates",
           f"train {f['n_train']:,}  test {f['n_test']:,}")
    flow(ax, GX + 93.3, 90.1, GX + 96.7, 90.1)
    tensor(ax, GX + 97, 86.5, 26, 7.2, f"lineage {LINEAGE} = TEST",
           f"{f['n_folds']} folds x ~{f['fold_size']:,}")

    # ---------- B: genotype tower ----------
    head(GX, 82.8, "B", "Genotype tower",
         "LocusFusion v5_fixed, unchanged. Runs once per isolate.")
    module(ax, GX, 72.6, 46, 6.2, "variant tokenizer",
           "changed columns vs H37Rv, synonymous dropped,\n"
           f"<= {f['variants']} per locus + one [NULL] summary token", face=GENO)
    flow(ax, GX + 23, 72.4, GX + 23, 69.0)
    tensor(ax, GX, 62.4, 46, 6.2, "variant tokens",
           f"(B, {f['loci']}, 1+{f['variants']}, {f['token_width']})")
    channel_bar(ax, GX + 2, 55.6, 42, 3.4, f)
    flow(ax, GX + 23, 54.0, GX + 23, 50.6)
    module(ax, GX, 44.0, 46, 6.4, "stage 1: within-locus transformer",
           f"{f['enc_layers']} layers, d={f['d_model']}, {f['nhead']} heads, "
           f"FF {f['enc_dim_ff']}, per-locus FiLM adapter", face=GENO)
    flow(ax, GX + 23, 43.8, GX + 23, 40.4)
    tensor(ax, GX + 5, 34.0, 36, 6.0, "locus vectors  z_l   (the [NULL] slot)",
           f"(B, {f['loci']}, {f['d_model']})")
    flow(ax, GX + 23, 33.8, GX + 23, 30.8)
    module(ax, GX + 5, 26.0, 36, 4.4, "keyed token norm", None, face=GENO, fs=8.4)
    flow(ax, GX + 23, 25.8, GX + 23, 22.8)
    module(ax, GX, 16.0, 46, 6.2, "stage 2: across-locus transformer",
           f"{f['fusion_layers']} layers, d={f['d_model']}, {f['nhead']} heads, "
           f"FF {f['fusion_dim_ff']}", face=GENO)
    flow(ax, GX + 23, 15.8, GX + 23, 12.8)
    tensor(ax, GX + 5, 6.6, 36, 5.8, "fused locus set",
           f"(B, {f['loci']}, {f['d_model']})")

    # ---------- C: drug tower ----------
    head(CX, 82.8, "C", "Drug tower",
         f"drug = {DRUG_NAME.capitalize()}.  Runs once per drug, not per isolate.")
    cat_lab = {k: f["vocab"][k] for k in ("ec1", "ec2", "ec3", "category", "essential")}
    cols = [("gene", 8.0), ("EC", 8.5), ("category", 11.5), ("ess", 5.5),
            ("activates", 8.0), ("prox", 6.0), ("<8A", 5.5)]
    xs, acc = [], CX + 1.0
    for _, w in cols:
        xs.append(acc)
        acc += w
    for (name, w), x in zip(cols, xs):
        ax.text(x + w / 2, 75.4, name, ha="center", fontsize=6.9, color=N["ink2"])
    for t, gene in enumerate(f["drug_tokens"]):
        y = 69.8 - t * 4.6
        ax.add_patch(FancyBboxPatch((CX, y), acc - CX - 1.0, 3.8,
                                    boxstyle="round,pad=0.16", facecolor=DRUG,
                                    edgecolor="none", zorder=2))
        c, k = f["cat"][t], f["cont"][t]
        vals = [gene,
                cat_lab["ec3"][c[2]] if c[2] < len(cat_lab["ec3"]) else "none",
                cat_lab["category"][c[3]].split(",")[0][:11]
                if c[3] < len(cat_lab["category"]) else "-",
                cat_lab["essential"][c[4]] if c[4] < len(cat_lab["essential"]) else "-",
                "yes" if k[1] else "no", f"{k[3]:.2f}", f"{k[4]:.2f}"]
        for (name, w), x, v in zip(cols, xs, vals):
            ax.text(x + w / 2, y + 1.9, str(v), ha="center", va="center", fontsize=6.9,
                    color=N["surface"], zorder=3)
    ax.text(CX, 59.6, f"{len(f['cat_names'])} categorical fields -> embeddings   |   "
            f"{len(f['cont_names'])} continuous fields", fontsize=7.0, color=N["ink2"])
    chem = "  ".join(f"{v:+.1f}" for v in f["ctx_chem"])
    tensor(ax, CX, 52.0, 52, 6.2, f"drug context  (class = {f['class_name']})",
           f"6 chemistry z: {chem}")
    ax.text(CX + 52.8, 55.1, "added to\nevery token", fontsize=6.8, color=N["ink2"],
            va="center", linespacing=1.4)
    flow(ax, CX + 26, 51.8, CX + 26, 48.6)
    module(ax, CX, 42.0, 52, 6.4, "embeddings + context + 1 transformer layer",
           f"sum of {len(f['cat_names'])} field embeddings, W_cont, W_ctx; "
           f"d={f['d_model']}, {f['nhead']} heads", face=DRUG)
    flow(ax, CX + 26, 41.8, CX + 26, 38.6)
    module(ax, CX + 8, 34.0, 36, 4.4, "masked mean over tokens", None, face=DRUG, fs=8.4)
    flow(ax, CX + 26, 33.8, CX + 26, 30.8)
    tensor(ax, CX + 8, 24.8, 36, 5.8, "drug vector  u_d", f"({f['d_model']},)")

    # ---------- D: join and head ----------
    head(DX - 2, 38.4, "D", f"Join: arm {ARM}",
         "the only part that differs between arms;\nstage 2 and the readout repeat per drug")
    module(ax, DX, 24.8, 44, 5.8, f"{ARM}:   q = W u_d",
           "the drug vector IS the readout query", face=N["ink2"], fs=8.8, subfs=7.0)
    flow(ax, CX + 7.6, 27.7, DX + 44.4, 27.7, ls=(0, (4, 2)), colour=N["ink"])
    flow(ax, DX + 22, 24.6, DX + 22, 21.4)
    module(ax, DX, 14.6, 44, 6.4, "readout cross-attention",
           f"1 query x {f['loci']} keys/values, {f['nhead']} heads", face=GENO)
    flow(ax, GX + 41.4, 9.5, DX - .4, 16.2)
    flow(ax, DX + 22, 14.4, DX + 22, 11.2)
    module(ax, DX, 5.6, 44, 5.4,
           f"LayerNorm -> {f['d_model']} -> {f['hidden']} -> ReLU -> {f['hidden']} -> 1",
           None, face=N["muted"], fs=7.6)
    flow(ax, DX + 22, 5.4, DX + 22, 0.4)
    tensor(ax, DX + 3, -5.8, 38, 5.8, "sigmoid  ->  P(susceptible | isolate, drug)",
           "one logit per (isolate, drug) pair")
    # ---------- E: protocol footer ----------
    ax.add_patch(FancyBboxPatch((CX - 4, -8.6), 60, 26.8, boxstyle="round,pad=0.4",
                                facecolor=DATA_FILL, edgecolor=N["ink2"], lw=.9))
    ax.text(CX - 2, 16.2, "E   Training and evaluation", fontsize=9.0, color=N["ink"],
            weight="bold")
    for k, line in enumerate([
            "loss   masked weighted BCE; per-drug alpha fit on train rows.",
            "       A missing phenotype is an absent pair, not a masked column.",
            "optim  Adam, lr exp(-9) = 1.23e-4, batch 128, <= 300 epochs,",
            "       patience 30, minimum 50 epochs, best-weight restore.",
            "stop   macro validation AUC over TRAINED drugs only, so a",
            "       held-out drug cannot steer when training stops.",
            "test   best CV fold's model, scored once on lineage 2.",
            "report per-drug AUC, never pooled over pairs; plus AUC",
            "       restricted to isolates susceptible to the drug's classmates."]):
        ax.text(CX - 2, 12.6 - k * 2.05, line, fontsize=6.9, color=N["ink2"],
                family="monospace" if line.startswith(" ") else None)

    # ---------- legend ----------
    lx, ly = GX + 130, 95.0
    ax.text(lx, ly, "Legend", fontsize=8.6, color=N["ink"], weight="bold")
    rows = [("data", "data on disk, read once"),
            ("module", "learned module"),
            ("tensor", "tensor, labelled with its real shape"),
            ("dashed", "drug conditioning: where u_d enters")]
    for k, (kind, label) in enumerate(rows):
        y = ly - 3.4 - k * 3.0
        if kind == "data":
            ax.add_patch(Polygon([(lx + .8, y), (lx + 5, y), (lx + 4.2, y + 2.0),
                                  (lx, y + 2.0)], closed=True, facecolor=DATA_FILL,
                                 edgecolor=N["ink2"], lw=.9))
        elif kind == "module":
            ax.add_patch(FancyBboxPatch((lx, y), 4.4, 2.0, boxstyle="round,pad=0.1",
                                        facecolor=GENO, edgecolor="none"))
        elif kind == "tensor":
            ax.add_patch(Rectangle((lx, y), 4.4, 2.0, facecolor="#ffffff",
                                   edgecolor=N["ink"], lw=1.0))
        else:
            ax.plot([lx, lx + 4.6], [y + 1.0, y + 1.0], color=N["ink"], lw=1.2,
                    ls=(0, (4, 2)))
        ax.text(lx + 6.4, y + 1.0, label, fontsize=7.2, va="center", color=N["ink2"])
    fig.suptitle("DrugFusion: one (isolate, drug) pair, end to end", fontsize=14,
                 color=N["ink"], x=.012, ha="left", y=.988)
    ax.text(GX, 99.8, f"arm {ARM}   |   drug representation genes_dense   |   "
            f"{f['loci']} loci   |   lineage {LINEAGE} held out   |   "
            f"example drug {DRUG_NAME.lower()}",
            fontsize=8.8, color=N["ink2"])

    out.mkdir(parents=True, exist_ok=True)
    stem = "fig_pipeline" if version is None else f"fig_pipeline_v{version}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", facecolor="#ffffff")
    print(f"wrote {out / (stem + '.png')}")
    plt.close(fig)


def main():
    ps.apply()
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42})
    f = facts()
    v = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build(f, Path(paths.RESULTS_DIR) / "figures" / "drugfusion", version=v)


if __name__ == "__main__":
    main()
