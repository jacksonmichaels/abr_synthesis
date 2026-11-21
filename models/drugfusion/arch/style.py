"""Shared drawing surface for the DrugFusion architecture figures.

Every figure in `models/drugfusion/arch/` imports this and nothing else for
colour, saving and axis furniture, so the set reads as one system.

Rules this module exists to enforce (user conventions, HANDOFF.md s10):

  * **Titles name the subject, never a conclusion.** `save()` refuses a title
    containing a verdict word, so a conclusion cannot reach a rendered image.
  * **No explanatory asides inside the artwork.** `save()` also scans every
    text artist for aside phrases ("note that", "see text", "for reference").
  * Both `.png` and `.pdf`, `pdf.fonttype 42`, pure white background.
  * One colour, one meaning, from `common/paper_style.py`: the genotype side is
    copper, anything the drug conditions is dusty pink.
"""
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import paper_style as ps                                   # noqa: E402

OUT = ROOT / "outputs" / "results" / "figures" / "drugfusion"

# ---- one colour, one meaning -------------------------------------------------
N = ps.NEUTRAL
GENO = ps.MODEL["locusfusion"]          # the genotype side: tokens, stage 1, z
DRUG = ps.MODALITY["biophysical"]       # the drug side, and anything drug-conditioned
JOIN = N["ink2"]                        # structure that belongs to neither side

#: signed values: the side's colour above zero, grey below, white at zero
DIV_GENO = ps.diverging_cmap(pos=GENO)
DIV_DRUG = ps.diverging_cmap(pos=DRUG)
#: unsigned magnitudes
SEQ_GENO = LinearSegmentedColormap.from_list("geno_seq", [N["surface"], *ps.ramp(GENO, 6)[::-1]])
SEQ_DRUG = LinearSegmentedColormap.from_list("drug_seq", [N["surface"], *ps.ramp(DRUG, 6)[::-1]])

#: the eight channel groups of the canonical 49-channel genotype token
GROUP_LABEL = {"dna": "DNA base", "regulatory": "promoter base",
               "bio": "residue\nproperties", "d_bio": "change from\nH37Rv",
               "consequence": "consequence", "phase": "codon\nphase",
               "is_null": "[NULL]", "residue": "residue identity",
               "prox": "binding-site proximity"}

#: the ten annotation fields of a dense gene token
FIELD_LABEL = {"ec1": "EC class", "ec2": "EC level 2", "ec3": "EC level 3",
               "category": "functional\ncategory", "essential": "essentiality",
               "is_target": "is target", "is_activator": "is activator",
               "has_structure": "has structure",
               "prox_closest": "closest\nresidue\nproximity",
               "frac_within_8A": "fraction of\nsite within 8 A"}

DRUG_LABEL = {"AMIKACIN": "Amikacin", "CAPREOMYCIN": "Capreomycin",
              "ETHAMBUTOL": "Ethambutol", "ETHIONAMIDE": "Ethionamide",
              "ISONIAZID": "Isoniazid", "KANAMYCIN": "Kanamycin",
              "LEVOFLOXACIN": "Levofloxacin", "MOXIFLOXACIN": "Moxifloxacin",
              "PYRAZINAMIDE": "Pyrazinamide", "RIFAMPICIN": "Rifampicin",
              "STREPTOMYCIN": "Streptomycin", "OFLOXACIN": "Ofloxacin",
              "PROTHIONAMIDE": "Prothionamide", "RIFABUTIN": "Rifabutin",
              "CYCLOSERINE": "Cycloserine", "AMOXICILLIN": "Amoxicillin",
              "PARA-AMINOSALICYLIC_ACID": "Para-aminosalicylic acid"}


def dlab(d):
    """Full drug name, title case. Never a 4-letter stub on an axis."""
    return DRUG_LABEL.get(d, d.replace("_", " ").title())


def apply():
    """rcParams for every architecture figure. Idempotent."""
    ps.apply()
    mpl.rcParams.update({
        "figure.facecolor": N["surface"], "axes.facecolor": N["surface"],
        "savefig.facecolor": N["surface"], "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": N["axis"], "axes.labelcolor": N["ink"],
        "text.color": N["ink"], "xtick.color": N["ink2"], "ytick.color": N["ink2"],
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "font.size": 9, "legend.frameon": False,
    })


apply()

# ---- the two conventions, enforced at save time ------------------------------
#: words that turn a title into a claim rather than a subject
_VERDICT = re.compile(
    r"\b(bett?er|worse|wins?|loses?|beats?|ties?|fails?|pays?|buys?|cheap(er)?|"
    r"free|unnecessary|useless|redundant|negligible|nothing|suffic\w*|"
    r"matters?|enough|improv\w*|outperform\w*|superior|best|worst|should|must|"
    r"no (?:gain|cost|difference|effect|change))\b", re.I)
#: asides that belong in the caption or the prose, not in the image
_ASIDE = re.compile(
    r"(note that|see (the )?(text|note|caption|prose)|for reference|"
    r"axis starts|would be chance|called out in|^note:)", re.I)
#: an aside phrase is allowed inside these artists (they are results, not remarks)
_ASIDE_OK = ("chance", "p =", "n =")


def _titles(fig):
    """Every title string, whatever `axes.titlelocation` is set to.

    `set_title` writes the artist named by `axes.titlelocation`, and
    `get_title()` reads the CENTRE one, so a left-titled figure answers `''` to
    the naive check. This module sets titlelocation to left, so reading only the
    centre title would make the convention check silently pass everything.
    """
    for ax in fig.get_axes():
        for loc in ("left", "center", "right"):
            t = ax.get_title(loc=loc)
            if t:
                yield t, ax


def _artists(fig):
    """Every Text artist drawn into the figure: titles, labels, annotations,
    legend entries, suptitle."""
    for ax in fig.get_axes():
        for ch in ax.get_children():
            if isinstance(ch, Text):
                yield ch
        for axis in (ax.xaxis, ax.yaxis):
            yield axis.label
            yield from (t for t in axis.get_ticklabels())
        lg = ax.get_legend()
        if lg is not None:
            yield from lg.get_texts()
    yield from fig.texts


def check(fig, stem=""):
    """Raise if the artwork carries a conclusion or an explanatory aside.

    Titles and the suptitle are checked for verdict words; every Text artist is
    checked for asides. Statistical annotations that are themselves results
    (n, p, a CI, a reference line named with its value) are allowed through.
    """
    bad = []
    for s, _ax in _titles(fig):
        if _VERDICT.search(s):
            bad.append(f"title states a conclusion: {s!r}")
    for t in fig.texts:
        s = t.get_text() or ""
        if s and t.get_fontsize() >= 13 and _VERDICT.search(s):
            bad.append(f"suptitle states a conclusion: {s!r}")
    for t in _artists(fig):
        s = (t.get_text() or "")
        if _ASIDE.search(s) and not any(k in s.lower() for k in _ASIDE_OK):
            bad.append(f"explanatory aside in the image: {s!r}")
    if bad:
        raise AssertionError(f"{stem or 'figure'} breaks a figure convention:\n  "
                             + "\n  ".join(bad))


def save(fig, stem, outdir=OUT):
    """Write `<stem>.png` and `<stem>.pdf` after the convention check."""
    check(fig, stem)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    png, pdf = outdir / f"{stem}.png", outdir / f"{stem}.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    print(f"[ok] {png}  ({fig.get_size_inches()[0]:.1f} x "
          f"{fig.get_size_inches()[1]:.1f} in)")
    return png


# ---- axis furniture ----------------------------------------------------------
def tidy(ax, spines=("top", "right"), grid=None):
    """Drop spines; optional light grid on one axis ('x', 'y' or None)."""
    for s in spines:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=N["grid"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    return ax


def panel(ax, letter, title=None, dx=-0.06, dy=1.02):
    """Bold panel letter outside the axes, with an optional subject title."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="bottom", ha="right", color=N["ink"])
    if title:
        ax.set_title(title)
    return ax


def heat(ax, M, cmap, rows=None, cols=None, vcenter=False, every=None,
         cbar=False, label="", rot=0, fs=7):
    """A matrix as a heatmap with named axes. Returns the image.

    `rows` / `cols` label the axes; `every` thins column ticks (for d_model=128
    use every=16). `vcenter=True` makes the scale symmetric about zero, which is
    required for any diverging map so that white means exactly zero.
    """
    M = np.asarray(M, dtype=float)
    kw = {}
    if vcenter:
        v = float(np.nanmax(np.abs(M))) or 1.0
        kw = dict(vmin=-v, vmax=v)
    im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest", **kw)
    ax.set_yticks(range(len(rows)) if rows is not None else [])
    if rows is not None:
        ax.set_yticklabels(rows, fontsize=fs)
    if cols is not None:
        idx = range(0, len(cols), every) if every else range(len(cols))
        ax.set_xticks(list(idx))
        ax.set_xticklabels([cols[i] for i in idx], fontsize=fs, rotation=rot,
                           ha="right" if rot else "center")
    elif every:
        ax.set_xticks(list(range(0, M.shape[1], every)))
        ax.set_xticklabels([str(i) for i in range(0, M.shape[1], every)], fontsize=fs)
    else:
        ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=fs, length=0)
        if label:
            cb.set_label(label, fontsize=fs)
    return im


def shape(ax, s, x=1.005, y=0.5, color=None):
    """A tensor shape in mono type, hung off the right edge of an axes."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7.5, family="monospace",
            va="center", ha="left", color=color or N["ink2"])


def fmt_params(n):
    """870401 -> '870,401'."""
    return f"{int(n):,}"
