"""Writing a poster-sized map, and cutting it up so it can be looked at.

    apply_style        rcParams a map needs (text stays text in the PDF)
    check_conventions  refuse a title that states a conclusion, or an aside
    save_poster        the check, then <stem>.png, <stem>.pdf, <stem>_preview.png
    crops              a downscaled whole plus full-resolution tiles per region

A map is too large to judge from one image. `crops` writes what a reviewer
actually needs: the whole thing small, to see the routing, and every region at
full resolution in tiles small enough to read, to see the labels.
"""
import re
from pathlib import Path

import matplotlib as mpl
from matplotlib.text import Text

from .canvas import NEUTRAL

#: every poster written in this process: {"stem", "png", "pdf", "preview",
#: "size_in", "dpi", "regions"}. `render` reads it to find what to crop.
SAVED: list = []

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


def apply_style(N=NEUTRAL):
    """rcParams for a map. Call once, before the first figure is created. A
    project with its own palette module applies that instead (or as well)."""
    mpl.rcParams.update({
        "figure.facecolor": N["surface"], "axes.facecolor": N["surface"],
        "savefig.facecolor": N["surface"], "savefig.transparent": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": N["axis"], "axes.labelcolor": N["ink"],
        "text.color": N["ink"], "xtick.color": N["ink2"], "ytick.color": N["ink2"],
        "font.size": 9, "legend.frameon": False,
    })


def check_conventions(fig, stem=""):
    """Raise if the artwork carries a conclusion or an explanatory aside.

    Large text (the headline, section headers, axes titles) is checked for
    verdict words; every text artist is checked for asides. Arrow labels are
    operation names and are not titles, so "add the five matrices" passes.
    """
    bad = []
    texts = list(fig.texts)
    for ax in fig.get_axes():
        texts += [c for c in ax.get_children() if isinstance(c, Text)]
        texts += [ax.xaxis.label, ax.yaxis.label]
        for loc in ("left", "center", "right"):
            s = ax.get_title(loc=loc)
            if s and _VERDICT.search(s):
                bad.append(f"title states a conclusion: {s!r}")
    for t in texts:
        s = t.get_text() or ""
        if s and t.get_fontsize() >= 13 and _VERDICT.search(s):
            bad.append(f"headline states a conclusion: {s!r}")
        if _ASIDE.search(s):
            bad.append(f"explanatory aside in the image: {s!r}")
    if bad:
        raise AssertionError(f"{stem or 'figure'} breaks a figure convention:\n  "
                             + "\n  ".join(sorted(set(bad))))


def save_poster(fig, stem, outdir, dpi=140, dpi_preview=26, check=check_conventions):
    """The convention check, then a preview PNG, the PDF and the zoomable PNG.

    The PNG is deliberately not written at print resolution: a 46 x 90 in canvas
    at 200 dpi is a 165-megapixel raster. 140 dpi keeps 6 pt labels readable
    when zoomed and the file at a few MB; the PDF keeps text as text.
    `check` is the project's own convention check if it has one.
    """
    if check is not None:
        check(fig, stem)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    w, h = (float(v) for v in fig.get_size_inches())
    rec = {"stem": stem, "size_in": (w, h), "dpi": dpi,
           "preview": outdir / f"{stem}_preview.png", "pdf": outdir / f"{stem}.pdf",
           "png": outdir / f"{stem}.png"}
    for kind, d in (("preview", dpi_preview), ("pdf", None), ("png", dpi)):
        p = rec[kind]
        fig.savefig(p, dpi=d, bbox_inches=None) if d else \
            fig.savefig(p, bbox_inches=None)
        px = f"{round(w * d)} x {round(h * d)} px, " if d else ""
        print(f"[ok] {p}  ({px}{p.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"[ok] {stem}: {w:.1f} x {h:.1f} in", flush=True)
    canvas = getattr(fig, "_matrix_map_canvas", None)
    rec["regions"] = canvas.regions() if canvas is not None else \
        [("poster", 0.0, 0.0, w, h)]
    SAVED.append(rec)
    return [rec["preview"], rec["pdf"], rec["png"]]


def crops(png, outdir, regions=None, dpi=None, tile_px=2200, overlap_px=160,
          whole_px=2000):
    """Cut a rendered map into images small enough to inspect.

    Writes `whole.png` (longest side `whole_px`) and, for each region, tiles of
    at most `tile_px` square at full resolution, named
    `<nn>_<region>_r<row>c<col>.png` in reading order. `regions` are
    (name, x0, y0, x1, y1) in inches from the top-left as `Canvas.regions()`
    returns them, with `dpi` the PNG's; without them the whole image is tiled.
    Returns the list of files written.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None            # a poster is large on purpose
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("*.png"):         # tiles of an older layout mislead
        if re.fullmatch(r"\d\d_.+_r\d+c\d+\.png", old.name):   # only our own tiles
            old.unlink()
    im = Image.open(png).convert("RGB")
    W, H = im.size
    written = []
    s = whole_px / max(W, H)
    p = outdir / "whole.png"
    im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS).save(p)
    written.append(p)
    if regions and dpi:
        boxes = [(n, round(x0 * dpi), round(y0 * dpi), round(x1 * dpi), round(y1 * dpi))
                 for n, x0, y0, x1, y1 in regions]
    else:
        boxes = [("poster", 0, 0, W, H)]
    step = tile_px - overlap_px
    for k, (name, x0, y0, x1, y1) in enumerate(boxes, 1):
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "region"
        nc = max(1, -(-(x1 - x0 - overlap_px) // step))
        nr = max(1, -(-(y1 - y0 - overlap_px) // step))
        for r in range(nr):
            for c in range(nc):
                bx, by = x0 + c * step, y0 + r * step
                tile = im.crop((bx, by, min(bx + tile_px, x1), min(by + tile_px, y1)))
                p = outdir / f"{k:02d}_{slug}_r{r + 1}c{c + 1}.png"
                tile.save(p)
                written.append(p)
    print(f"[ok] {len(written)} review images in {outdir}", flush=True)
    return written
