"""A poster measured in inches: labelled matrices, arrows that name one operation.

    Theme        the neutrals and the three arrow kinds (step, conditioned, check)
    Canvas       panels, pills, arrows, rails, sections and bands, addressed in
                 inches with y running DOWN from 0 at the top
    heat         one matrix with named axes
    lim          symmetric colour limit from a percentile of |values|
    separators   a rule wherever a row's group changes
    annotate     the numbers (or strings) written into the cells
    outline      a box round chosen cells
    diverging / sequential   colormaps from one hue

`Canvas` is the low level: every position is given by hand. `flow.Map` sits on
top of it and places panels for you; a poster can mix the two.
"""
import textwrap
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

#: pure greys on pure white; identical to `common.paper_style.NEUTRAL`
NEUTRAL = {"surface": "#ffffff", "ink": "#1a1a1a", "ink2": "#4d4d4d",
           "muted": "#8c8c8c", "grid": "#e8e8e8", "axis": "#bdbdbd"}


@dataclass
class Theme:
    """Colours of everything that is not a matrix."""

    N: dict = field(default_factory=lambda: dict(NEUTRAL))
    step: str = None             # a model step (default: N["ink2"])
    check: str = None            # a check, not a model step (default: N["muted"])
    check_ls: tuple = (0, (2, 2))
    band_fc: str = "#fafafa"
    pill_fc: str = "#f4f1ee"

    def __post_init__(self):
        self.step = self.step or self.N["ink2"]
        self.check = self.check or self.N["muted"]


def diverging(pos, neg=None, N=NEUTRAL):
    """Signed values: `pos` hue above zero, grey below, white at exactly zero."""
    return LinearSegmentedColormap.from_list(
        "mm_div", [neg or N["muted"], N["surface"], pos])


def sequential(color, N=NEUTRAL):
    """Non-negative values: attention, probabilities, post-ReLU activations."""
    return LinearSegmentedColormap.from_list("mm_seq", [N["surface"], color])


def lim(*arrays, q=98):
    """A symmetric colour limit from a high percentile of |value|.

    Pass every matrix of one residual stream together so its panels share a
    scale and can be compared by eye.
    """
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    v = v[np.isfinite(v)]
    return float(np.percentile(np.abs(v), q)) or 1.0


def heat(ax, M, cmap, rows=None, cols=None, rot=0, fs=7):
    """A matrix as a heatmap with named axes. Returns the image."""
    M = np.asarray(M, dtype=float)
    im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(range(len(rows)) if rows is not None else [])
    if rows is not None:
        ax.set_yticklabels(rows, fontsize=fs)
    if cols is not None:
        ax.set_xticks(list(range(len(cols))))
        ax.set_xticklabels(list(cols), fontsize=fs, rotation=rot,
                           ha="right" if rot else "center")
    else:
        ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def separators(ax, keys, color=None, lw=0.8):
    """A rule across the matrix wherever the row's group key changes."""
    for k in range(1, len(keys)):
        if keys[k] != keys[k - 1]:
            ax.axhline(k - 0.5, color=color or NEUTRAL["axis"], lw=lw)


def annotate(ax, M, fmt="{:.2f}", fs=6.0, color=None, flip_above=None,
             flip_color=None):
    """Write each cell's value into it. `M` may hold numbers or strings.

    `fmt` is a format string or a callable. Cells above `flip_above` take
    `flip_color` (white on a dark cell); NaN and empty strings are skipped.
    """
    M = np.asarray(M)
    for r in range(M.shape[0]):
        for k in range(M.shape[1]):
            v = M[r, k]
            if isinstance(v, str):
                s = v
            elif v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
                continue
            else:
                s = fmt(v) if callable(fmt) else fmt.format(v)
            if not s:
                continue
            dark = (flip_above is not None and not isinstance(v, str)
                    and float(v) > flip_above)
            ax.text(k, r, s, ha="center", va="center", fontsize=fs,
                    linespacing=1.05,
                    color=(flip_color or NEUTRAL["surface"]) if dark
                    else (color or NEUTRAL["ink"]))


def outline(ax, cells, color=None, lw=1.2):
    """A box round each (row, column) cell: a drug's target loci, a chosen row."""
    for r, k in cells:
        ax.add_patch(Rectangle((k - 0.5, r - 0.5), 1, 1, fill=False,
                               ec=color or NEUTRAL["ink"], lw=lw, zorder=5))


# =================================================================== the canvas
class Canvas:
    """A poster measured in inches, with y running DOWN from 0 at the top.

    Positions are recorded, not applied. The height of the content is not known
    until the last panel is placed, so `finish()` sets the figure size and then
    moves every axes into place: no part of the layout has to predict the total
    height, and nothing can overflow the canvas.
    """

    def __init__(self, width, theme=None):
        self.W = width
        self.theme = theme or Theme()
        self.N = self.theme.N
        self.fig = plt.figure(figsize=(width, 10.0))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.axis("off")
        self.boxes: dict = {}        # panels: key -> (x, top, w, h, foot)
        self.pills: dict = {}
        self.sections: list = []     # (n, title, rate, x, y)
        self._axes: list = []
        self._bands: list = []       # (x0, y0, x1, y1, name)
        self.ymin = 0.0
        self.H = None

    # ---- geometry ------------------------------------------------------------
    def extend(self, y):
        self.ymin = min(self.ymin, y)

    def axes(self, x, top, w, h):
        ax = self.fig.add_axes([0.0, 0.0, 0.01, 0.01])
        self._axes.append((ax, x, top, w, h))
        self.extend(top - h)
        return ax

    def finish(self, pad=0.9):
        H = -self.ymin + pad
        self.H = H
        self.fig.set_size_inches(self.W, H)
        for ax, x, top, w, h in self._axes:
            ax.set_position([x / self.W, (H + top - h) / H, w / self.W, h / H])
        self.bg.set_position([0, 0, 1, 1])
        self.bg.set_xlim(0, self.W)
        self.bg.set_ylim(-H, 0)
        for x0, y0, x1, y1, _name in self._bands:
            self.bg.add_patch(FancyBboxPatch(
                (x0, y1), x1 - x0, y0 - y1, fc=self.theme.band_fc,
                ec=self.N["axis"], lw=1.0, zorder=0,
                boxstyle="round,pad=0,rounding_size=0.25"))
        self.fig._matrix_map_canvas = self      # `poster.save_poster` reads this
        return self.fig

    def regions(self):
        """Named rectangles of the finished poster, in inches from the top-left:
        [(name, x0, y0, x1, y1)] with y0 < y1 measured DOWNWARD. One per band;
        the whole poster if no band was drawn. `poster.crops` cuts along these.
        """
        if self.H is None:
            raise RuntimeError("regions() is known only after finish()")
        out = [(name or f"band{k + 1}", max(x0, 0.0), max(-y0, 0.0),
                min(x1, self.W), min(-y1, self.H))
               for k, (x0, y0, x1, y1, name) in enumerate(self._bands)]
        return out or [("poster", 0.0, 0.0, self.W, self.H)]

    # ---- pieces --------------------------------------------------------------
    def text(self, x, y, s, fontsize=10, color=None, ha="left", va="bottom", **kw):
        self.extend(y - 0.2)
        return self.bg.text(x, y, s, fontsize=fontsize, ha=ha, va=va,
                            color=color or self.N["ink"], zorder=7, **kw)

    def panel(self, key, x, top, w, h, M, cmap, vmin, vmax, title, rows=None,
              cols=None, dims=True, fs=6.4, grid=False, cbar=True, extend="both",
              xlabel=None, rot=0, title_dy=0.0, foot=None):
        """One labelled matrix. `top` is the top edge of the heatmap, in inches.

        `dims=True` with no `cols` labels the x axis as a learned dimension
        (ticks at the quarters); `foot` is the room the x labels take below the
        heatmap, which is where `bottom()` anchors start.
        """
        ax = self.axes(x, top, w, h)
        im = heat(ax, M, cmap, rows=rows, cols=cols, fs=fs, rot=rot)
        im.set_clim(vmin, vmax)
        M = np.asarray(M, dtype=float)
        if cols is None and dims:
            n = M.shape[1]
            ticks = sorted({0, n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 1} - {-1})
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(k + 1) for k in ticks], fontsize=fs)
            ax.set_xlabel(xlabel or f"learned dimension (1 to {n})", fontsize=fs,
                          color=self.N["ink2"], labelpad=1)
        if grid:
            ax.set_xticks(np.arange(M.shape[1] + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(M.shape[0] + 1) - 0.5, minor=True)
            ax.grid(which="minor", color=self.N["surface"], lw=0.6)
            ax.tick_params(which="minor", length=0)
        self.text(x, top + 0.09 + title_dy, title, fontsize=10)
        if cbar:
            cax = self.axes(x + w + 0.07, top, 0.09, h)
            cb = self.fig.colorbar(im, cax=cax, extend=extend)
            cb.outline.set_visible(False)
            cb.set_ticks([vmin, (vmin + vmax) / 2, vmax])
            cb.set_ticklabels([f"{v:.2g}" for v in (vmin, (vmin + vmax) / 2, vmax)])
            cb.ax.tick_params(labelsize=5.8, length=1.5, pad=1.5,
                              colors=self.N["ink2"])
        if foot is None:
            foot = 0.62 if (cols is None and dims) else 0.22
        self.boxes[key] = (x, top, w, h, foot)
        return ax

    def pill(self, key, x, top, w, h, text):
        """An input that is not a matrix: a position, an id, a count."""
        self.bg.add_patch(FancyBboxPatch((x, top - h), w, h, fc=self.theme.pill_fc,
                                         ec=self.N["ink2"], lw=0.9, zorder=3,
                                         boxstyle="round,pad=0,rounding_size=0.08"))
        self.bg.text(x + w / 2, top - h / 2, textwrap.fill(text, int(w * 7.5)),
                     ha="center", va="center", fontsize=8.2, color=self.N["ink"],
                     linespacing=1.3, zorder=5)
        self.pills[key] = (x, top, w, h, 0.0)
        self.extend(top - h)

    # ---- anchors on a panel or a pill ---------------------------------------
    def box(self, key):
        """(x, top, w, h, foot) of a panel or a pill."""
        return self.boxes.get(key) or self.pills[key]

    def top(self, key, frac=0.5, pad=0.42):
        x, top, w, _h, _f = self.box(key)
        return x + w * frac, top + pad

    def bottom(self, key, frac=0.5, pad=None):
        x, top, w, h, foot = self.box(key)
        return x + w * frac, top - h - (foot + 0.22 if pad is None else pad)

    def left(self, key, frac=0.5, pad=0.08):
        x, top, _w, h, _f = self.box(key)
        return x - pad, top - h * frac

    def right(self, key, frac=0.5, pad=0.42):
        x, top, w, h, _f = self.box(key)
        return x + w + pad, top - h * frac

    # ---- links ---------------------------------------------------------------
    def arrow(self, pts, text=None, color=None, at=None, ha="left", va="center",
              wrap=34, dx=0.16, dy=0.0, ls="-", fs=9.6):
        """A polyline ending in an arrowhead, labelled with its one operation."""
        color = color or self.theme.step
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            self.bg.plot(xs, ys, color=color, lw=1.5, ls=ls, zorder=4,
                         solid_capstyle="butt")
        self.bg.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                          mutation_scale=14, color=color, lw=1.5,
                                          linestyle=ls, shrinkA=0, shrinkB=0,
                                          zorder=4))
        for x, y in pts:
            self.extend(y - 0.1)
        if text:
            if at is None:
                at = ((pts[-2][0] + pts[-1][0]) / 2, (pts[-2][1] + pts[-1][1]) / 2)
            self.bg.text(at[0] + dx, at[1] + dy, textwrap.fill(text, wrap), ha=ha,
                         va=va, fontsize=fs, color=self.N["ink"], linespacing=1.3,
                         zorder=7, bbox=dict(fc=self.N["surface"], ec="none",
                                             pad=1.5, alpha=0.92))
            self.extend(at[1] - 1.0)

    def rail(self, pts, color=None, ls="-"):
        """A plain polyline with no arrowhead: one source feeding several steps."""
        xs, ys = zip(*pts)
        self.bg.plot(xs, ys, color=color or self.theme.step, lw=1.5, ls=ls,
                     zorder=4, solid_capstyle="butt")
        for _x, y in pts:
            self.extend(y - 0.1)

    def connect(self, src, dst, text=None, src_frac=None, dst_frac=None, elbow=0.45,
                **kw):
        """Bottom of `src` to top of `dst`: straight where their widths overlap
        (or the given fractions line up), otherwise down, across `elbow` inches
        above `dst`, and in."""
        if src_frac is None and dst_frac is None:
            (sx, _t, sw, _h, _f), (dx, _t2, dw, _h2, _f2) = self.box(src), self.box(dst)
            lo, hi = max(sx, dx), min(sx + sw, dx + dw)
            if hi - lo > 0.4:                       # a shared x: one straight arrow
                xc = (lo + hi) / 2
                src_frac, dst_frac = (xc - sx) / sw, (xc - dx) / dw
        src_frac = 0.5 if src_frac is None else src_frac
        dst_frac = 0.5 if dst_frac is None else dst_frac
        p0, p1 = self.bottom(src, src_frac), self.top(dst, dst_frac)
        if abs(p0[0] - p1[0]) < 0.05:
            pts = [p0, p1]
        else:
            ym = p1[1] + elbow
            pts = [p0, (p0[0], ym), (p1[0], ym), p1]
        self.arrow(pts, text, **kw)

    def fan_in(self, srcs, dst, text=None, drop=0.63, color=None, **kw):
        """Several panels in a row combined into the panel below them: a line
        down from each, one bus across, one arrow into `dst` carrying the
        operation ("add the five matrices")."""
        yb = self.top(dst)[1] + drop
        xs = []
        for key in srcs:
            bx, by = self.bottom(key)
            self.rail([(bx, by), (bx, yb)], color=color)
            xs.append(bx)
        xd = self.top(dst)[0]
        self.rail([(min(xs + [xd]), yb), (max(xs + [xd]), yb)], color=color)
        self.arrow([(xd, yb), self.top(dst)], text, color=color, **kw)

    def side_link(self, src, dst, text=None, color=None, ls=None, **kw):
        """Right edge of `src` to left edge of `dst`, for a panel placed beside
        another: a derived matrix that is a check, drawn dashed by default."""
        x, top, w, h, _f = self.box(src)
        x2 = self.box(dst)[0]
        ymid = top - h / 2
        p0, p1 = (x + w + 0.3, ymid), (x2 - kw.pop("label_room", 0.75), ymid)
        kw.setdefault("at", ((p0[0] + p1[0]) / 2, ymid + 0.42))
        kw.setdefault("dx", 0)
        kw.setdefault("ha", "center")
        kw.setdefault("wrap", 14)
        self.arrow([p0, p1], text, color=color or self.theme.check,
                   ls=self.theme.check_ls if ls is None else ls, **kw)

    # ---- structure -----------------------------------------------------------
    def section(self, n, x, y, title, rate=None):
        """A numbered stage header; `rate` says how often the stage runs."""
        self.bg.text(x, y, str(n), ha="center", va="center", fontsize=15,
                     color=self.N["surface"], fontweight="bold", zorder=7,
                     bbox=dict(boxstyle="circle,pad=0.3", fc=self.N["ink"],
                               ec="none"))
        self.bg.text(x + 0.45, y, title, ha="left", va="center", fontsize=15,
                     color=self.N["ink"], zorder=7)
        if rate:
            self.bg.text(x + 0.45, y - 0.38, rate, ha="left", va="center",
                         fontsize=9.5, color=self.N["ink2"], zorder=7)
        self.sections.append((n, title, rate, x, y))
        self.extend(y - 0.6)

    def band(self, x0, y0, x1, y1, name=None):
        """A background rectangle grouping one lane or one region. Named bands
        become the regions `poster.crops` cuts for review."""
        self._bands.append((x0, y0, x1, y1, name))

    def legend(self, entries, x=None, y=-0.85, pitch=0.42):
        """Arrow kinds, top right: [(colour, label, linestyle)]."""
        x = self.W - 12.4 if x is None else x
        for k, (col, lab, ls) in enumerate(entries):
            yk = y - pitch * k
            self.arrow([(x, yk), (x + 0.9, yk)], color=col, ls=ls)
            self.text(x + 1.1, yk, lab, fontsize=10, color=self.N["ink2"],
                      va="center")
