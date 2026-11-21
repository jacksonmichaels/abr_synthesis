"""Lay a map out by saying what follows what, not where it goes.

`Canvas` wants every panel's position in inches. `Map` keeps a cursor per lane
and places panels below one another, so a new model's map is a list of matrices
and the operation that produced each:

    m = Map(46, "MyModel (run_x), sample S1: every matrix of one forward pass",
            "12 tokens | width 64 | trained weights, held-out sample")
    a = m.lane("tokens", x=0.6, width=22, hue="#b26235",
               arrow_label="a model step on the token side")
    a.section("Input", rate="once per sample")
    a.matrix("x", X, "tokens x channels", rows=tok, cols=chan, values="{:.1f}")
    a.section("Token build", rate="once per sample")
    a.row([dict(key="content", M=C, title="content term",
                op="Linear 10 to 64 on each token's channel row"),
           dict(key="pos", M=P, title="position term",
                pill="each token's position", op="one learned vector per position")],
          src="x", rows=tok)
    a.fan_in("sum", S, "the two terms added", ["content", "pos"],
             op="add the two matrices", rows=tok)
    a.matrix("h0", H0, "tokens entering the transformer", rows=tok,
             op="LayerNorm over the 64 dimensions")       # src = the previous panel
    a.check("cos", COS, "cosine between token rows", of="h0",
            op="cosine of every pair of rows", kind="unit")
    j = m.lane("join", x=0.6, width=44.8, hue="#c57fa6", below=[a, b])
    m.feed("h0", "joined", "every token row", dst_frac=0.25)
    fig = m.finish()

Rules the layout applies for you: every title carries the matrix's real shape,
sections are numbered in the order they are declared, a panel with no named
columns is labelled as learned dimensions, checks are dashed grey, and each
lane gets a background band that also becomes a review region for `crops`.

Anything the flow cannot express is one call away: `m.canvas` is the `Canvas`,
and every placed panel is addressable there by its key.
"""
import numpy as np

from . import canvas as cv

#: vertical rhythm, in inches
_ARROW = 0.62          # free length of an arrow between two stacked panels
_TOP_PAD = 0.42        # title room above a heatmap (the `Canvas.top` anchor)
_BOT_PAD = 0.22        # clearance below the x labels (the `Canvas.bottom` anchor)
_PILL_H = 0.85


def _foot(cols, dims, rot, fs):
    """Room the x tick labels and axis label take under a heatmap, in inches."""
    if cols is None:
        return 0.62 if dims else 0.22
    longest = max((len(str(c)) for c in cols), default=1)
    if rot in (90, 270):
        return 0.2 + longest * fs / 72 * 0.62
    if rot:
        return 0.3 + longest * fs / 72 * 0.62 * abs(np.sin(np.radians(rot)))
    return 0.3


class Lane:
    """One column of the map: an input stream, or the path after a join."""

    def __init__(self, m, name, x, width, hue, arrow, arrow_label, label_w, top,
                 band, div=None, seq=None):
        self.m, self.c, self.name = m, m.canvas, name
        self.x, self.width, self.label_w = x, width, label_w
        self.arrow = arrow or m.theme.step
        self.arrow_label = arrow_label
        self.div = div or cv.diverging(hue, N=m.theme.N)
        self.seq = seq or cv.sequential(hue, N=m.theme.N)
        self.y0 = self.y = top
        self.band = band
        self.last = None             # key of the panel most recently placed

    # ---- geometry ------------------------------------------------------------
    @property
    def inner_x(self):
        """Left edge of a full-width heatmap: the lane minus its row-label margin."""
        return self.x + self.label_w

    @property
    def inner_w(self):
        """Width of a full-width heatmap, leaving room for its colourbar."""
        return self.width - self.label_w - 0.55

    def space(self, inches):
        """Move the cursor down: extra room before the next thing."""
        self.y -= inches
        return self

    # ---- structure -----------------------------------------------------------
    def section(self, title, rate=None):
        """A numbered stage header. `rate` says how often the stage runs
        ("once per sample", "once per (sample, condition) pair")."""
        self.m._n_section += 1
        y = self.y - 0.8
        self.c.section(self.m._n_section, self.x + 0.35, y, title, rate)
        self.y = y - (0.75 if rate else 0.45)
        return self.m._n_section

    def pill(self, key, text, x=None, w=3.0, h=_PILL_H):
        """An input that is not a matrix (a position, an id, a count)."""
        top = self.y - 0.3
        self.c.pill(key, self.inner_x if x is None else self.x + x, top, w, h, text)
        self.y = top - h
        self.last = key

    # ---- one matrix ----------------------------------------------------------
    def _style(self, M, kind, lim, cmap):
        """(cmap, vmin, vmax, extend) for a kind of values.

        signed    diverging, symmetric about zero (white is exactly zero)
        positive  sequential from zero (post-ReLU, counts, magnitudes)
        unit      sequential on [0, 1] (attention, probabilities)
        cosine    diverging on [-1, 1]
        """
        if kind == "unit":
            return cmap or self.seq, 0.0, 1.0, "neither"
        if kind == "cosine":
            return cmap or self.div, -1.0, 1.0, "neither"
        if kind == "positive":
            hi = lim if lim is not None else cv.lim(M)
            return cmap or self.seq, 0.0, hi, "max"
        if kind == "signed":
            hi = lim if lim is not None else cv.lim(M)
            return cmap or self.div, -hi, hi, "both"
        raise ValueError(f"kind {kind!r}: signed, positive, unit or cosine")

    def _draw(self, key, M, title, x, top, w, h, *, rows, cols, kind, lim, cmap,
              fs, rot, groups, values, cells, boxed, xlabel, ylabel, cbar, dims,
              grid, foot):
        M = np.asarray(M, dtype=float)
        assert M.ndim == 2, f"{key}: a panel is a matrix, got shape {M.shape}"
        assert key not in self.m.inventory, f"{key}: a panel with this key exists"
        if rows is not None:
            assert len(rows) == M.shape[0], \
                f"{key}: {len(rows)} row names for {M.shape[0]} rows"
        if cols is not None:
            assert len(cols) == M.shape[1], \
                f"{key}: {len(cols)} column names for {M.shape[1]} columns"
        cm, lo, hi, ext = self._style(M, kind, lim, cmap)
        full = f"{title} ({M.shape[0]} x {M.shape[1]})"
        ax = self.c.panel(key, x, top, w, h, M, cm, lo, hi, full, rows=rows,
                          cols=cols, dims=dims, fs=fs, grid=grid, cbar=cbar,
                          extend=ext, xlabel=xlabel, rot=rot, foot=foot)
        if groups is not None:
            cv.separators(ax, groups, color=self.m.theme.N["axis"])
        if values:
            cv.annotate(ax, M, fmt=values if values is not True else "{:.2f}",
                        fs=min(fs, 6.2), flip_above=0.6 * hi if kind != "signed"
                        and kind != "cosine" else None)
        if cells is not None:
            cv.annotate(ax, np.asarray(cells, dtype=object), fs=min(fs, 6.0))
        if boxed:
            cv.outline(ax, boxed)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=fs + 0.6, color=self.m.theme.N["ink2"])
        self.m.inventory[key] = (title, tuple(int(v) for v in M.shape))
        return ax

    def _height(self, M, rows, row_h, h):
        if h is not None:
            return h
        n = np.asarray(M).shape[0]
        if row_h is None:
            row_h = 0.15 if rows is not None else min(0.15, 3.0 / n)
        return max(n * row_h, 0.3)

    def matrix(self, key, M, title, *, rows=None, cols=None, src="auto", op=None,
               kind="signed", lim=None, cmap=None, w=None, x=None, row_h=None,
               h=None, fs=6.4, rot=None, groups=None, values=None, cells=None,
               boxed=None, xlabel=None, ylabel=None, cbar=True, dims=True,
               grid=None, src_frac=None, dst_frac=None, wrap=46, color=None):
        """Place one matrix below the cursor and, if `op` is given, draw the
        arrow that produced it from `src` (default: the lane's previous panel).

        rows, cols   the real names; no `cols` means learned dimensions
        kind         signed | positive | unit | cosine  (see `_style`)
        lim          colour limit; share one across the steps of a stream
        groups       one key per row; a rule is drawn where it changes
        values       True or a format: write each number into its cell
        cells        strings to write into the cells instead (categorical input)
        boxed        [(row, col)] cells to outline
        w, x         width, and offset from the lane's left edge, in inches
        """
        M = np.asarray(M, dtype=float)
        if rot is None:
            rot = 90 if cols is not None and max(len(str(c)) for c in cols) > 3 \
                and len(cols) > 12 else 0
        if grid is None:
            grid = cols is not None
        src = self.last if src == "auto" else src
        foot = _foot(cols, dims, rot, fs)
        gap = (_BOT_PAD + _ARROW) if (op and src) else 0.2
        top = self.y - gap - _TOP_PAD
        h = self._height(M, rows, row_h, h)
        ax = self._draw(key, M, title, self.inner_x if x is None else self.x + x,
                        top, self.inner_w if w is None else w, h, rows=rows,
                        cols=cols, kind=kind, lim=lim, cmap=cmap, fs=fs, rot=rot,
                        groups=groups, values=values, cells=cells, boxed=boxed,
                        xlabel=xlabel, ylabel=ylabel, cbar=cbar, dims=dims,
                        grid=grid, foot=foot)
        if op:
            assert src, f"{key}: an operation needs a source panel (src=...)"
            self.c.connect(src, key, op, src_frac=src_frac, dst_frac=dst_frac,
                           color=color or self.arrow, wrap=wrap)
            self.m.ops.append((src, key, op))
        self.y = top - h - foot
        self.last = key
        return ax

    # ---- several matrices side by side --------------------------------------
    def row(self, items, *, src="auto", rows=None, kind="signed", lim=None,
            cmap=None, gap=0.95, row_h=None, h=None, fs=6.0, groups=None):
        """Panels side by side that are combined next: the addends of a token.

        Each item is a dict with `key`, `M`, `title`, `op`, and either nothing
        more (it is computed from `src`, the shared source above) or
        `pill="..."` (it is computed from an input that is not a matrix, drawn
        as a labelled pill above it). `rows` labels the first panel only.
        Shares one colour limit across the row unless `lim` is given.
        """
        src = self.last if src == "auto" else src
        k = len(items)
        w = (self.inner_w - gap * (k - 1)) / k
        if lim is None and kind in ("signed", "positive"):
            lim = cv.lim(*[it["M"] for it in items])
        pills = any("pill" in it for it in items)
        y0 = self.y - _BOT_PAD
        lead = (0.3 + _PILL_H + 0.05 + 1.25) if pills else (_ARROW + 0.5)
        top = y0 - lead - _TOP_PAD
        hh = self._height(items[0]["M"], rows, row_h, h)
        for i, it in enumerate(items):
            x = self.inner_x + i * (w + gap)
            self._draw(it["key"], it["M"], it["title"], x, top, w, hh,
                       rows=rows if i == 0 else None, cols=it.get("cols"),
                       kind=it.get("kind", kind), lim=it.get("lim", lim),
                       cmap=it.get("cmap", cmap), fs=fs, rot=0, groups=groups,
                       values=None, cells=None, boxed=None, xlabel=None,
                       ylabel=None, cbar=True, dims=True, grid=False,
                       foot=_foot(it.get("cols"), True, 0, fs))
            wrap = max(14, int(w * 7.5))
            if "pill" in it:
                pk = f"{it['key']}:input"
                pw = min(w, 3.2)
                self.c.pill(pk, x + (w - pw) / 2, y0 - 0.3, pw, _PILL_H, it["pill"])
                self.c.arrow([self.c.bottom(pk, pad=0.05), self.c.top(it["key"])],
                             it.get("op"), color=self.arrow, wrap=wrap)
                self.m.ops.append((pk, it["key"], it.get("op")))
            else:
                s = it.get("src", src)
                assert s, f"{it['key']}: a row item needs src=... or pill=..."
                sx, _st, sw, _sh, _sf = self.c.box(s)
                xc = x + w / 2
                # straight down from the source where the source spans this
                # panel's centre; otherwise leave the source and elbow across
                if sx + 0.2 <= xc <= sx + sw - 0.2:
                    self.c.arrow([(xc, self.c.bottom(s)[1]), self.c.top(it["key"])],
                                 it.get("op"), color=self.arrow, wrap=wrap)
                else:
                    self.c.connect(s, it["key"], it.get("op"), color=self.arrow,
                                   wrap=wrap, elbow=0.55)
                self.m.ops.append((s, it["key"], it.get("op")))
        self.y = top - hh - _foot(None, True, 0, fs)
        self.last = items[-1]["key"]

    def fan_in(self, key, M, title, srcs, op, **kw):
        """The panel that combines a `row`: one bus, one arrow, one operation."""
        self.space(0.95)
        ax = self.matrix(key, M, title, src=None, **kw)
        self.c.fan_in(srcs, key, op, color=kw.get("color") or self.arrow, wrap=40)
        self.m.ops.append((tuple(srcs), key, op))
        return ax

    # ---- a derived matrix that is not a model step ---------------------------
    def check(self, key, M, title, of, op, *, w=None, rows=None, cols=None,
              kind="signed", lim=None, cmap=None, fs=6.0, values=None, h=None,
              link=1.15, rot=None, boxed=None):
        """A readable companion placed to the RIGHT of panel `of`, linked by a
        dashed grey arrow: a cosine, a difference from a baseline, a
        before-minus-after. `of` must leave room (give it `w=`); a check can
        hang off another check to make a short row.
        """
        M = np.asarray(M, dtype=float)
        ox, otop, ow, oh, _of = self.c.box(of)
        room = 0.35 + (0.11 * max(len(str(r)) for r in rows) * fs / 6.0
                       if rows is not None else 0.0)
        x = ox + ow + 0.3 + link + room
        if w is None:
            w = min(oh if M.shape[0] == M.shape[1] else ow,
                    self.x + self.width - 0.55 - x)
        assert w > 0.5 and x + w <= self.x + self.width + 1e-6, \
            f"{key}: no room right of {of!r}; give {of!r} a smaller w="
        if rot is None:
            rot = 90 if cols is not None else 0
        if h is None:
            h = w if M.shape[0] == M.shape[1] else oh
        top = otop - (oh - h) / 2 if h <= oh else otop
        foot = _foot(cols, True, rot, fs)
        self._draw(key, M, title, x, top, w, h, rows=rows, cols=cols, kind=kind,
                   lim=lim, cmap=cmap, fs=fs, rot=rot, groups=None, values=values,
                   cells=None, boxed=boxed, xlabel=None, ylabel=None, cbar=True,
                   dims=True, grid=cols is not None, foot=foot)
        self.c.side_link(of, key, op, label_room=room)
        self.m.checks.append((of, key, op))
        self.y = min(self.y, top - h - foot)


class Map:
    """A matrix map laid out by flow. See the module docstring."""

    def __init__(self, width=46.0, title="", subtitle="", theme=None, top=-2.6):
        self.theme = theme or cv.Theme()
        self.canvas = cv.Canvas(width, self.theme)
        self.W, self.top = width, top
        self.title, self.subtitle = title, subtitle
        self.lanes: list = []
        self.inventory: dict = {}        # key -> (title, shape)
        self.ops: list = []              # (src, dst, operation): the model steps
        self.checks: list = []           # (src, dst, operation): the checks
        self._n_section = 0
        if title:
            self.canvas.text(0.6, -1.05, title, fontsize=24, va="center")
        if subtitle:
            self.canvas.text(0.6, -1.75, subtitle, fontsize=11.5, va="center",
                             color=self.theme.N["ink2"])

    def lane(self, name, x, width, hue, *, arrow=None, arrow_label="a model step",
             below=None, label_w=1.9, band=True, div=None, seq=None):
        """A column `width` inches wide whose left edge is at `x`.

        hue          the colour of this side of the model: its heatmaps
        arrow        its arrows' colour (default: the theme's neutral step
                     colour); give the conditioning stream's lane, and any lane
                     downstream of it, that stream's hue
        arrow_label  what an arrow of this colour means, for the legend
        below        lanes this one starts under: the path after a join
        label_w      margin kept for row labels left of a full-width panel
        """
        top = self.top if not below else min(l.y for l in below) - 1.6
        ln = Lane(self, name, x, width, hue, arrow, arrow_label, label_w, top,
                  band, div=div, seq=seq)
        self.lanes.append(ln)
        return ln

    def feed(self, src, dst, op, *, into="top", src_frac=0.5, dst_frac=0.5,
             via=None, color=None, wrap=30):
        """A tensor crossing from one lane into another.

        into="top"    down from `src`, across at height `via` (default: just
                      above `dst`), down into the top of `dst`
        into="right" / "left"   down from `src` to the level of `dst`, then in
                      from that side: a second input to an operation already
                      drawn (the shift of a FiLM, the query of a readout)
        Lines are not routed round panels; choose `src_frac` and `via` so the
        path is clear, and look at the crops.
        """
        c = self.canvas
        p0 = c.bottom(src, src_frac)
        color = color or self.theme.step
        if into == "top":
            p1 = c.top(dst, dst_frac)
            yv = p1[1] + 0.6 if via is None else via
            pts = [p0, (p0[0], yv), (p1[0], yv), p1]
            at = ((p0[0] + p1[0]) / 2, yv + 0.4)
            c.arrow(pts, op, color=color, wrap=wrap, at=at, dx=0, ha="center")
        elif into in ("right", "left"):
            p1 = c.right(dst, dst_frac, pad=0.45) if into == "right" \
                else c.left(dst, dst_frac, pad=0.3)
            pts = [p0, (p0[0], p1[1]), p1]
            c.arrow(pts, op, color=color, wrap=wrap,
                    at=(p0[0] + 0.25, p1[1] + 0.62), dx=0)
        else:
            raise ValueError(f"into={into!r}: top, right or left")
        self.ops.append((src, dst, op))

    def finish(self):
        """Bands, the arrow legend, then the figure at its final size."""
        c = self.canvas
        for ln in self.lanes:
            if ln.band:
                c.band(ln.x - 0.2, ln.y0 + 0.35, ln.x + ln.width + 0.2, ln.y - 0.7,
                       name=ln.name)
                c.extend(ln.y - 0.7)
        seen, entries = set(), []
        for ln in self.lanes:
            if (ln.arrow, ln.arrow_label) not in seen:
                seen.add((ln.arrow, ln.arrow_label))
                entries.append((ln.arrow, ln.arrow_label, "-"))
        if self.checks:
            entries.append((self.theme.check, "a check, not a model step",
                            self.theme.check_ls))
        c.legend(entries)
        return c.finish()

    def facts(self):
        """What was drawn, for the prose and for a contract test."""
        return {"n_panels": len(self.inventory),
                "panels": {k: {"title": t, "shape": list(s)}
                           for k, (t, s) in self.inventory.items()},
                "sections": [(n, t, r) for n, t, r, _x, _y in self.canvas.sections],
                "steps": list(self.ops), "checks": list(self.checks)}
