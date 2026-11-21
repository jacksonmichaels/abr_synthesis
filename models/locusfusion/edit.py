"""One resolved WHO catalogue cell -> an edited LocusFusion token tensor.

This is the thin part of the in-silico mutation experiment. Everything about
*which* variant can be written, *where* in LocusFusion's column geometry it
lands and *whether training ever saw it* is already in
`modalities/who_cells.py`, and this module imports it rather than re-deriving
any of it -- the whole point is that the `coord` of an edited token is the same
float32 the token cache holds, because the weights that score it were trained on
that cache.

What is here and nowhere else:

* `locus_axes` -- the geometry, the position multimap and the H37Rv reference
  rows, in one object (`who_cells.locus_geometries` + `position_map`, with the
  promoter list taken from the token cache, never from a directory listing);
* `load_pool` -- the gene-record and promoter character matrices for the
  isolates we may edit, padded back to the full cohort's column width;
* `verify_pool` -- those matrices re-tokenised and byte-compared against the
  cache, which is the gate that says the splice is faithful;
* `resolve` / `edit_at` / `stop_edit` -- a cell table row (or a synthetic
  control) turned into the per-locus writes it implies, or a refusal;
* `eligible` -- which isolates an edit can be written into at all;
* `edit_batch` -- the write, the re-tokenisation and the splice.

Six things are load-bearing, and every one of them has already cost someone a
number:

1. **A coding synonymous edit is an exact no-op.** `tokenize_locus` drops
   `cons == SYN` before the 16-slot cap and counts `n_occ` after, so a
   synonymous change creates no token and does not even shift slot order. That
   makes it a wiring test (`Edit.expected[locus] == 0`, and the spliced tensors
   must be byte-identical), never a negative control.
2. **An edit is written to EVERY locus the position maps to.** 984 of the
   41,854 kept positions are in two loci at once (fabG1+inhA 825), and writing
   one block makes a half-carrier no real isolate resembles. `edit_at` writes
   every hit, complementing the base per block strand.
3. **The promoter list comes from the token cache**, not from globbing
   `modalities/regulatory/aligned_atg/`: that directory holds a fabG1 window
   the cache does not use (the cache's `config["regulatory"]` is 17 loci, with
   fabG1 and embB absent), and giving fabG1 a 656-column promoter block moves
   every column index on the locus.
4. **A row subset is padded back to the cohort's column width.** `_char_matrix`
   sizes its width from the strings it is handed and `locus_geometry` is called
   with `raw.shape[1]`, so re-tokenising a few isolates from their own strings
   can shrink the column axis and shift every coordinate.
5. **Row order stays ascending.** `tokenize_locus` computes a token's slot as
   `np.searchsorted(rows, ...)` rank, so permuting rows silently renumbers the
   16 slots. Subsetting is safe; permuting is not.
6. **Both `raw` and `up` are written.** The nucleotide channel reads the raw
   byte while occupancy and translation read the upper-cased one, so editing
   one and not the other gives a self-inconsistent token rather than an error.

Read-only with respect to the cache and the alignments: nothing here writes a
FASTA, a token cache or a checkpoint.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modalities import who_cells as wc
from modalities import who_variants as wv
from modalities.biochem import CODON_TABLE
from modalities.sequences import load_sequence_df, reference_row
from models.locusfusion import tokenizer as tk
from models.locusfusion.tokenizer import LOCI_19, MAX_VARIANTS

#: the fields of a token array that an edit can move
TOKEN_FIELDS = ("feat", "coord", "valid", "site_pos", "n_occ")

#: why an edit cannot be written. Counted and reported; never a silent write.
NOT_IN_19 = "not_in_19"
NOT_SUBSTITUTION = "not_substitution"
NO_SINGLE_NT_ROUTE = "no_single_nt_route"
UNPARSED_HGVS = "unparsed_hgvs"
REF_MISMATCH = "ref_mismatch"
INSERTION = "insertion"
MULTI_POSITION = "multi_position"
REFUSALS = (NOT_IN_19, NOT_SUBSTITUTION, NO_SINGLE_NT_ROUTE, UNPARSED_HGVS,
            REF_MISMATCH, INSERTION, MULTI_POSITION)

#: `who_cells.REFUSALS` -> ours. The cell table tests its gates in its own
#: order and with its own names; two of them mean the same thing here (a
#: variant whose annotation cannot be placed on our codon grid is unparsed as
#: far as an editor is concerned) and one splits in two by net length.
FROM_CELL_TABLE = {
    "outside_19_loci": NOT_IN_19,
    "gene_not_at_position": UNPARSED_HGVS,
    "off_reference_codon": UNPARSED_HGVS,
    "ref_not_in_h37rv": REF_MISMATCH,
    "no_single_nt_route": NO_SINGLE_NT_ROUTE,
    # These two are "more than one base changes", which splits by what the
    # annotation says the change is: `insertion` for the 11 `inframe_insertion`
    # rows, `not_substitution` for the 1,556 frameshifts, in-frame deletions and
    # multi-base blocks. None = decide from the row's `consequence`.
    "not_a_substitution": None,
    "block_wider_than_one_bp": None,
}

#: why an isolate cannot carry an edit, in the order they are tested
EXCLUSIONS = ("already_carrying_variant", "other_base_at_column",
              "codon_not_reference", "over_cap")

COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _complement(s):
    return s.translate(COMPLEMENT)


# --- geometry -------------------------------------------------------------------

@dataclass
class Axes:
    """LocusFusion's column geometry, with the H37Rv rows and the position map."""
    loci: list                       # the cache's locus order
    regulatory: list                 # the loci with a promoter block, from the cache
    geom: dict                       # locus -> LocusGeometry
    refs: dict                       # locus -> {"dna": str, "regulatory": str|None}
    pmap: dict                       # 1-based genome position -> (who_cells.Hit, ...)
    pos_of: dict                     # (locus, block, column) -> 1-based genome position
    genotype_dir: str
    regulatory_dir: str

    def index(self, locus):
        return self.loci.index(locus)

    def ref_base(self, locus, block, column):
        """H37Rv's base at one column of one block, in that block's orientation."""
        ref = self.refs[locus][block]
        off = self.geom[locus].reg_len if block == "dna" else 0
        return ref[column - off]


def locus_axes(genotype_dir, regulatory_dir, regulatory, loci=None, verbose=False):
    """The geometry of `loci` with promoter blocks for `regulatory` only.

    `regulatory` is NOT optional and must be the token cache's own
    `config["regulatory"]`: see the module docstring, point 3.
    """
    loci = list(loci or LOCI_19)
    regulatory = list(regulatory)
    unknown = [r for r in regulatory if r not in loci]
    if unknown:
        raise ValueError(f"promoter windows for loci that are not loaded: {unknown}")
    geoms = wc.locus_geometries(genotype_dir, regulatory_dir, regulatory=regulatory,
                                verbose=verbose)
    pmap = wc.position_map(geoms)
    geom, refs = {}, {}
    for locus, (g, ref, _frames) in geoms.items():
        geom[locus] = g
        rref = reference_row(regulatory_dir, locus) if locus in regulatory else None
        if g.reg_len and (rref is None or len(rref) != g.reg_len):
            raise ValueError(f"{locus}: promoter reference row is "
                             f"{0 if rref is None else len(rref)} columns, geometry "
                             f"says {g.reg_len}")
        for name, r in (("dna", ref), ("regulatory", rref)):
            if r is not None and r != r.upper():
                raise ValueError(f"{locus}/{name}: the H37Rv row is not upper-cased, "
                                 f"so `_occupied` would read every lower-case column "
                                 f"as a variant")
        refs[locus] = {"dna": ref, "regulatory": rref}
    pos_of = {(h.locus, h.block, h.column): p for p, hits in pmap.items() for h in hits}
    if verbose:
        shared = sum(1 for h in pmap.values() if len({x.locus for x in h}) > 1)
        print(f"[edit] {len(pmap):,} positions over {len(loci)} loci, {shared} in two "
              f"loci at once; {len(regulatory)} promoter blocks", flush=True)
    return Axes(loci=loci, regulatory=regulatory, geom=geom, refs=refs, pmap=pmap,
                pos_of=pos_of, genotype_dir=str(genotype_dir),
                regulatory_dir=str(regulatory_dir))


# --- the isolates we may edit ---------------------------------------------------

@dataclass
class Block:
    """One block's character matrices for the pool, at the cohort's column width."""
    raw: np.ndarray                  # (n_rows, W) uint8, the bytes as stored
    up: np.ndarray                   # (n_rows, W) uint8, upper-cased
    lens: np.ndarray                 # (n_rows,) each row's own length
    occ: np.ndarray                  # (n_rows, W) bool, differs from H37Rv


@dataclass
class Seqs:
    """The pool: a fixed, ascending set of cohort rows, per locus and block."""
    rows: np.ndarray                 # ascending indices into the cohort
    blocks: dict                     # locus -> {"dna": Block, "regulatory": Block|None}
    width: dict                      # locus -> {block: cohort column width}

    @property
    def n(self):
        return len(self.rows)


def subset_matrix(seqs, rows, width):
    """`_char_matrix` on `rows` of `seqs`, padded out to the full cohort width.

    `models/locusfusion/tests/test_insilico.py::_subset_matrix`, which is where
    the need for it was found: the full build sizes the matrix on the whole
    cohort's longest row and zero-fills the rest, so a subset has to be padded
    back to that width or the locus geometry -- and every column index derived
    from it -- would shift.
    """
    raw, up, lens = tk._char_matrix([seqs[i] for i in rows])
    pad = int(width) - raw.shape[1]
    if pad < 0:
        raise ValueError(f"subset wider ({raw.shape[1]}) than the cohort ({width})")
    if pad:
        raw = np.pad(raw, ((0, 0), (0, pad)))
        up = np.pad(up, ((0, 0), (0, pad)))
    return raw, up, lens


def _block(seq_values, rows, ref, width):
    raw, up, lens = subset_matrix(seq_values, rows, width)
    return Block(raw=raw, up=up, lens=lens, occ=tk._occupied(up, lens, ref))


def load_pool(axes, isolate_ids, rows, verbose=False):
    """The character matrices of `rows` (ascending cohort indices) per locus.

    The alignments are read once per locus and the cohort's column width is
    measured on every isolate, not on the pool, so the geometry `axes` holds
    stays exactly the geometry the cache was built with.
    """
    rows = np.asarray(rows, np.int64)
    if rows.ndim != 1 or (np.diff(rows) <= 0).any():
        raise ValueError("`rows` must be strictly ascending: the slot of a token is "
                         "its rank in `rows`, so permuting them renumbers the slots")
    blocks, widths = {}, {}
    for locus in axes.loci:
        g = axes.geom[locus]
        s = load_sequence_df(axes.genotype_dir, [locus])[0]
        s = s.reindex(isolate_ids).fillna("")[locus].values
        w = max(int(max(len(x) for x in s)), 1)
        if w != g.total - g.reg_len:
            raise ValueError(f"{locus}: gene record is {w} columns in "
                             f"{axes.genotype_dir}, geometry says {g.total - g.reg_len}")
        per = {"dna": _block(s, rows, axes.refs[locus]["dna"], w), "regulatory": None}
        widths[locus] = {"dna": w}
        if locus in axes.regulatory:
            r = load_sequence_df(axes.regulatory_dir, [locus])[0]
            r = r.reindex(isolate_ids).fillna("")[locus].values
            rw = max(int(max(len(x) for x in r)), 1)
            if rw != g.reg_len:
                raise ValueError(f"{locus}: promoter window is {rw} columns, geometry "
                                 f"says {g.reg_len}")
            per["regulatory"] = _block(r, rows, axes.refs[locus]["regulatory"], rw)
            widths[locus]["regulatory"] = rw
        blocks[locus] = per
        if verbose:
            print(f"[edit] {locus:6s} pool {len(rows)} x ({widths[locus]['dna']} record"
                  + (f" + {g.reg_len} promoter)" if g.reg_len else ")"), flush=True)
    return Seqs(rows=rows, blocks=blocks, width=widths)


def _empty_reg(n):
    return np.zeros((n, 0), np.uint8), np.zeros((n, 0), bool)


def tokenise(axes, seqs, locus, sel=None, blocks=None, V=MAX_VARIANTS):
    """`tokenize_locus` for one locus over `sel` rows of the pool (all by default)."""
    g = axes.geom[locus]
    b = blocks if blocks is not None else seqs.blocks[locus]
    d, r = b["dna"], b["regulatory"]
    take = (lambda a: a) if sel is None else (lambda a: a[sel])
    raw, up, lens, occ_d = take(d.raw), take(d.up), take(d.lens), take(d.occ)
    rraw, occ_r = (take(r.raw), take(r.occ)) if r is not None else _empty_reg(len(raw))
    return tk.tokenize_locus(g, raw, up, lens, rraw, occ_r, occ_d, V=V)


def verify_pool(axes, seqs, cached, verbose=False):
    """Re-tokenise the unedited pool and byte-compare it against the cache.

    `cached` is the cache's own slice for the pool rows -- `{field: (n, L, ...)}`
    with the locus axis in `axes.loci` order. This is the gate that says an
    edited tensor spliced into that cache means what the weights were trained
    on: it is the step-2 identity test (`tests/test_insilico.py`) run on the
    isolates this harness is actually going to edit.
    """
    counts = {}
    for li, locus in enumerate(axes.loci):
        t = tokenise(axes, seqs, locus)
        for f in TOKEN_FIELDS:
            want = cached[f][:, li]
            if t[f].shape != want.shape or t[f].dtype != want.dtype:
                raise ValueError(f"{locus} {f}: re-tokenised {t[f].shape}/{t[f].dtype}, "
                                 f"cache {want.shape}/{want.dtype}")
            if not np.array_equal(t[f], want):
                bad = int((t[f] != want).any(tuple(range(1, t[f].ndim))).sum())
                raise ValueError(f"{locus} {f}: the pool re-tokenises to something the "
                                 f"cache does not hold ({bad} of {seqs.n} rows differ). "
                                 f"The geometry or the alignments are not the ones the "
                                 f"weights were trained on; nothing may be edited.")
        counts[locus] = int(t["valid"].sum())
    if verbose:
        print(f"[edit] pool verified against the cache: {seqs.n} isolates x "
              f"{len(axes.loci)} loci, {sum(counts.values()):,} tokens identical",
              flush=True)
    return counts


# --- resolving an edit ----------------------------------------------------------

@dataclass(frozen=True)
class Write:
    """One column of one block, and the base to put there."""
    locus: str
    block: str                       # "dna" | "regulatory"
    column: int                      # on the locus's merged [promoter | record] axis
    base: str                        # in that block's own orientation
    ref: str                         # H37Rv's base there, same orientation
    coord: float
    codon: int
    phase: int
    consequence: str                 # synonymous | missense | nonsense | other | noncoding


@dataclass
class Edit:
    """A resolved (or refused) edit."""
    variant: str
    gene: str
    drug: str = ""
    arm: str = ""
    effect: str = ""
    group: str = ""
    edition: str = ""
    genome_position: int = 0
    ref: str = ""                    # forward strand
    alt: str = ""                    # forward strand
    writes: tuple = ()
    loci: tuple = ()
    alts: tuple = ()                 # every single-base route, when ambiguous
    expected: dict = field(default_factory=dict)   # locus -> tokens the write adds
    meta: dict = field(default_factory=dict)
    refusal: str = ""

    @property
    def ok(self):
        return not self.refusal

    @property
    def n_blocks(self):
        return len(self.writes)

    @property
    def n_alt(self):
        return max(len(self.alts), 1)

    @property
    def is_noop(self):
        """True when the write creates no token anywhere -- a synonymous edit."""
        return self.ok and not sum(self.expected.values())


def reference_codon(g, ref_row, codon):
    """H37Rv's three gene-strand bases of one reference codon of one locus."""
    return [ref_row[int(c)] for c in g.codon_cols[codon]]


def _consequence(g, ref_row, column, base):
    """(label, creates a token?) for writing `base` at one column of one locus.

    The codon is H37Rv's: an isolate whose codon is already changed elsewhere is
    excluded by `eligible`, so the resulting residue is a function of the
    reference codon and the base alone -- which is what makes the token count
    predictable and the edit mean what the catalogue means.

    `creates a token?` is False exactly when the change is synonymous, because
    `tokenize_locus` drops `cons == SYN` before the 16-slot cap.
    """
    codon, phase = int(g.codon[column]), int(g.phase[column])
    if codon < 0 or phase < 0 or column < g.reg_len or codon >= len(g.codon_cols):
        return "noncoding", True
    bases = reference_codon(g, ref_row, codon)
    trial = list(bases)
    trial[phase] = base
    src = CODON_TABLE.get("".join(bases), "X")
    dst = CODON_TABLE.get("".join(trial), "X")
    if dst == src:
        return "synonymous", False
    if dst == "*":
        return "nonsense", True
    if src == "*" or "X" in (src, dst):
        return "other", True
    return "missense", True


def edit_at(axes, pos, fwd_alt, **meta):
    """The edit that writing `fwd_alt` at 1-based genome position `pos` implies.

    Every locus the position hits gets a write, with the base complemented where
    that block's reference row runs the other way (`alt_by_locus` in the cell
    table is the same quantity, and `resolve` checks the two agree).
    """
    hits = axes.pmap.get(int(pos), ())
    base = dict(genome_position=int(pos), alt=fwd_alt, **meta)
    if not hits:
        return Edit(refusal=NOT_IN_19, **_split_meta(base))
    if len(fwd_alt) != 1 or fwd_alt not in "ACGT":
        return Edit(refusal=NOT_SUBSTITUTION, **_split_meta(base))
    writes, expected = [], {}
    for h in hits:
        g = axes.geom[h.locus]
        local = fwd_alt if h.strand == "+" else _complement(fwd_alt)
        ref_local = axes.ref_base(h.locus, h.block, h.column)
        fwd_ref = ref_local if h.strand == "+" else _complement(ref_local)
        if base.get("ref") and base["ref"] != fwd_ref:
            return Edit(refusal=REF_MISMATCH, **_split_meta(dict(base, ref=fwd_ref)))
        base["ref"] = fwd_ref
        if local == ref_local:
            return Edit(refusal=NOT_SUBSTITUTION, **_split_meta(base))
        cons, makes = _consequence(g, axes.refs[h.locus]["dna"], h.column, local)
        writes.append(Write(locus=h.locus, block=h.block, column=h.column, base=local,
                            ref=ref_local, coord=h.coord, codon=h.codon, phase=h.phase,
                            consequence=cons))
        expected[h.locus] = expected.get(h.locus, 0) + int(makes)
    return Edit(writes=tuple(writes), loci=tuple(dict.fromkeys(w.locus for w in writes)),
                expected=expected, **_split_meta(base))


_EDIT_FIELDS = ("variant", "gene", "drug", "arm", "effect", "group", "edition",
                "genome_position", "ref", "alt", "alts")


def _split_meta(d):
    """Named Edit fields out of a dict; everything else goes to `meta`."""
    out = {k: d[k] for k in _EDIT_FIELDS if k in d}
    out.setdefault("variant", "")
    out.setdefault("gene", "")
    out["meta"] = {k: v for k, v in d.items() if k not in _EDIT_FIELDS}
    return out


def resolve(row, axes):
    """A `who_cells` cell table row -> an `Edit`.

    The cell table has already done the hard half: the catalogue's own refusal
    is translated rather than recomputed, and for an editable row the forward
    alleles and the per-locus bases it recorded are checked against the geometry
    here instead of being trusted.
    """
    # `effect` is the 3rd edition's own vocabulary and is the stratum every
    # summary is cut by (arm A must never be pooled over it). A 2nd-edition-only
    # cell has none, so it falls back to `consequence`, which `who_variants`
    # derives from the variant string alone and which reproduces the published
    # `effect` on 64,659 of the 3rd edition's 64,710 rows.
    meta = dict(variant=row.variant, gene=row.gene, drug=row.drug,
                effect=(getattr(row, "effect", "") or ""
                        or getattr(row, "consequence", "") or ""),
                group=str(getattr(row, "group", "")),
                edition=getattr(row, "edition", "") or "",
                is_pooled=bool(getattr(row, "is_pooled", False)),
                consequence=getattr(row, "consequence", "") or "",
                n_train_carriers=int(getattr(row, "n_train", 0) or 0),
                n_test_carriers=int(getattr(row, "n_test", 0) or 0),
                lineage_2_share=getattr(row, "lineage_2_share", None),
                n_carriers=getattr(row, "n_carriers", None))
    pos = int(row.genome_position)
    if int(getattr(row, "n_positions", 1) or 1) > 1:
        return Edit(refusal=MULTI_POSITION, genome_position=pos, **_split_meta(meta))
    reason = getattr(row, "refusal_reason", "") or ""
    if reason:
        mapped = FROM_CELL_TABLE.get(reason, UNPARSED_HGVS)
        if mapped is None:                       # more than one base changes
            mapped = (INSERTION if "insertion" in meta["consequence"]
                      else NOT_SUBSTITUTION)
        return Edit(refusal=mapped, genome_position=pos, **_split_meta(meta))
    if not row.alt or not row.ref:
        return Edit(refusal=NOT_SUBSTITUTION, genome_position=pos,
                    **_split_meta(meta))

    meta["ref"] = row.ref
    edit = edit_at(axes, pos, row.alt, **meta)
    if not edit.ok:
        return edit
    # the cell table's own per-locus bases, recomputed here from the strand of
    # each block: a disagreement is a geometry disagreement, and the harness
    # must not write a base on geometry the table was not built with
    if row.alt_by_locus:
        want = dict(p.split(":") for p in row.alt_by_locus.split("|"))
        got = {w.locus: w.base for w in edit.writes}
        if want != got:
            raise ValueError(f"{row.variant} ({row.drug}) g.{row.genome_position}: the "
                             f"cell table says {want} and this geometry says {got}. The "
                             f"cell table was not built on these loci.")
    if int(row.n_blocks) != len(edit.writes):
        raise ValueError(f"{row.variant} ({row.drug}) g.{row.genome_position}: the cell "
                         f"table found {row.n_blocks} block(s), this geometry "
                         f"{len(edit.writes)}")
    # an ambiguous back-solve: keep the alternatives in the row rather than
    # refusing, and say which allele was written
    n_alt = int(getattr(row, "n_alt", 1) or 1)
    if n_alt > 1:
        edit.alts = tuple(_routes_for(row, axes)) or (row.alt,)
    return edit


def _routes_for(row, axes):
    """Every forward-strand base that reaches a protein row's named residue.

    Only the 3rd edition needs this: it spells out no allele, so 29 of its 86
    arm-A cells have two single-base routes to the same residue. The 2nd edition
    names the allele and has none, which is why `merged_arm_a(prefer=...)` can
    make the ambiguity mostly go away.
    """
    protein = wv.parse_protein_sub(row.hgvs) if str(row.hgvs).startswith("p.") else None
    if protein is None:
        return []
    hits = axes.pmap.get(int(row.genome_position), ())
    own = wc.primary_hit(hits, row.gene)
    if own is None:
        return []
    _codon, _src, alts = wc.single_nt_routes(
        axes.geom[own.locus], axes.refs[own.locus]["dna"], own, protein[2])
    return [a if own.strand == "+" else _complement(a) for a in (alts or [])]


#: our consequence label -> the catalogue's `effect` vocabulary, so a synthetic
#: control lands in the same `effect` stratum as the arm-A cells it controls for
EFFECT_OF = {"missense": "missense_variant", "nonsense": "stop_gained",
             "synonymous": "synonymous_variant", "other": "other",
             "noncoding": "upstream_gene_variant"}

NONSYNONYMOUS = ("missense", "nonsense", "other")


def codon_edits(axes, locus, codon, want=NONSYNONYMOUS, index=None, carriers_in=None,
                forbid=(), **meta):
    """Every single-base change at one reference codon, as resolved `Edit`s.

    The constructor for the synthetic arms (D, D2 and N). `want` filters on the
    consequence the change would have on H37Rv's codon, `forbid` drops genome
    positions (for arm D, everything the catalogue grades for this drug), and a
    `who_cells.TokenIndex` in `index` drops any change whose token an isolate in
    `carriers_in` (a bool mask over the cache's isolates, normally the drug's
    training rows) already carries -- so what comes back is novel by the same
    definition arm A uses.

    `want` is tested at `locus`. At one of the 984 two-locus positions the other
    locus's write may still be synonymous and make no token, so the per-locus
    `expected` is the thing to read, never the arm's label.
    """
    g = axes.geom[locus]
    out = []
    if g.kind != "protein" or codon < 0 or codon >= len(g.codon_cols):
        return out
    ref = axes.refs[locus]["dna"]
    cols = [int(c) for c in g.codon_cols[codon]]
    bases = [ref[c] for c in cols]
    forbid = {int(p) for p in forbid}
    for phase in range(3):
        col = g.reg_len + cols[phase]
        pos = axes.pos_of.get((locus, "dna", col))
        if pos is None or pos in forbid:
            continue
        own = next((h for h in axes.pmap[pos]
                    if h.locus == locus and h.block == "dna"), None)
        if own is None:
            continue
        for b in "ACGT":
            if b == bases[phase]:
                continue
            cons, makes = _consequence(g, ref, col, b)
            if cons not in want or not makes:
                continue
            fwd = b if own.strand == "+" else _complement(b)
            if index is not None and seen_by(axes, index, pos, fwd, carriers_in):
                continue
            e = edit_at(axes, pos, fwd,
                        variant=f"{locus}_c.{3 * codon + phase + 1}{bases[phase]}>{b}",
                        gene=locus, effect=EFFECT_OF[cons], consequence=EFFECT_OF[cons],
                        codon=codon, phase=phase, synthetic=True, **meta)
            if e.ok and sum(e.expected.values()):
                out.append(e)
    return out


def carrier_rows(axes, index, pos, fwd_alt):
    """Cache rows carrying the token this edit would create, over EVERY hit.

    Every locus the position maps to is asked, because the edit is written to all
    of them, so a real carrier of the variant is an isolate carrying the token at
    any of them.
    """
    from modalities.sequences import BASE_TO_COLUMN
    from models.locusfusion.layout import SLOTS
    out = np.zeros(0, np.int64)
    for h in axes.pmap.get(int(pos), ()):
        local = fwd_alt if h.strand == "+" else _complement(fwd_alt)
        ch = SLOTS[h.block][0] + BASE_TO_COLUMN.get(local, 5)
        out = np.union1d(out, index.carriers(h.locus, h.coord, ch))
    return out


def seen_by(axes, index, pos, fwd_alt, carriers_in=None):
    """Does any isolate carry the token this edit would create?

    `carriers_in` restricts the question to a set of isolates (normally the
    drug's training rows); without it, any isolate in the cache counts.
    """
    rows = carrier_rows(axes, index, pos, fwd_alt)
    return bool(len(rows)) and (carriers_in is None or bool(carriers_in[rows].any()))


# --- which isolates can carry it ------------------------------------------------

def eligible(axes, seqs, edit, cached_n_occ=None, keep=None, V=MAX_VARIANTS):
    """(mask, {reason: count}) over the pool rows for one edit.

    `keep` is the rows still in play (everything by default); each count is then
    over the rows no earlier reason had already taken, so the counts of a caller
    that applies its own filters first still sum to the pool.

    Four exclusions, and each one keeps an invariant alive:

    * `already_carrying_variant` -- the isolate's base at a written column is
      already the alt, so there is nothing in-silico about the edit;
    * `other_base_at_column` -- it carries some *other* base there, so the
      write would change a token rather than add one;
    * `codon_not_reference` -- a coding write whose codon is already changed at
      another position, where the resulting residue would depend on both changes
      and the consequence is no longer the one the catalogue graded;
    * `over_cap` -- `n_occ >= 16` at a touched locus, where a new token can
      displace an existing one instead of being added.

    Together they make the token count rise by exactly `edit.expected[locus]`
    for every selected row, which is what `edit_batch` asserts.
    """
    keep = np.ones(seqs.n, bool) if keep is None else np.asarray(keep, bool).copy()
    counts = dict.fromkeys(EXCLUSIONS, 0)
    for w in edit.writes:
        b = seqs.blocks[w.locus][w.block]
        g = axes.geom[w.locus]
        off = g.reg_len if w.block == "dna" else 0
        col = w.column - off
        here = b.up[:, col]
        carrying = keep & (here == ord(w.base))
        counts["already_carrying_variant"] += int(carrying.sum())
        keep &= ~carrying
        other = keep & (here != ord(w.ref))
        counts["other_base_at_column"] += int(other.sum())
        keep &= ~other
        if w.codon >= 0 and w.block == "dna" and w.codon < len(g.codon_cols):
            cols = np.asarray(g.codon_cols[w.codon], np.int64)
            refs = np.frombuffer(
                "".join(axes.refs[w.locus]["dna"][int(c)] for c in cols).encode(),
                np.uint8)
            dirty = keep & (b.up[:, cols] != refs[None, :]).any(1)
            counts["codon_not_reference"] += int(dirty.sum())
            keep &= ~dirty
    if cached_n_occ is not None:
        for locus in edit.loci:
            over = keep & (cached_n_occ[:, axes.index(locus)] >= V)
            counts["over_cap"] += int(over.sum())
            keep &= ~over
    return keep, counts


# --- the write ------------------------------------------------------------------

def edit_batch(axes, seqs, rows, edit, baseline=None, V=MAX_VARIANTS):
    """Write `edit` into `rows` of the pool and return the spliced tensors.

    `rows` are ascending indices into `seqs.rows`. `baseline` is the cache's own
    `{field: (n_rows, L, ...)}` slice for exactly those rows; when it is given,
    the affected loci are replaced in a *clone* of it and the result is a tensor
    the model can be run on unchanged, and the baseline's `n_occ` is what the
    token-count assertion is measured against.

    Returns `{"tokens": {locus: dict}, "batch": {field: array}|None,
              "added": {locus: (n_rows,) int}}`.
    """
    rows = np.asarray(rows, np.int64)
    if rows.ndim != 1 or (np.diff(rows) <= 0).any():
        raise ValueError("`rows` must be strictly ascending (slot = rank in rows)")
    if not edit.ok:
        raise ValueError(f"{edit.variant}: refused ({edit.refusal}), nothing to write")
    tokens, added = {}, {}
    for locus in edit.loci:
        g = axes.geom[locus]
        src = seqs.blocks[locus]
        # a COPY of the affected rows of the affected blocks, so the pool itself
        # is never mutated and a failed edit cannot leak into the next one
        blocks = {}
        for name in ("dna", "regulatory"):
            b = src[name]
            if b is None:
                blocks[name] = None
                continue
            blocks[name] = Block(raw=b.raw[rows].copy(), up=b.up[rows].copy(),
                                 lens=b.lens[rows].copy(), occ=None)
        for w in (w for w in edit.writes if w.locus == locus):
            off = g.reg_len if w.block == "dna" else 0
            col = w.column - off
            b = blocks[w.block]
            if b is None:
                raise ValueError(f"{locus}: no {w.block} block to write to")
            # BOTH matrices: the nucleotide channel reads the raw byte, while
            # occupancy and translation read the upper-cased one
            b.raw[:, col] = ord(w.base)
            b.up[:, col] = ord(w.base)
        for name, b in blocks.items():
            if b is not None:
                b.occ = tk._occupied(b.up, b.lens, axes.refs[locus][name])
        t = tokenise(axes, seqs, locus, sel=None, blocks=blocks, V=V)
        if t["n_occ"].shape[0] != len(rows):
            raise AssertionError("re-tokenised a different number of rows")
        tokens[locus] = t
        base_occ = (baseline["n_occ"][:, axes.index(locus)] if baseline is not None
                    else tokenise(axes, seqs, locus, sel=rows, V=V)["n_occ"])
        delta = t["n_occ"].astype(np.int64) - np.asarray(base_occ, np.int64)
        want = edit.expected[locus]
        if not (delta == want).all():
            bad = np.flatnonzero(delta != want)[:5]
            raise AssertionError(
                f"{edit.variant} at {locus}: the token count moved by "
                f"{sorted(set(delta.tolist()))} where every row must move by {want} "
                f"(rows {bad.tolist()} of {len(rows)}). A silent no-op or a cap "
                f"displacement -- not a result.")
        added[locus] = delta
    batch = None
    if baseline is not None:
        batch = {f: np.array(baseline[f], copy=True) for f in TOKEN_FIELDS}
        for locus, t in tokens.items():
            li = axes.index(locus)
            for f in TOKEN_FIELDS:
                batch[f][:, li] = t[f]
    return {"tokens": tokens, "batch": batch, "added": added}


def cache_slice(ts, rows, loci=None):
    """`{field: (n_rows, L, ...)}` straight out of a TokenSet, locus axis in order."""
    rows = np.asarray(rows, np.int64)
    idx = ([ts.loci.index(l) for l in loci] if loci is not None
           else list(range(len(ts.loci))))
    return {f: getattr(ts, f)[rows][:, idx] for f in TOKEN_FIELDS}


def refusal_tally(edits):
    """`{refusal: count}` over resolved edits, every code present, zeros included."""
    out = dict.fromkeys(REFUSALS, 0)
    for e in edits:
        if e.refusal:
            out[e.refusal] = out.get(e.refusal, 0) + 1
    return out
