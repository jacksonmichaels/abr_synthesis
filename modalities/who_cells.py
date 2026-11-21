"""The in-silico mutation cell table: which graded WHO variants we can write into
an isolate, where in LocusFusion's own column geometry they land, and whether the
training data has ever seen one.

A "cell" is one (drug, variant, edition). The table says, for each, whether the
variant can be realised at all (one genome position, one nucleotide substitution,
inside our 19 loci) and if so which arm it belongs to:

* **arm A** -- editable and NOVEL: no training isolate labelled for that drug
  carries a token with that nucleotide at that column, so a model scoring an
  isolate we edit is extrapolating;
* **arm B** -- editable and SEEN: training isolates do carry it;
* refused -- with `refusal_reason` saying which gate it failed.

Four things here are easy to get wrong, and each one has already cost a number:

**The position map is a MULTIMAP.** It is built from LocusFusion's own geometry
(`modalities.cds.block_frame`'s `ref_gap_cols`/`genome_start`/`genome_end`/`strand`,
turned into positions exactly as `models/locusfusion/tokenizer.py`'s
`_frame_maps.positions()` does), keeping the non-gap columns the tokenizer keeps.
That is 41,854 genome positions over the 19 loci and their promoter windows -- and
**984 of them belong to two loci at once**: fabG1+inhA 825, ethA+ethR 62,
embA+embC 31, gyrA+gyrB 31, rpoB+rpoC 31, embA+embB 4. Every locus a position hits
is recorded in `loci`/`n_blocks`, because an edit written to only one of two blocks
makes a half-carrier that no real isolate resembles.

**Three genes are invisible by name.** The 3rd edition absorbs fabG1 into inhA,
furA into katG and aftA into embC (their `Gene_Coordinates` comments say so), and
`fabG1` has no row of its own at all. fabG1's promoter variants are filed as inhA
with large negative offsets -- `inhA_c.-777C>T` is the classic fabG1 -15, at
g.1673425. So the join is by position, never by gene name.

**Genome positions are 1-based; the tokenizer's are 0-based.** `cds.genome_span`
returns a 0-based half-open span, so a catalogue `genome_index` of P is the
tokenizer's P-1. Getting this wrong moves every edit one base along.

**Strand.** The catalogue's HGVS alleles are GENE-strand and the aligned FASTAs
store a minus-strand locus in the gene's own direction, so those two agree; the
2nd edition's `ref_nt`/`alt_nt` are FORWARD-strand and do not. This module settles
the orientation per row against the H37Rv reference base itself rather than
trusting a gene-strand table, reports `ref`/`alt` forward-strand next to the genome
coordinate, and gives the per-locus base an editor actually writes in
`alt_by_locus` -- which can differ between two loci sharing one position
(ethA is '-' where ethR is '+').

Login-node safe: reference rows and one token cache, ~1 min, ~2 GB.

    python -m modalities.who_cells --build        # writes paths.WHO_CELLS
    python -m modalities.who_cells                # summarise what is there
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common import paths
from modalities import cds, who_variants as wv
from modalities.biochem import CODON_TABLE
from modalities.regulatory.modality import DRUG_NAME_TO_WHO
from modalities.sequences import BASE_TO_COLUMN, reference_row
# read-only: the cell table is defined against LocusFusion's column geometry and
# its token cache, so it reads the tokenizer rather than re-deriving either.
from models.locusfusion.layout import SLOTS
from models.locusfusion.tokenizer import (LOCI_19, MAX_VARIANTS, TokenSet,
                                          locus_geometry, regulatory_for)

#: the project drugs, in the token cache's own column order
DRUGS = list(DRUG_NAME_TO_WHO)

#: the token cache and split the cells are judged against: the inputs of the
#: canonical 19-locus LocusFusion run (`v5_fixed_match_L2`).
TOKEN_CACHE = paths.LF_TOKEN_CACHE / "tokens_multidrug11_nosyn_res_6e00647ca1.npz"
SPLIT_FILE = Path(paths.SPLIT_DIR) / "heldout_2" / "MULTIDRUG.csv"

COMPLEMENT = str.maketrans("ACGT-N", "TGCA-N")

#: why a candidate row cannot be written into a sequence, tested in this order.
#: `not_a_substitution` is far the biggest: 80% of the group-1/2 single-position
#: rows are frameshifts, which have no single-base realisation.
REFUSALS = ("outside_19_loci", "not_a_substitution", "block_wider_than_one_bp",
            "gene_not_at_position", "off_reference_codon", "ref_not_in_h37rv",
            "no_single_nt_route")

#: the lineage-2 sublineages, whose share of a variant's catalogue carriers says
#: whether "never seen in training" is a fact about the variant or an artefact of
#: holding lineage 2 out
LINEAGE_2 = ("lineage_2", "lineage_2.1", "lineage_2.2")

CELL_COLUMNS = ("drug", "gene", "variant", "hgvs", "consequence", "effect",
                "group", "tier", "stage", "edition", "in_3rd", "is_pooled",
                "genome_position", "ref", "alt", "alt_by_locus", "n_alt",
                "loci", "n_blocks", "changes_vs_2nd", "n_carriers",
                "lineage_2_share", "n_train", "n_test", "n_all",
                "novel", "novel_position", "novel_residue", "arm",
                "refusal_reason")


# --- geometry -------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    """One alignment column of one locus that a genome position lands on."""
    locus: str
    block: str          # 'dna' (the gene record) | 'regulatory' (promoter window)
    column: int         # column on the locus's merged [promoter | record] axis
    coord: float        # codons from the start codon -- the cache's own float32
    strand: str         # of the block's reference row, in forward coordinates
    codon: int          # reference codon index, -1 off one
    phase: int          # position within that codon, -1 off one


def _block_positions(frame, length):
    """(0-based genome position per column, is-a-reference-base per column).

    `models/locusfusion/tokenizer.py::_frame_maps.positions`, lifted verbatim: a
    block's reference row degaps to an exact genome substring, so the count of
    reference bases before a column places it exactly.
    """
    is_base = np.ones(length, np.int64)
    gaps = np.asarray(frame.get("ref_gap_cols", ()), np.int64)
    if gaps.size:
        is_base[gaps[gaps < length]] = 0
    n = np.concatenate([[0], np.cumsum(is_base)])[:length]
    if frame.get("genome_start") is None:
        return None, is_base
    return (frame["genome_start"] + n if frame["strand"] == "+"
            else frame["genome_end"] - 1 - n), is_base


def locus_geometries(genotype_dir=None, regulatory_dir=None, drugs=DRUGS,
                     regulatory=None, verbose=False):
    """`{locus: (LocusGeometry, reference row, {block: frame})}` over the 19 loci.

    The same `reg_len` the tokenizer would use, so `keep`, `coord`, `codon` and
    `phase` are bit-identical to the ones in the token cache.

    `regulatory` is the list of loci that have a promoter block. It defaults to
    `regulatory_for(drugs, LOCI_19)`, which is what `build_tokens` computed --
    but a caller holding a token cache should pass the cache's own
    `config["regulatory"]` instead of trusting a reconstruction, and must never
    build the list by globbing the promoter directory: that directory holds a
    fabG1 window the cache does not use, and giving fabG1 a 656-column promoter
    block the model never saw moves every column index on that locus.
    """
    genotype_dir = str(genotype_dir or paths.REAL_GENOTYPE_DIR)
    regulatory_dir = str(regulatory_dir or paths.REAL_REGULATORY_DIR)
    regulatory = (list(regulatory) if regulatory is not None
                  else regulatory_for([d.upper() for d in drugs], LOCI_19))
    out = {}
    for locus in LOCI_19:
        ref = reference_row(genotype_dir, locus)
        if not ref:
            raise ValueError(f"{locus}: no H37Rv row in {genotype_dir}")
        dna_len = len(ref)
        rref = reference_row(regulatory_dir, locus) if locus in regulatory else None
        reg_len = len(rref) if rref else 0
        geom = locus_geometry(locus, dna_len, ref, genotype_dir, reg_len,
                              regulatory_dir)
        frames = {"dna": cds.block_frame(genotype_dir, locus, dna_len,
                                         translated=True)}
        if reg_len:
            frames["regulatory"] = cds.block_frame(regulatory_dir, locus, reg_len)
        out[locus] = (geom, ref, frames)
        if verbose:
            print(f"[cells] {locus:6s} {geom.kind:9s} record={dna_len:5d} "
                  f"promoter={reg_len:5d} kept={geom.kept:5d} "
                  f"strand={frames['dna'].get('strand')}", flush=True)
    return out


def position_map(geometries=None, **kw):
    """`{1-based genome position: (Hit, ...)}` over the 19 loci and their promoters.

    A MULTIMAP: 984 of the 41,854 positions belong to two loci at once. Only
    columns that are a reference base and that the tokenizer keeps (`geom.keep`,
    which drops the promoter columns the gene record already covers) are in it, so
    a position in the map is a position a token can exist at.
    """
    geometries = geometries if geometries is not None else locus_geometries(**kw)
    out = {}
    for locus, (geom, _ref, frames) in geometries.items():
        blocks = []
        if "regulatory" in frames:
            blocks.append(("regulatory", 0, geom.reg_len, frames["regulatory"]))
        blocks.append(("dna", geom.reg_len, geom.total - geom.reg_len,
                       frames["dna"]))
        for block, offset, length, frame in blocks:
            pos, is_base = _block_positions(frame, length)
            if pos is None:
                raise ValueError(f"{locus}/{block}: no genome span; the cell table "
                                 f"cannot be built on the tokenizer's fallback path")
            for i in range(length):
                col = offset + i
                if not is_base[i] or not geom.keep[col]:
                    continue
                hit = Hit(locus, block, col, float(geom.coord[col]),
                          frame["strand"], int(geom.codon[col]),
                          int(geom.phase[col]))
                out.setdefault(int(pos[i]) + 1, []).append(hit)
    return {p: tuple(h) for p, h in out.items()}


# --- the token index ------------------------------------------------------------

class TokenIndex:
    """Which isolates carry a token at a given column, nucleotide, or residue.

    Three keyed views of one token cache, because "novel" has three defensible
    readings and the strictest one is the one the arms use:

    * `carriers(locus, coord, channel)` -- this exact nucleotide at this exact
      column: the token the model would see after the edit;
    * `carriers_at(locus, coord)` -- any changed base at this column at all;
    * `carriers_residue(locus, codon, residue)` -- this residue at this codon,
      whichever nucleotide route produced it.
    """

    def __init__(self, tokens, verbose=False):
        self.loci = list(tokens.loci)
        self.isolate_ids = list(tokens.isolate_ids)
        self.drugs = list(tokens.drugs)
        self.Y = tokens.Y
        self.n = tokens.n
        self._tok, self._pos, self._res = {}, {}, {}
        for li, locus in enumerate(self.loci):
            rows, slots = np.nonzero(tokens.valid[:, li, :])
            coord = tokens.coord[rows, li, slots]
            feat = tokens.feat[rows, li, slots]
            bits = coord.copy().view(np.int32).astype(np.int64)
            nt = feat[:, SLOTS["dna"][0]:SLOTS["regulatory"][1]].argmax(1)
            self._tok[locus] = _group(bits * 16 + nt, rows)
            self._pos[locus] = _group(bits, rows)
            res = feat[:, SLOTS["residue"][0]:SLOTS["residue"][1]]
            keep = res.max(1) > 0
            codon = np.floor(coord[keep]).astype(np.int64)
            self._res[locus] = _group(codon * 64 + res[keep].argmax(1),
                                      rows[keep])
            if verbose:
                print(f"[cells] {locus:6s} {len(rows):8,d} tokens, "
                      f"{len(self._tok[locus][0]):6,d} distinct (column, base)",
                      flush=True)

    def carriers(self, locus, coord, channel):
        bits = int(np.float32(coord).view(np.int32))
        return _lookup(self._tok[locus], bits * 16 + channel)

    def carriers_at(self, locus, coord):
        return _lookup(self._pos[locus], int(np.float32(coord).view(np.int32)))

    def carriers_residue(self, locus, codon, residue):
        return _lookup(self._res[locus], int(codon) * 64 + int(residue))


def _group(code, rows):
    """(sorted distinct codes, start offset per code, rows in code order)."""
    order = np.argsort(code, kind="stable")
    scode, srows = code[order], rows[order]
    uniq, start = np.unique(scode, return_index=True)
    return uniq, np.append(start, len(scode)), srows


def _lookup(index, code):
    uniq, start, srows = index
    i = int(np.searchsorted(uniq, code))
    if i >= len(uniq) or uniq[i] != code:
        return np.zeros(0, np.int64)
    return srows[start[i]:start[i + 1]]


# --- realising one variant ------------------------------------------------------

def _complement(s):
    return s.translate(COMPLEMENT)


def primary_hit(hits, gene):
    """The hit the variant's own annotation refers to: the annotated gene's own
    column, the gene record in preference to its promoter window."""
    own = [h for h in hits if h.locus == gene]
    if not own:
        return None
    return next((h for h in own if h.block == "dna"), own[0])


def _codon_bases(geom, ref, hit):
    """(the reference codon's three gene-strand bases, the phase) at a hit."""
    if hit.codon < 0 or hit.codon >= len(geom.codon_cols) or hit.phase < 0:
        return None, None
    cols = geom.codon_cols[hit.codon]
    return [ref[int(c)] for c in cols], hit.phase


def single_nt_routes(geom, ref, hit, target):
    """Gene-strand bases at `hit` whose codon translates to `target`.

    `(reference codon, source residue, [alt bases])`, or `(None, None, None)` when
    the hit is not on a reference codon. A missense call that no single base change
    can reach comes back with an empty list, which is the `no_single_nt_route`
    refusal -- the catalogue saw that amino-acid change, but over more than the one
    position it lists for the row.
    """
    bases, phase = _codon_bases(geom, ref, hit)
    if bases is None:
        return None, None, None
    codon = "".join(bases)
    source = CODON_TABLE.get(codon, "X")
    alts = []
    for base in "ACGT":
        if base == bases[phase]:
            continue
        trial = list(bases)
        trial[phase] = base
        if CODON_TABLE.get("".join(trial)) == target:
            alts.append(base)
    return codon, source, alts


#: kept so that callers (and this module's own `_cell`) can use either name;
#: both were private until `models/locusfusion/edit.py` needed the back-solve to
#: report the alternatives of an ambiguous cell.
_primary, _routes = primary_hit, single_nt_routes


# --- the table ------------------------------------------------------------------

def candidates(frame, groups=wv.MARKER_GROUPS):
    """Rows that could be an in-silico cell: a drug we model, a marker grade, and
    exactly one genome position (a row with several is the catalogue reporting
    every base it saw change for one annotation, not one editable variant)."""
    return frame[(frame.drug != "")
                 & frame.confidence_group.isin(list(groups))
                 & (frame.n_positions == 1)].reset_index(drop=True)


def third_edition_annotations():
    """(variant_id, drug) -> the 3rd edition's annotations, for 2nd-edition rows.

    `effect`, `tier`, `stage`, `changes_vs_2nd_ed`, the catalogue carrier `count`
    and the lineage-2 share only exist in the 3rd edition, so a 2nd-edition cell
    borrows them where the 3rd edition grades the same variant for the same drug,
    and `in_3rd` says whether it did.
    """
    third = wv.load_variants()
    out = third[["variant_id", "drug", "effect", "tier", "stage",
                 "changes_vs_2nd_ed", "count"]].copy()
    out["lineage_2_share"] = lineage_2_share(third)
    return out.set_index(["variant_id", "drug"])


def split_masks(ts, split_file=None, verbose=False):
    """`{drug: {'train'|'test'|'all': (n,) bool}}` over the cache's isolate axis.

    Lifted out of `build_cells` so that a harness scoring the cells can judge
    "was this token ever in training" against the same rows the table was built
    from, rather than a second reading of the split file.
    """
    split_file = Path(split_file or SPLIT_FILE)
    split = pd.read_csv(split_file, dtype={"New_ID": str}).set_index("New_ID")
    # an isolate the split file does not name counts as excluded, as it does for
    # the runners: they apply the split only to the isolates a drug has a label
    # for, so one unnamed isolate is a cohort difference, not a broken split
    roles = split.role.reindex(ts.isolate_ids).fillna("excluded").to_numpy()
    unnamed = int((roles == "excluded").sum()
                  - (split.role.reindex(ts.isolate_ids) == "excluded").sum())
    if unnamed and verbose:
        print(f"[cells] {unnamed} cache isolate(s) are not in {split_file.name}; "
              f"counted as excluded", flush=True)
    masks = {}
    for d in ts.drugs:
        labelled = ts.Y[:, ts.drugs.index(d)] != -1
        masks[d] = {"train": (roles == "train") & labelled,
                    "test": (roles == "test") & labelled,
                    "all": np.ones(ts.n, bool)}
    if verbose:
        print(f"[cells] {split_file}: "
              + ", ".join(f"{d[:3]} {int(m['train'].sum())}/{int(m['test'].sum())}"
                          for d, m in masks.items()), flush=True)
    return masks, roles


def cells_from(cand, edition, pmap, geometries, genome, index, masks, annot=None,
               warnings=None):
    """`_cell` over a candidate frame -> a DataFrame with `CELL_COLUMNS`.

    The body of `build_cells`'s inner loop, public so that another arm of the
    in-silico experiment (the group-4/5 non-marker pool, which is far too big to
    keep as a second artifact on disk) resolves its cells through exactly this
    code and not a second copy of it.
    """
    cand = cand.copy()
    annot = third_edition_annotations() if annot is None else annot
    warnings = [] if warnings is None else warnings
    # vectorised, because a `lineage_4.1`-style name cannot be a namedtuple
    # field and itertuples silently renames it to a positional `_12`
    cand["lineage_2_share"] = lineage_2_share(cand)
    records = [_cell(row, edition, pmap, geometries, genome, index, masks, annot,
                     warnings)
               for row in cand.itertuples(index=False)]
    return pd.DataFrame.from_records(records, columns=list(CELL_COLUMNS))


def build_cells(editions=wv.EDITIONS, out=None, tokens=None, split_file=None,
                groups=wv.MARKER_GROUPS, verbose=True):
    """Build the unified cell table and write it to `out` (default paths.WHO_CELLS).

    One row per (drug, variant, edition) over `candidates()`, in both editions.
    `groups` are the confidence groups the candidate pool is drawn from; the
    default (the marker grades 1 and 2) is the artifact every read-out means by
    "the cell table".
    """
    out = Path(out or paths.WHO_CELLS)
    genome, _ = cds._genome()
    if not genome:
        raise RuntimeError(f"no H37Rv genome at {paths.GENBANK}")

    geometries = locus_geometries(verbose=verbose)
    pmap = position_map(geometries)
    if verbose:
        shared = sum(1 for h in pmap.values() if len({x.locus for x in h}) > 1)
        print(f"[cells] position map: {len(pmap):,} genome positions, {shared} in "
              f"two loci at once", flush=True)

    ts = tokens if tokens is not None else TokenSet.load(TOKEN_CACHE)
    index = TokenIndex(ts, verbose=verbose)
    masks, _roles = split_masks(ts, split_file, verbose=verbose)

    annot = third_edition_annotations()
    frames, warnings = [], []
    for edition in editions:
        cand = candidates(wv.load_variants(edition=edition), groups=groups)
        if verbose:
            print(f"[cells] {edition}: {len(cand):,} single-position group-"
                  f"{'/'.join(str(g) for g in groups)} candidate rows", flush=True)
        frames.append(cells_from(cand, edition, pmap, geometries, genome, index,
                                 masks, annot, warnings))

    cells = pd.concat(frames, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out, index=False)
    if verbose:
        print(f"[cells] wrote {out} ({len(cells):,} rows x {cells.shape[1]} cols)",
              flush=True)
        summarise(cells)
        for w in warnings[:20]:
            print(f"[cells] WARNING {w}", flush=True)
        if len(warnings) > 20:
            print(f"[cells] ... and {len(warnings) - 20} more warnings", flush=True)
    return cells


def lineage_2_share(frame):
    """(lineage 2 + 2.1 + 2.2) / every lineage count, per row; null where the
    catalogue reports no carriers at all (and NA on the 2nd edition, which has no
    lineage columns). 18 of the 86 3rd-edition arm-A cells have more than 80% of
    their catalogue carriers in lineage 2, and our split holds lineage 2 out -- so
    for those, "absent from training" is partly the split, not generalisation."""
    lineage = [c for c in frame.columns if c.startswith(wv.LINEAGE_PREFIX)]
    if not lineage:
        return pd.array([pd.NA] * len(frame), dtype="Float64")
    total = frame[lineage].sum(axis=1).astype("Float64")
    two = frame[[c for c in LINEAGE_2 if c in frame.columns]].sum(axis=1)
    return (two.astype("Float64") / total.replace(0, pd.NA)).astype("Float64")


def _cell(row, edition, pmap, geometries, genome, index, masks, annot, warnings):
    """One cell. Every `return` before the end is a refusal."""
    pos = row.genome_positions[0]
    hits = pmap.get(pos, ())
    if edition == wv.THIRD_EDITION:
        share = (None if pd.isna(row.lineage_2_share)
                 else float(row.lineage_2_share))
        extra = dict(effect=row.effect, tier=row.tier, stage=row.stage,
                     changes_vs_2nd=row.changes_vs_2nd_ed,
                     n_carriers=row.count, lineage_2_share=share, in_3rd=True)
    else:
        key = (row.variant_id, row.drug)
        a = annot.loc[key] if key in annot.index else None
        if a is not None and isinstance(a, pd.DataFrame):
            a = a.iloc[0]
        extra = dict(
            effect="" if a is None else a.effect, tier="" if a is None else a.tier,
            stage="" if a is None else a.stage,
            changes_vs_2nd="" if a is None else a.changes_vs_2nd_ed,
            n_carriers=None if a is None else int(a["count"]),
            lineage_2_share=(None if a is None or pd.isna(a.lineage_2_share)
                             else float(a.lineage_2_share)),
            in_3rd=a is not None)

    base = dict(drug=row.drug, gene=row.gene, variant=row.variant_id,
                hgvs=row.hgvs, consequence=row.consequence,
                group=row.confidence_group, edition=edition,
                is_pooled=bool(row.is_pooled),
                genome_position=pos, ref="", alt="", alt_by_locus="", n_alt=0,
                loci="|".join(dict.fromkeys(h.locus for h in hits)),
                n_blocks=len(hits), n_train=0, n_test=0, n_all=0,
                novel="", novel_position="", novel_residue="", arm="",
                refusal_reason="", **extra)

    if not hits:
        return dict(base, refusal_reason="outside_19_loci")

    protein = wv.parse_protein_sub(row.hgvs) if row.hgvs.startswith("p.") else None
    fwd_ref = genome[pos - 1]
    # An edition that publishes the alleles (the 2nd) needs no back-solve: the
    # only question is whether its minimal REF>ALT block really is one base
    # against one base. An edition that does not (the 3rd spells out nothing on a
    # `p.` row) has to be read from the notation, and a protein call then has to
    # be reached by changing one base of one codon.
    # With the alleles in hand the block width is the whole test, and it is
    # deliberately applied in preference to the notation: a 1 bp -> 1 bp block IS
    # one substitution whatever the annotation over it is called, which is how the
    # 2nd edition's 558 `p....fs` frameshift candidates are refused (no frameshift
    # has a 1 bp block) while four `<gene>_p.Met1?` rows are admitted. Those four
    # carry a POOLED annotation -- a grade on "the start codon was hit", not on
    # that one base change -- so they are editable but `is_pooled` is True and a
    # harness that wants only individually graded variants should drop them.
    explicit = bool(row.ref_fwd) and bool(row.alt_fwd)
    if explicit:
        if len(row.ref_fwd) != 1 or len(row.alt_fwd) != 1:
            return dict(base, refusal_reason="block_wider_than_one_bp")
    elif row.variant_type != "snv" and protein is None:
        return dict(base, refusal_reason="not_a_substitution")

    # --- the forward-strand alleles ------------------------------------------
    n_alt = 1
    if explicit:
        if row.ref_fwd != fwd_ref:
            return dict(base, ref=fwd_ref, refusal_reason="ref_not_in_h37rv")
        fwd_alt = row.alt_fwd
        if protein is not None:
            _check_protein_route(row, protein, hits, geometries, fwd_alt, warnings)
    elif protein is None:
        # a nucleotide row: the catalogue spells the alleles out, gene-strand.
        # Orientation is settled against H37Rv itself, not a gene-strand table.
        if row.ref == fwd_ref:
            fwd_alt = row.alt
        elif _complement(row.ref) == fwd_ref:
            fwd_alt = _complement(row.alt)
        else:
            return dict(base, ref=fwd_ref, refusal_reason="ref_not_in_h37rv")
    else:
        # a protein row with no alleles: back-solve the codon on the annotated
        # gene's own grid
        src, num, dst = protein
        own = _primary(hits, row.gene)
        if own is None:
            return dict(base, ref=fwd_ref, refusal_reason="gene_not_at_position")
        geom, ref_row, _ = geometries[own.locus]
        codon, source, alts = _routes(geom, ref_row, own, dst)
        if codon is None:
            return dict(base, ref=fwd_ref, refusal_reason="off_reference_codon")
        if source != src:
            warnings.append(f"{row.variant_id} ({row.drug}): HGVS says {src} at "
                            f"codon {num} but H37Rv codon {codon} reads {source}")
        if not alts:
            return dict(base, ref=fwd_ref, refusal_reason="no_single_nt_route")
        n_alt = len(alts)
        fwd_alt = alts[0] if own.strand == "+" else _complement(alts[0])

    if len(fwd_alt) != 1 or fwd_alt == fwd_ref:
        return dict(base, ref=fwd_ref, refusal_reason="not_a_substitution")

    # --- the edit, per locus, and who already carries it ----------------------
    carriers, per_locus = np.zeros(0, np.int64), []
    seen = False
    novel_pos, novel_res = True, None
    for hit in hits:
        local = fwd_alt if hit.strand == "+" else _complement(fwd_alt)
        per_locus.append(f"{hit.locus}:{local}")
        channel = SLOTS[hit.block][0] + BASE_TO_COLUMN.get(local, 5)
        rows_here = index.carriers(hit.locus, hit.coord, channel)
        carriers = np.union1d(carriers, rows_here)
        if len(index.carriers_at(hit.locus, hit.coord)):
            novel_pos = False
        if protein is not None and hit.codon >= 0:
            res = _residue_index(protein[2])
            if res is not None:
                hit_novel = not len(index.carriers_residue(hit.locus, hit.codon,
                                                           res))
                novel_res = hit_novel if novel_res is None else (novel_res
                                                                 and hit_novel)
    mask = masks[row.drug]
    n = {k: int(mask[k][carriers].sum()) if len(carriers) else 0
         for k in ("train", "test", "all")}
    seen = n["train"] > 0
    return dict(base, ref=fwd_ref, alt=fwd_alt, n_alt=n_alt,
                alt_by_locus="|".join(per_locus),
                n_train=n["train"], n_test=n["test"], n_all=n["all"],
                novel=not seen, novel_position=novel_pos,
                novel_residue="" if novel_res is None else novel_res,
                arm="B" if seen else "A")


def _check_protein_route(row, protein, hits, geometries, fwd_alt, warnings):
    """Does the 2nd edition's own base change really produce the residue it names?

    The 2nd edition publishes an allele for every `p.` row, so its protein calls
    can be checked rather than solved: write its base into H37Rv's codon on the
    annotated gene's grid and the codon must translate to the named residue. A
    disagreement is recorded as a warning, not a refusal -- the catalogue's allele
    is the record, and a mismatch means our codon grid and its annotation differ.
    """
    src, num, dst = protein
    own = _primary(hits, row.gene)
    if own is None:
        return
    geom, ref_row, _ = geometries[own.locus]
    bases, phase = _codon_bases(geom, ref_row, own)
    if bases is None:
        return
    local = fwd_alt if own.strand == "+" else _complement(fwd_alt)
    trial = list(bases)
    trial[phase] = local
    got = CODON_TABLE.get("".join(trial))
    if got != dst:
        warnings.append(f"{row.variant_id} ({row.drug}): the 2nd edition's "
                        f"{row.ref_fwd}>{row.alt_fwd} at g.{row.genome_positions[0]} "
                        f"turns H37Rv codon {''.join(bases)} into {''.join(trial)} "
                        f"= {got}, but the call names {dst}")


def _count(row, column):
    """One nullable integer count off an itertuples row; a null reads as zero."""
    v = getattr(row, column)
    return 0 if pd.isna(v) else int(v)


def _residue_index(aa):
    """Index of a one-letter residue in the token cache's residue alphabet."""
    from models.locusfusion.tokenizer import RESIDUES
    return RESIDUES.index(aa) if aa in RESIDUES else None


# --- read-out -------------------------------------------------------------------

def load_cells(path=None):
    """The cell table, with the string columns read back as strings.

    `refusal_reason` is empty on an editable cell and `arm` on a refused one;
    pandas would otherwise hand both back as NaN and `cells.refusal_reason == ""`
    would quietly select nothing.
    """
    path = Path(path or paths.WHO_CELLS)
    if not path.exists():
        raise FileNotFoundError(f"{path} not built yet -- run "
                                f"`python -m modalities.who_cells --build`")
    cells = pd.read_csv(path, dtype={"tier": str, "stage": str})
    for col in ("arm", "refusal_reason", "effect", "tier", "stage",
                "changes_vs_2nd", "ref", "alt", "alt_by_locus", "loci"):
        cells[col] = cells[col].fillna("")
    return cells


def merged_arm_a(cells, prefer=wv.THIRD_EDITION):
    """Arm A de-duplicated across editions: one row per (drug, variant).

    The 3rd edition is preferred by default where both editions put a variant in
    arm A, so the annotations come from the edition that has them. `source` says
    which edition contributed each cell.

    `prefer=wv.SECOND_EDITION` is what an *editor* wants: the 2nd edition names
    the allele, so its rows have no codon back-solve and none of the 29 cells
    where two single-base routes reach the same residue -- and a 2nd-edition row
    has already borrowed `effect`/`tier`/`stage`/`count`/`lineage_2_share` from
    the 3rd wherever the 3rd grades the same variant, so preferring it costs no
    annotation. Either way the merged set is the same (drug, variant) pairs.
    """
    arm = cells[cells.arm == "A"].copy()
    order = {prefer: 0}
    for e in wv.EDITIONS:
        order.setdefault(e, 1)
    arm["_o"] = arm.edition.map(order)
    arm = arm.sort_values(["drug", "variant", "_o"], kind="mergesort")
    merged = arm.drop_duplicates(["drug", "variant"], keep="first").copy()
    both = arm.groupby(["drug", "variant"]).edition.nunique()
    merged["source"] = np.where(
        merged.set_index(["drug", "variant"]).index.map(both) > 1, "both",
        merged.edition)
    return merged.drop(columns="_o").reset_index(drop=True)


def summarise(cells):
    print(f"\n{len(cells):,} cells over {cells.edition.nunique()} editions")
    for edition, g in cells.groupby("edition"):
        arm_a = g[g.arm == "A"]
        print(f"\n--- {edition}: {len(g):,} candidate rows")
        print(f"  arm A (editable, novel) {len(arm_a):5d}    "
              f"arm B (editable, seen) {int((g.arm == 'B').sum()):5d}")
        ref = g[g.refusal_reason != ""].refusal_reason.value_counts()
        print("  refusals: " + ", ".join(f"{k} {v}" for k, v in ref.items()))
        print("  arm A by consequence: "
              + ", ".join(f"{k} {v}" for k, v in
                          arm_a.consequence.value_counts().items()))
        print("  arm A by drug: "
              + ", ".join(f"{k} {v}" for k, v in
                          arm_a.drug.value_counts().items()))
        print(f"  arm A cells with a real TEST carrier: "
              f"{int((arm_a.n_test > 0).sum())}")
    merged = merged_arm_a(cells)
    print(f"\nmerged arm A (de-duplicated across editions): {len(merged)} cells")
    print("  contributed by: "
          + ", ".join(f"{k} {v}" for k, v in merged.source.value_counts().items()))
    print("  by drug: " + ", ".join(f"{k} {v}" for k, v in
                                    merged.drug.value_counts().items()))
    print("  with >=1 real TEST carrier, by drug: "
          + ", ".join(f"{k} {v}" for k, v in
                      merged[merged.n_test > 0].drug.value_counts().items()))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="(re)build the table")
    ap.add_argument("--out", default=None, help="cell table path")
    ap.add_argument("--tokens", default=None, help="token cache npz")
    ap.add_argument("--split-file", default=None, help="split CSV")
    args = ap.parse_args(argv)
    if args.build:
        tokens = TokenSet.load(args.tokens) if args.tokens else None
        build_cells(out=args.out, tokens=tokens, split_file=args.split_file)
    else:
        summarise(load_cells(args.out))


if __name__ == "__main__":
    sys.exit(main())
