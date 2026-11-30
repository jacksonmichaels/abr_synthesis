"""Tests for `models/locusfusion/edit.py` and the harness in `insilico.py`.

Two halves.

**Synthetic (`test_a*`-`test_h*`)** -- a hand-built two-locus geometry with four
codons and one genome position deliberately shared between a `+` strand locus
and a `-` strand one. No alignments, no token cache, no GenBank: every invariant
that can be stated about *writing a base* is stated here, where the expected
answer is arithmetic rather than a measurement. This half runs in under a
second.

  * a coding synonymous write is an EXACT no-op -- the spliced tensors are
    byte-identical, which is the wiring test the whole experiment leans on, and
    a missense write at the same codon is the control that stops it passing
    vacuously;
  * a write lands in EVERY locus the position maps to, complemented per strand;
  * the token count rises by exactly one per touched locus, and a cap
    displacement or a silent no-op raises instead of returning a number;
  * both `raw` and `up` are written (a lower-case base would land in the N
    channel if only `up` were);
  * rows must be ascending, because a token's slot is its row's rank;
  * the exclusions (`eligible`) and the refusal codes (`resolve`) are complete
    and counted.

**Real data (`test_r*`)** -- the same code against the cache the
`v5_fixed_match_L2` weights record and the alignments it was built from: the
geometry matches the cache's own frame notes, the whole 2,368-row cell table
resolves to the measured arm and refusal counts, the two multi-block arm-A cells
really write two blocks, and a pool of real isolates re-tokenises to the cache
byte for byte and then takes a real arm-A edit with exactly one new token. These
read 1.1 GB of cache and the 19 + 17 FASTAs, so the suite is a CPU job, not a
login-node command:

    sbatch -c 4 job.sbatch bash -c 'python models/locusfusion/tests/test_insilico_edit.py'

READ-ONLY: `TokenSet.save` is replaced by a raiser for the life of the process,
nothing trains, and no FASTA, cache or checkpoint is written.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import paths                                                 # noqa: E402
from modalities import who_cells as wc                                   # noqa: E402
from modalities import who_variants as wv                                # noqa: E402
from modalities.biochem import CODON_TABLE                               # noqa: E402
from models.locusfusion import edit as ed                                # noqa: E402
from models.locusfusion import tokenizer as tk                           # noqa: E402
from models.locusfusion.layout import SLOTS                              # noqa: E402

#: the cache `outputs/model_weights_lf/v5_fixed_match_L2/<DRUG>/best.pt` records
CACHE = "tokens_multidrug11_nosyn_res_6e00647ca1.npz"
CELLS = "experiments/insilico_who/results/variant_cells.csv"

#: measured, not targets: the cell table as `modalities/tests/test_who_cells.py`
#: pins it, re-expressed in this module's refusal vocabulary
MERGED_ARM_A = 243
POOLED_ARM_A = 4
REFUSAL_TALLY = {"not_in_19": 2, "not_substitution": 1556, "no_single_nt_route": 21,
                 "unparsed_hgvs": 0, "ref_mismatch": 0, "insertion": 11,
                 "multi_position": 0}
#: arm-A cells at one of the 984 two-locus positions (fabG1 + inhA)
ARM_A_MULTI_BLOCK = 2
N_POOL_ROWS = 40


# ================================================================= synthetic ====
#
# Two loci, four codons each, no promoter block. `synA` runs forward from genome
# position 1000 and `synB` runs backward from it, so position 1000 -- and only
# position 1000 -- belongs to both, on opposite strands: the fabG1/inhA
# situation in miniature. H37Rv reads A there forward, so synB's own row reads T.

REF_A = "ATG" "AAA" "CCC" "GGT"          # Met Lys Pro Gly,  + strand
REF_B = "TTG" "TTT" "GTG" "GGG"          # Leu Phe Val Gly,  - strand
SHARED_POS = 1000
BASE_POS_A = 1000                         # genome position of column 0 of synA


def _geometry(name, ref, strand):
    """A `LocusGeometry` for a 12-column, 4-codon, promoter-less locus."""
    L = len(ref)
    n_cod = L // 3
    codon_cols = np.arange(L, dtype=np.int64).reshape(n_cod, 3)
    rb = np.frombuffer(ref.encode(), np.uint8)
    ref_res = tk._translate(rb[None, :], np.array([L]), np.zeros(n_cod, np.int64),
                            codon_cols)
    return tk.LocusGeometry(
        name=name, kind="protein", reg_len=0, total=L, kept=L,
        coord=(np.arange(L, dtype=np.float32) / 3.0),
        codon=np.repeat(np.arange(n_cod), 3).astype(np.int64),
        phase=np.tile(np.arange(3), n_cod).astype(np.int64),
        keep=np.ones(L, bool), codon_cols=codon_cols, ref_res=ref_res,
        window=(0, L), window_bases=L,
        note={"genome_anchored": True, "strand": strand})


def fake_axes():
    """Two loci sharing one genome position, on opposite strands."""
    ga, gb = _geometry("synA", REF_A, "+"), _geometry("synB", REF_B, "-")
    pmap = {}
    for col in range(len(REF_A)):                     # synA: + strand, 1000 + col
        pos = BASE_POS_A + col
        pmap.setdefault(pos, []).append(
            wc.Hit("synA", "dna", col, float(ga.coord[col]), "+",
                   int(ga.codon[col]), int(ga.phase[col])))
    for col in range(len(REF_B)):                     # synB: - strand, 1000 - col
        pos = SHARED_POS - col
        pmap.setdefault(pos, []).append(
            wc.Hit("synB", "dna", col, float(gb.coord[col]), "-",
                   int(gb.codon[col]), int(gb.phase[col])))
    pmap = {p: tuple(h) for p, h in pmap.items()}
    axes = ed.Axes(loci=["synA", "synB"], regulatory=[],
                   geom={"synA": ga, "synB": gb},
                   refs={"synA": {"dna": REF_A, "regulatory": None},
                         "synB": {"dna": REF_B, "regulatory": None}},
                   pmap=pmap,
                   pos_of={(h.locus, h.block, h.column): p
                           for p, hits in pmap.items() for h in hits},
                   genotype_dir="<synthetic>", regulatory_dir="<synthetic>")
    return axes


def fake_seqs(axes, seqs_by_locus, rows=None):
    """A `Seqs` built straight from strings, no FASTA."""
    n = len(next(iter(seqs_by_locus.values())))
    rows = np.arange(n) if rows is None else np.asarray(rows)
    blocks, width = {}, {}
    for locus in axes.loci:
        s = seqs_by_locus[locus]
        raw, up, lens = tk._char_matrix(list(s))
        occ = tk._occupied(up, lens, axes.refs[locus]["dna"])
        blocks[locus] = {"dna": ed.Block(raw=raw, up=up, lens=lens, occ=occ),
                         "regulatory": None}
        width[locus] = {"dna": raw.shape[1]}
    return ed.Seqs(rows=rows, blocks=blocks, width=width)


def clean_pool(axes, n=6):
    """n isolates that read H37Rv at every column of both loci."""
    return fake_seqs(axes, {"synA": [REF_A] * n, "synB": [REF_B] * n})


def baseline_of(axes, seqs):
    """The unedited tokenisation, in the `(n, L, ...)` shape a splice needs."""
    per = {l: ed.tokenise(axes, seqs, l) for l in axes.loci}
    return {f: np.stack([per[l][f] for l in axes.loci], 1) for f in ed.TOKEN_FIELDS}


# ---- the shared position -------------------------------------------------------
def test_a_a_write_lands_in_every_locus_the_position_maps_to():
    axes = fake_axes()
    hits = axes.pmap[SHARED_POS]
    assert {h.locus for h in hits} == {"synA", "synB"}, "the fixture is not shared"
    assert sum(1 for p in axes.pmap.values() if len(p) > 1) == 1
    assert axes.ref_base("synA", "dna", 0) == "A"
    assert axes.ref_base("synB", "dna", 0) == "T", "synB must read the complement"
    e = ed.edit_at(axes, SHARED_POS, "C", variant="shared", gene="synA")
    assert e.ok, e.refusal
    assert len(e.writes) == 2 and set(e.loci) == {"synA", "synB"}
    by = {w.locus: w for w in e.writes}
    assert by["synA"].base == "C", "the + strand block takes the forward base"
    assert by["synB"].base == "G", "the - strand block must take the complement"
    assert e.ref == "A" and e.alt == "C"
    # ATG -> CTG is Met -> Leu on synA; TTG -> GTG is Leu -> Val on synB, so both
    # blocks really change and both make a token
    assert by["synA"].consequence == "missense" and by["synB"].consequence == "missense"
    assert e.expected == {"synA": 1, "synB": 1}, e.expected


def test_a_b_one_block_writes_are_impossible_by_construction():
    """There is no API that writes one hit of a multi-hit position."""
    axes = fake_axes()
    e = ed.edit_at(axes, SHARED_POS, "C")
    assert {w.locus for w in e.writes} == set(e.loci) == {"synA", "synB"}
    seqs = clean_pool(axes)
    out = ed.edit_batch(axes, seqs, np.arange(3), e, baseline=None)
    assert set(out["tokens"]) == {"synA", "synB"}
    for locus in ("synA", "synB"):
        assert (out["added"][locus] == 1).all()


# ---- the synonymous no-op ------------------------------------------------------
def _syn_and_missense(axes, locus):
    """(synonymous write, missense write) at one codon of a locus."""
    g, ref = axes.geom[locus], axes.refs[locus]["dna"]
    syn = mis = None
    for codon in range(len(g.codon_cols)):
        for phase in range(3):
            col = int(g.codon_cols[codon][phase])
            pos = axes.pos_of[(locus, "dna", col)]
            if len(axes.pmap[pos]) != 1:
                continue
            own = axes.pmap[pos][0]
            for b in "ACGT":
                if b == ref[col]:
                    continue
                cons, makes = ed._consequence(g, ref, col, b)
                fwd = b if own.strand == "+" else ed._complement(b)
                e = ed.edit_at(axes, pos, fwd, variant=f"{locus}_{cons}_{codon}{phase}",
                               gene=locus)
                if cons == "synonymous" and syn is None:
                    assert not makes
                    syn = e
                elif cons == "missense" and mis is None:
                    mis = e
    return syn, mis


def test_b_a_synonymous_write_is_an_exact_no_op():
    """`tokenize_locus` drops `cons == SYN` BEFORE the 16-slot cap and counts
    `n_occ` after, so a synonymous change makes no token and does not even shift
    slot order: the spliced tensors must be byte-identical."""
    axes = fake_axes()
    seqs = clean_pool(axes)
    base = baseline_of(axes, seqs)
    rows = np.arange(len(seqs.rows))
    done = 0
    for locus in axes.loci:
        syn, mis = _syn_and_missense(axes, locus)
        assert syn is not None and mis is not None, locus
        assert syn.is_noop and sum(syn.expected.values()) == 0
        out = ed.edit_batch(axes, seqs, rows, syn, baseline=base)
        for f in ed.TOKEN_FIELDS:
            assert np.array_equal(out["batch"][f], base[f]), \
                f"{locus}: a synonymous edit moved {f}"
        assert (out["added"][locus] == 0).all()
        # the control: a missense write at the same locus must change something
        ctrl = ed.edit_batch(axes, seqs, rows, mis, baseline=base)
        assert not np.array_equal(ctrl["batch"]["feat"], base["feat"]), \
            f"{locus}: the missense control changed nothing -- the write never landed"
        assert (ctrl["added"][locus] == 1).all()
        done += 1
    assert done == 2


def test_b_c_writing_the_reference_base_back_is_bit_identical():
    """The splice path's identity element: write H37Rv's own base and the
    tensors must come back byte for byte, on a pool that already carries tokens.

    `edit_at` refuses this as `not_substitution`, so the write is built by hand
    at the `Write` level -- which is the point. It separates "the splice
    preserves what was there" from the synonymous no-op above, which could also
    pass if the write silently never landed: here the subset, the two character
    matrices, the occupancy recount and the re-tokenisation all run, on rows
    whose baseline is NOT empty, and the result must be unchanged. The missense
    control at the same column is what stops it passing vacuously.
    """
    axes = fake_axes()
    # a pool that is NOT all-H37Rv: half the isolates carry a missense at synA
    # col 9 (GGT -> AGT, Gly -> Ser), a single-locus position, so the baseline
    # has real tokens for the identity write to preserve
    var_a = REF_A[:9] + "A" + REF_A[10:]
    seqs = fake_seqs(axes, {"synA": [REF_A, var_a, REF_A, var_a, REF_A, var_a],
                            "synB": [REF_B] * 6})
    base = baseline_of(axes, seqs)
    rows = np.arange(len(seqs.rows))
    assert base["n_occ"][:, axes.index("synA")].sum() == 3, \
        "the fixture pool carries no tokens, so there is nothing to preserve"
    done = 0
    for locus in axes.loci:
        _syn, mis = _syn_and_missense(axes, locus)
        assert mis is not None and len(mis.writes) == 1, locus
        w = mis.writes[0]
        # the same column, H37Rv's own base: no token anywhere
        ident = ed.Edit(variant=f"{locus}_ref_back", gene=locus,
                        genome_position=mis.genome_position, ref=mis.ref,
                        alt=mis.ref,
                        writes=(ed.Write(locus=w.locus, block=w.block,
                                         column=w.column, base=w.ref, ref=w.ref,
                                         coord=w.coord, codon=w.codon,
                                         phase=w.phase,
                                         consequence="synonymous"),),
                        loci=(locus,), expected={locus: 0})
        out = ed.edit_batch(axes, seqs, rows, ident, baseline=base)
        for f in ed.TOKEN_FIELDS:
            assert np.array_equal(out["batch"][f], base[f]), \
                f"{locus}: writing the reference base back moved {f}"
        assert (out["added"][locus] == 0).all()
        # the control: the real alt at that very column must change something
        ctrl = ed.edit_batch(axes, seqs, rows, mis, baseline=base)
        assert not np.array_equal(ctrl["batch"]["feat"], base["feat"]), \
            f"{locus}: the missense control changed nothing -- the write never landed"
        assert (ctrl["added"][locus] == 1).all()
        done += 1
    assert done == 2


def test_b_b_a_synonymous_edit_is_never_usable_as_a_negative_control():
    """`codon_edits` cannot hand one back: it keeps only changes that make a
    token, which is what makes the 5,308 synonymous group-4/5 cells unusable.

    It filters on the consequence at the locus it was asked about. At a shared
    position the OTHER locus's write can still be synonymous and make no token
    of its own -- so the expectation is per locus, not per edit.
    """
    axes = fake_axes()
    mixed = 0
    for locus in axes.loci:
        for codon in range(len(axes.geom[locus].codon_cols)):
            for e in ed.codon_edits(axes, locus, codon):
                assert not e.is_noop
                own = [w for w in e.writes if w.locus == locus]
                assert own and all(w.consequence != "synonymous" for w in own)
                assert e.expected[locus] == 1
                mixed += sum(1 for l, n in e.expected.items() if n == 0)
    print(f"  {mixed} write(s) synonymous on the other locus of a shared position",
          flush=True)


# ---- the token count -----------------------------------------------------------
def test_c_the_token_count_rises_by_exactly_one_per_touched_locus():
    axes = fake_axes()
    seqs = clean_pool(axes, n=5)
    base = baseline_of(axes, seqs)
    rows = np.arange(5)
    n = 0
    for pos in sorted(axes.pmap):
        for b in "ACGT":
            e = ed.edit_at(axes, pos, b)
            if not e.ok or e.is_noop:
                continue
            out = ed.edit_batch(axes, seqs, rows, e, baseline=base)
            for locus in e.loci:
                want = e.expected[locus]
                assert (out["added"][locus] == want).all()
                got = out["batch"]["valid"][:, axes.index(locus)].sum(1)
                had = base["valid"][:, axes.index(locus)].sum(1)
                assert (got - had == want).all(), f"{locus} {pos} {b}"
            n += 1
    assert n > 10, f"only {n} editable positions in the fixture"


def test_c_b_a_silent_no_op_raises_instead_of_returning_a_number():
    """An edit whose expectation says 'one more token' but that does not make one
    must raise: that is the failure the assertion exists to catch."""
    axes = fake_axes()
    seqs = clean_pool(axes, n=3)
    base = baseline_of(axes, seqs)
    syn, _ = _syn_and_missense(axes, "synA")
    lied = ed.Edit(variant="lie", gene="synA", genome_position=syn.genome_position,
                   ref=syn.ref, alt=syn.alt, writes=syn.writes, loci=syn.loci,
                   expected={l: 1 for l in syn.loci})
    try:
        ed.edit_batch(axes, seqs, np.arange(3), lied, baseline=base)
    except AssertionError as exc:
        assert "token count" in str(exc)
    else:
        raise AssertionError("a no-op passed an expectation of one new token")


def test_c_c_the_cap_is_refused_rather_than_displaced():
    """At `n_occ == 16` a new token would displace an existing one, so those
    isolates are excluded instead -- and `eligible` counts them."""
    axes = fake_axes()
    seqs = clean_pool(axes, n=4)
    e = ed.edit_at(axes, BASE_POS_A + 4, "G")
    n_occ = np.zeros((4, 2), np.int32)
    n_occ[1, axes.index("synA")] = tk.MAX_VARIANTS
    keep, why = ed.eligible(axes, seqs, e, cached_n_occ=n_occ)
    assert why["over_cap"] == 1 and not keep[1] and keep[0]


# ---- raw and up ----------------------------------------------------------------
def test_d_both_raw_and_up_are_written():
    """`_NT_LUT` reads the RAW byte while occupancy and translation read the
    upper-cased one, so writing only one gives a self-inconsistent token."""
    axes = fake_axes()
    seqs = clean_pool(axes, n=2)
    e = ed.edit_at(axes, BASE_POS_A + 4, "G")
    out = ed.edit_batch(axes, seqs, np.arange(2), e)
    t = out["tokens"]["synA"]
    slot = int(np.flatnonzero(t["valid"][0])[0])
    ch = t["feat"][0, slot, SLOTS["dna"][0]:SLOTS["dna"][1]]
    assert ch.argmax() == 3 and ch.max() == 1.0, \
        "the nucleotide channel is not G -- `raw` was not written"
    assert t["feat"][0, slot, SLOTS["residue"][0] + tk.RESIDUES.index("R")] == 1.0, \
        "the residue is not Arg (AAA -> AGA) -- `up` was not written"
    # and the pool itself is untouched: an edit copies, never mutates
    assert (seqs.blocks["synA"]["dna"].up[0] ==
            np.frombuffer(REF_A.encode(), np.uint8)).all()


def test_d_b_a_lower_case_base_would_land_in_the_n_channel():
    """Why the rule is 'upper-case A C T G -' and not 'any base'."""
    axes = fake_axes()
    seqs = clean_pool(axes, n=1)
    raw, up = seqs.blocks["synA"]["dna"].raw, seqs.blocks["synA"]["dna"].up
    raw[0, 4], up[0, 4] = ord("g"), ord("G")
    seqs.blocks["synA"]["dna"].occ = tk._occupied(up, seqs.blocks["synA"]["dna"].lens,
                                                  REF_A)
    t = ed.tokenise(axes, seqs, "synA")
    slot = int(np.flatnonzero(t["valid"][0])[0])
    ch = t["feat"][0, slot, SLOTS["dna"][0]:SLOTS["dna"][1]]
    assert ch.argmax() == 5, "a lower-case raw byte must read as N"


# ---- row order -----------------------------------------------------------------
def test_e_rows_must_be_ascending():
    axes = fake_axes()
    seqs = clean_pool(axes, n=4)
    e = ed.edit_at(axes, BASE_POS_A + 4, "G")
    for bad in ([2, 1, 3], [1, 1, 2]):
        try:
            ed.edit_batch(axes, seqs, np.asarray(bad), e)
        except ValueError as exc:
            assert "ascending" in str(exc)
        else:
            raise AssertionError(f"{bad} was accepted as a row order")
    out = ed.edit_batch(axes, seqs, np.asarray([1, 3]), e)
    assert out["tokens"]["synA"]["n_occ"].shape == (2,)


def test_e_b_a_row_subset_is_padded_back_to_the_cohort_width():
    """`_char_matrix` sizes its width on the strings it is given, so a subset of
    short rows would shrink the column axis and shift every coordinate."""
    seqs = ["ACGT", "ACG", "AC"]
    raw, up, lens = ed.subset_matrix(seqs, [1, 2], 4)
    assert raw.shape == (2, 4) and up.shape == (2, 4)
    assert lens.tolist() == [3, 2]
    assert (raw[:, 3] == 0).all()
    try:
        ed.subset_matrix(seqs, [0], 3)
    except ValueError as exc:
        assert "wider" in str(exc)
    else:
        raise AssertionError("a subset wider than the cohort was accepted")


# ---- exclusions ----------------------------------------------------------------
def test_f_every_exclusion_is_counted():
    axes = fake_axes()
    # row 0 clean; row 1 already carries the alt; row 2 carries another base;
    # row 3 has the codon changed at another position
    a = list(REF_A)
    carry = "".join(a[:4] + ["G"] + a[5:])
    other = "".join(a[:4] + ["C"] + a[5:])
    dirty = "".join(a[:3] + ["T"] + a[4:])            # codon AAA -> TAA, phase 0
    seqs = fake_seqs(axes, {"synA": [REF_A, carry, other, dirty],
                            "synB": [REF_B] * 4})
    e = ed.edit_at(axes, BASE_POS_A + 4, "G")
    assert [w.locus for w in e.writes] == ["synA"], "position 1000 is the shared one"
    keep, why = ed.eligible(axes, seqs, e)
    assert why["already_carrying_variant"] == 1
    assert why["other_base_at_column"] == 1
    assert why["codon_not_reference"] == 1
    assert keep.tolist() == [True, False, False, False]
    assert set(ed.EXCLUSIONS) <= set(why)


def test_f_b_the_exclusions_are_what_makes_the_count_assertion_exact():
    """An isolate carrying another base at the written column changes a token
    instead of adding one, so `edit_batch` would raise if it were not excluded."""
    axes = fake_axes()
    other = "".join(list(REF_A)[:4] + ["C"] + list(REF_A)[5:])
    seqs = fake_seqs(axes, {"synA": [other], "synB": [REF_B]})
    base = baseline_of(axes, seqs)
    e = ed.edit_at(axes, BASE_POS_A + 4, "G")
    try:
        ed.edit_batch(axes, seqs, np.arange(1), e, baseline=base)
    except AssertionError as exc:
        assert "token count" in str(exc)
    else:
        raise AssertionError("writing over an existing variant was not caught")


# ---- refusals ------------------------------------------------------------------
def _row(**kw):
    base = dict(variant="x_p.Ala1Thr", gene="synA", drug="ISONIAZID", hgvs="p.Ala1Thr",
                consequence="missense_variant", effect="missense_variant", group=1,
                edition=wv.SECOND_EDITION, is_pooled=False, genome_position=SHARED_POS,
                ref="A", alt="G", alt_by_locus="", n_alt=1, loci="synA|synB",
                n_blocks=2, n_train=0, n_test=0, refusal_reason="", lineage_2_share=None,
                n_carriers=None)
    return SimpleNamespace(**{**base, **kw})


def test_g_the_cell_tables_refusals_map_onto_ours():
    axes = fake_axes()
    cases = {
        "outside_19_loci": ed.NOT_IN_19,
        "gene_not_at_position": ed.UNPARSED_HGVS,
        "off_reference_codon": ed.UNPARSED_HGVS,
        "ref_not_in_h37rv": ed.REF_MISMATCH,
        "no_single_nt_route": ed.NO_SINGLE_NT_ROUTE,
    }
    for reason, want in cases.items():
        e = ed.resolve(_row(refusal_reason=reason), axes)
        assert e.refusal == want, f"{reason} -> {e.refusal}"
    # "more than one base changes" splits on what the annotation calls it
    for reason in ("not_a_substitution", "block_wider_than_one_bp"):
        assert ed.resolve(_row(refusal_reason=reason,
                               consequence="frameshift"), axes).refusal \
            == ed.NOT_SUBSTITUTION
        assert ed.resolve(_row(refusal_reason=reason,
                               consequence="inframe_insertion"), axes).refusal \
            == ed.INSERTION
    # and the gates this module applies itself
    assert ed.resolve(_row(n_positions=3), axes).refusal == ed.MULTI_POSITION
    assert ed.resolve(_row(genome_position=10), axes).refusal == ed.NOT_IN_19
    assert ed.resolve(_row(alt=""), axes).refusal == ed.NOT_SUBSTITUTION
    assert ed.resolve(_row(ref="T"), axes).refusal == ed.REF_MISMATCH
    assert ed.resolve(_row(alt="A"), axes).refusal == ed.NOT_SUBSTITUTION
    tally = ed.refusal_tally([ed.resolve(_row(refusal_reason=r), axes)
                              for r in cases])
    assert set(tally) == set(ed.REFUSALS), "a refusal code is missing from the tally"
    assert sum(tally.values()) == len(cases)


def test_g_b_a_cell_table_built_on_other_geometry_raises():
    """The per-locus bases and the block count are re-derived and compared, so a
    table built against a different promoter list cannot be written blind."""
    axes = fake_axes()
    try:
        ed.resolve(_row(alt_by_locus="synA:G"), axes)
    except ValueError as exc:
        assert "cell table" in str(exc)
    else:
        raise AssertionError("a disagreeing alt_by_locus was accepted")
    try:
        ed.resolve(_row(n_blocks=1, alt_by_locus="synA:G|synB:C"), axes)
    except ValueError as exc:
        assert "block" in str(exc)
    else:
        raise AssertionError("a disagreeing block count was accepted")
    ok = ed.resolve(_row(alt_by_locus="synA:G|synB:C"), axes)
    assert ok.ok and ok.n_blocks == 2


# ---- the synthetic arms --------------------------------------------------------
def test_h_the_synthetic_arms_only_make_non_synonymous_edits():
    axes = fake_axes()
    stops = [e for c in range(4)
             for e in ed.codon_edits(axes, "synA", c, want=("nonsense",))]
    assert stops, "no single-base stop in the fixture"
    for e in stops:
        assert e.effect == "stop_gained"
        assert all(w.consequence in ("nonsense", "noncoding") for w in e.writes
                   if w.locus == "synA")
        assert sum(e.expected.values()) >= 1
    mis = [e for c in range(4)
           for e in ed.codon_edits(axes, "synA", c, want=("missense",))]
    assert mis and all(e.effect == "missense_variant" for e in mis)
    assert all(e.meta.get("synthetic") for e in stops + mis)
    # `forbid` is how arm D stays off catalogued positions
    forbidden = {e.genome_position for e in mis}
    assert not any(ed.codon_edits(axes, "synA", c, want=("missense",),
                                  forbid=forbidden) for c in range(4))


# ================================================================= real data ====
_CTX = {}


def _refuse_save(self, path):                                            # pragma: no cover
    raise AssertionError(f"this test must never write a token cache (tried {path})")


def real():
    """Axes + the cache's metadata + the cell table, built once."""
    if _CTX:
        return _CTX["v"]
    tk.TokenSet.save = _refuse_save
    t0 = time.time()
    path = Path(paths.LF_TOKEN_CACHE) / CACHE
    assert path.exists(), f"no {CACHE} in {paths.LF_TOKEN_CACHE}"
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        kept = z["kept"].copy()
    cfg = meta["config"]
    axes = ed.locus_axes(cfg["genotype_dir"], cfg["regulatory_dir"],
                         cfg["regulatory"], loci=cfg["loci"])
    cells = wc.load_cells(CELLS)
    print(f"  [real] geometry + cell table in {time.time() - t0:.0f} s", flush=True)
    _CTX["v"] = dict(axes=axes, cfg=cfg, kept=kept, cells=cells, path=path,
                     loci=meta["loci"])
    return _CTX["v"]


def test_r_a_the_geometry_is_the_caches_own():
    c = real()
    axes, cfg = c["axes"], c["cfg"]
    assert list(axes.loci) == list(cfg["loci"]) == c["loci"]
    assert axes.regulatory == cfg["regulatory"] and len(axes.regulatory) == 17
    # the trap: globbing the promoter directory gives fabG1 a 656-column window
    # the model never saw, and embB one too
    assert "fabG1" not in axes.regulatory and "embB" not in axes.regulatory
    for li, locus in enumerate(axes.loci):
        g = axes.geom[locus]
        assert g.kept == c["kept"][li], f"{locus}: kept {g.kept} != {c['kept'][li]}"
        assert g.note == cfg["frames"][locus], f"{locus}: frame note differs"
    assert axes.geom["fabG1"].reg_len == 0
    assert axes.geom["fabG1"].note["duplicate_columns"] == 0


def test_r_b_the_position_map_is_the_measured_multimap():
    c = real()
    pmap = c["axes"].pmap
    assert len(pmap) == 41854
    shared = [h for h in pmap.values() if len({x.locus for x in h}) > 1]
    assert len(shared) == 984
    pairs = {}
    for h in shared:
        key = tuple(sorted({x.locus for x in h}))
        pairs[key] = pairs.get(key, 0) + 1
    assert pairs[("fabG1", "inhA")] == 825, pairs


def test_r_c_the_whole_cell_table_resolves_to_the_measured_counts():
    c = real()
    axes, cells = c["axes"], c["cells"]
    edits = [ed.resolve(r, axes) for r in cells.itertuples(index=False)]
    assert len(edits) == len(cells) == 2368
    assert ed.refusal_tally(edits) == REFUSAL_TALLY
    assert sum(e.ok for e in edits) == int((cells.arm != "").sum()) == 778
    # every editable cell writes one base at every locus its position hits
    for e, row in zip(edits, cells.itertuples(index=False)):
        if not e.ok:
            continue
        assert len(e.writes) == int(row.n_blocks) >= 1
        assert {w.base for w in e.writes} <= set("ACGT")
        assert all(w.base != w.ref for w in e.writes)


def test_r_d_arm_a_is_243_cells_and_2_of_them_write_two_blocks():
    c = real()
    axes = c["axes"]
    m = wc.merged_arm_a(c["cells"], prefer=wv.SECOND_EDITION)
    assert len(m) == MERGED_ARM_A
    assert int(m.is_pooled.sum()) == POOLED_ARM_A
    # preferring the 2nd edition's named allele removes most of the back-solve
    # ambiguity: 29 of the 3rd edition's 86 arm-A cells have two routes
    assert int((m.n_alt > 1).sum()) == 5
    assert int((wc.merged_arm_a(c["cells"]).n_alt > 1).sum()) == 29
    edits = [ed.resolve(r, axes) for r in m.itertuples(index=False)]
    assert all(e.ok for e in edits)
    multi = [e for e in edits if e.n_blocks > 1]
    assert len(multi) == ARM_A_MULTI_BLOCK
    for e in multi:
        assert set(e.loci) == {"fabG1", "inhA"}
        blocks = {(w.locus, w.block) for w in e.writes}
        assert blocks == {("fabG1", "dna"), ("inhA", "regulatory")}, blocks
        assert e.expected == {"fabG1": 1, "inhA": 1}
    # The one arm-A cell whose write is synonymous is `katG_p.Met1?`, and the
    # reason is worth keeping: katG's start codon in our grid is **GTG**, which
    # is Val in the codon table, so the 2nd edition's G>C there turns GTG into
    # GTC -- Val to Val. `tokenize_locus` makes NO token for it, so the model
    # cannot see a start-codon loss at a non-ATG start codon at all. The cell is
    # also pooled (graded on "the start codon was hit"), so it is dropped by
    # default; kept, it is an exact no-op and the harness reports it as one
    # rather than scoring a zero.
    noop = [e for e in edits if e.is_noop]
    assert [e.variant for e in noop] == ["katG_p.Met1?"]
    assert all(e.meta["is_pooled"] for e in noop)
    g = axes.geom["katG"]
    assert "".join(ed.reference_codon(g, axes.refs["katG"]["dna"], 0)) == "GTG"
    kept = [e for e, r in zip(edits, m.itertuples(index=False)) if not r.is_pooled]
    assert len(kept) == MERGED_ARM_A - POOLED_ARM_A == 239
    assert not any(e.is_noop for e in kept)
    # the ambiguous cells keep their alternatives in the row
    for e in edits:
        if e.n_alt > 1:
            assert len(e.alts) == e.n_alt and e.alt in e.alts


def test_r_e_an_arm_a_cell_with_a_real_test_carrier_exists_per_the_record():
    c = real()
    m = wc.merged_arm_a(c["cells"], prefer=wv.SECOND_EDITION)
    assert int((m.n_test > 0).sum()) == 50, "the carrier check has nothing to check"
    by = m[m.n_test > 0].drug.value_counts().to_dict()
    assert by["PYRAZINAMIDE"] == 26 and by["RIFAMPICIN"] == 9
    # EMB and AMK are control-only: every editable group-1/2 SNV is in training
    assert "ETHAMBUTOL" not in set(m.drug) and "AMIKACIN" not in set(m.drug)
    # the lineage qualifier that must travel with "never seen in training"
    heavy = m[m.lineage_2_share > 0.8]
    assert len(heavy) == 54, len(heavy)


def test_r_f_a_real_pool_retokenises_to_the_cache_and_takes_a_real_edit():
    """The gate that says the splice is faithful, then one real arm-A edit."""
    c = real()
    axes = c["axes"]
    ts = tk.TokenSet.load(c["path"])
    try:
        assert ts.config == c["cfg"]
        # busy isolates first, so no locus compares all-zeros to all-zeros, then
        # a seeded spread
        want = list(np.argsort(-ts.n_occ.sum(1), kind="stable")[:10])
        rng = np.random.RandomState(0)
        rows = np.unique(np.concatenate([
            want, rng.choice(ts.n, N_POOL_ROWS - len(want), replace=False)]))
        rows = np.sort(rows)[:N_POOL_ROWS]
        t0 = time.time()
        seqs = ed.load_pool(axes, ts.isolate_ids, rows)
        cached = ed.cache_slice(ts, rows)
        counts = ed.verify_pool(axes, seqs, cached)
        print(f"  [real] {len(rows)} isolates x {len(axes.loci)} loci, "
              f"{sum(counts.values())} tokens identical, {time.time() - t0:.0f} s",
              flush=True)
        assert sum(counts.values()) > 0

        # a negative control: the gate must bite
        broken = ed.cache_slice(ts, rows)
        broken["feat"][0, 0, 0, 0] += 1.0
        try:
            ed.verify_pool(axes, seqs, broken)
        except ValueError as exc:
            assert "does not hold" in str(exc)
        else:
            raise AssertionError("verify_pool accepted a cache slice it should not")

        m = wc.merged_arm_a(c["cells"], prefer=wv.SECOND_EDITION)
        m = m[~m.is_pooled]
        done = 0
        for row in m.itertuples(index=False):
            e = ed.resolve(row, axes)
            keep, _why = ed.eligible(axes, seqs, e, cached_n_occ=cached["n_occ"])
            sel = np.flatnonzero(keep)
            if len(sel) < 3:
                continue
            out = ed.edit_batch(axes, seqs, sel, e, baseline={
                f: cached[f][sel] for f in ed.TOKEN_FIELDS})
            for locus in e.loci:
                li = axes.index(locus)
                assert (out["batch"]["valid"][:, li].sum(1)
                        - cached["valid"][sel][:, li].sum(1)
                        == e.expected[locus]).all(), f"{e.variant} {locus}"
                assert (out["batch"]["n_occ"][:, li]
                        - cached["n_occ"][sel][:, li] == e.expected[locus]).all()
            # every OTHER locus is untouched
            for li, locus in enumerate(axes.loci):
                if locus in e.loci:
                    continue
                for f in ed.TOKEN_FIELDS:
                    assert np.array_equal(out["batch"][f][:, li],
                                          cached[f][sel][:, li]), f"{locus} {f}"
            done += 1
            if done == 5:
                break
        assert done == 5, f"only {done} arm-A edits had 3 eligible isolates"
    finally:
        del ts


def test_s_the_harness_runs_end_to_end_on_cpu():
    """One drug, a 120-isolate smoke pool, every arm, on the CPU.

    Not a result -- `--smoke-pool` loads a subsample of TEST and says so in the
    JSON. What it checks is that every piece joins up on the real checkpoint:
    the model rebuilds from `state_dict` alone (the proximity buffer included,
    so no distance table is read), the cache slice scores the same as the
    trainer's own data object, the threshold comes off the validation rows, the
    arms resolve, the splice runs, and both output files are written with the
    columns the read-out expects.
    """
    from models.locusfusion import insilico as isc

    out = Path(paths.OUTPUTS) / "tmp" / "insilico_smoke"
    ckpt = Path(paths.LF_WEIGHTS_DIR) / "v5_fixed_match_L2" / "PYRAZINAMIDE" / "best.pt"
    assert ckpt.exists(), f"no checkpoint at {ckpt}"
    arms = "A,B,C,D,D2,N,F"
    rc = isc.main(["--run", "v5_fixed_match_L2", "--drugs", "PYRAZINAMIDE",
                   "--arms", arms, "--max-isolates", "8", "--max-cells", "3",
                   "--arm-n", "2", "--smoke-pool", "300", "--n-boot", "50",
                   "--cells", CELLS, "--device", "cpu", "--no-compress",
                   "--out", str(out)])
    assert rc == 0
    rec = json.loads((out / "PYRAZINAMIDE.json").read_text())
    assert rec["smoke_pool"] == 300 and rec["drug"] == "PYRAZINAMIDE"
    assert rec["token_cache_key"] == CACHE, rec["token_cache_key"]
    assert rec["fold"] in range(5), rec["fold"]
    assert 0.0 <= rec["threshold"]["threshold"] <= 1.0, rec["threshold"]
    assert rec["baseline_path_max_abs_dlogit"] < 1e-4, \
        "the spliced cache slice does not score like the trainer's own tensors"
    # the wiring test, on the real model: a synonymous write moves nothing
    assert rec["wiring_synonymous_noop"], "the synonymous no-op never ran"
    for w in rec["wiring_synonymous_noop"]:
        assert w["tensors_identical"] and w["max_abs_d_logit"] == 0.0, w
    assert set(rec["refusals"]) == set(arms.split(","))
    for arm, tally in rec["refusals"].items():
        assert set(tally) == set(ed.REFUSALS), arm
    # arm F is another drug's variant on this drug's checkpoint, so its novelty
    # has to be re-judged against THIS drug's training rows
    assert "n_seen_by_scoring_drug" in rec["arms"]["F"]
    assert rec["arms"]["C"]["n_candidates"] > 0
    import pandas as pd
    df = pd.read_csv(out / "PYRAZINAMIDE_edits.csv")
    need = {"New_ID", "variant", "gene", "group", "effect", "edition", "arm", "loci",
            "n_blocks", "genome_position", "alt", "n_train_carriers",
            "lineage_2_share", "n_occ_base", "p_s_base", "p_s_edit", "logit_base",
            "logit_edit", "call_base", "call_edit"}
    assert need <= set(df.columns), sorted(need - set(df.columns))
    assert len(df) and set(df.arm) <= set(arms.split(",")), set(df.arm)
    assert (df.n_occ_base < tk.MAX_VARIANTS).all(), "an over-cap isolate was edited"
    assert (df.call_base == "S").all(), "a baseline-resistant isolate was edited"
    assert (df.n_new_tokens >= 1).all(), "an edit added no token"
    # the CSV must survive a round trip: the quantity of interest is a DIFFERENCE
    # of logits, so a `float_format` that rounds them leaves an error larger than
    # some of the effects
    assert np.allclose(df.d_p_r, df.p_s_base - df.p_s_edit, atol=1e-12), \
        float(np.abs(df.d_p_r - (df.p_s_base - df.p_s_edit)).max())
    assert np.allclose(df.d_logit, df.logit_edit - df.logit_base, atol=1e-12), \
        float(np.abs(df.d_logit - (df.logit_edit - df.logit_base)).max())
    assert (df.p_s_base >= rec["threshold"]["threshold"]).all()
    # the carrier check must have RUN and be well formed. Whether it has content
    # here is luck: with 3 of PZA's 75 arm-A cells sampled and 300 of its TEST
    # isolates loaded, a cell's real carriers may all be outside the smoke pool.
    # `test_r_e` is what pins that the full run has 50 cells to check.
    assert set(rec["carrier_check"]) >= {"cells", "n_cells"}
    for c in rec["carrier_check"]["cells"]:
        assert c["n_carriers_test"] >= 1 and c["edited_n"] >= 1
    print(f"  arms { {a: s['n_cells'] for a, s in rec['summary']['by_arm'].items()} }, "
          f"{len(df)} rows, carrier cells {rec['carrier_check']['n_cells']}", flush=True)


def _run_standalone(only=()):
    """Every test, or only those whose name contains one of `only`.

    The synthetic half needs nothing but numpy, so `... test_insilico_edit.py a b
    c d e f g h` is a second-long check that is safe on a login node; the whole
    suite reads 1.1 GB of cache and belongs in a CPU job.
    """
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        if only and not any(name.startswith(f"test_{o}") for o in only):
            continue
        t0 = time.time()
        try:
            fn()
            print(f"ok    {name} ({time.time() - t0:.1f} s)", flush=True)
        except Exception as e:                                           # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
    print(f"{fails} failed")
    return fails


if __name__ == "__main__":
    raise SystemExit(_run_standalone(tuple(sys.argv[1:])))
