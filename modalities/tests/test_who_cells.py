"""Tests for modalities/who_cells.py: the position multimap and the cell table.

Three kinds of check.

**The geometry**, which is the part that would silently write the wrong base
somewhere. The position map is pinned to the column -- 41,854 genome positions
over the 19 loci, 984 of them in two loci at once, with the six locus pairs named
and counted -- and the 1-based/0-based offset between the catalogue's
`genome_index` and `cds.genome_span` is checked on three hand-worked landmarks.
The map is also checked against the token cache's own `kept` array, so a
tokenizer change that moves a column fails here rather than at the next read-out.

**The census of the cell table**, in both editions, down to the arm. These are
measured numbers, not targets to be adjusted: 86 editable novel cells on the 3rd
edition and 229 on the 2nd, 243 after de-duplicating across the two.

**The invariants an editor depends on**: every editable cell has one reference
base that really is H37Rv's base at that coordinate, one different alternative
base, a recorded base for every locus the position hits, and exactly one of
`arm` and `refusal_reason` set.

Needs both variant artifacts and `paths.WHO_CELLS` built, and reads the H37Rv
GenBank and one small array of the token cache. CPU, ~40 s, no pytest:

    python modalities/tests/test_who_cells.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modalities import cds, who_cells as wc, who_variants as wv       # noqa: E402

#: the position map, as measured on the 19 loci of the canonical LocusFusion run
POSITIONS = 41854
SHARED_POSITIONS = 984
LOCUS_PAIRS = {("fabG1", "inhA"): 825, ("ethA", "ethR"): 62,
               ("embA", "embC"): 31, ("gyrA", "gyrB"): 31,
               ("rpoB", "rpoC"): 31, ("embA", "embB"): 4}

#: the cell table, per edition: candidate rows, arm A, arm B, refusals
CANDIDATES = {wv.THIRD_EDITION: 1178, wv.SECOND_EDITION: 1190}
ARM_A = {wv.THIRD_EDITION: 86, wv.SECOND_EDITION: 229}
ARM_B = {wv.THIRD_EDITION: 123, wv.SECOND_EDITION: 340}
REFUSALS = {
    wv.THIRD_EDITION: {"not_a_substitution": 946, "no_single_nt_route": 21,
                       "outside_19_loci": 2},
    wv.SECOND_EDITION: {"block_wider_than_one_bp": 621},
}
ARM_A_CONSEQUENCE_3RD = {"missense_variant": 49, "stop_gained": 32,
                         "upstream_gene_variant": 3, "stop_lost": 1,
                         "non_coding_transcript_exon_variant": 1}
ARM_A_BY_DRUG_3RD = {"RIFAMPICIN": 26, "ETHIONAMIDE": 16, "PYRAZINAMIDE": 13,
                     "CAPREOMYCIN": 10, "LEVOFLOXACIN": 8, "ISONIAZID": 5,
                     "MOXIFLOXACIN": 5, "STREPTOMYCIN": 2, "KANAMYCIN": 1}
MERGED_ARM_A = 243
MERGED_SOURCE = {wv.SECOND_EDITION: 157, "both": 72, wv.THIRD_EDITION: 14}
#: arm-A cells whose catalogue carriers are >80% lineage 2, which our split holds
#: out -- for these, "never seen in training" is partly the split's doing
LINEAGE_2_HEAVY_3RD = 18

_STATE = {}


def pmap():
    if "pmap" not in _STATE:
        _STATE["geom"] = wc.locus_geometries()
        _STATE["pmap"] = wc.position_map(_STATE["geom"])
    return _STATE["pmap"]


def geometries():
    pmap()
    return _STATE["geom"]


def cells():
    if "cells" not in _STATE:
        _STATE["cells"] = wc.load_cells()
    return _STATE["cells"]


def genome():
    if "genome" not in _STATE:
        _STATE["genome"] = cds._genome()[0]
    return _STATE["genome"]


# ---- the position map ----------------------------------------------------------
def test_the_position_map_covers_the_measured_number_of_positions():
    assert len(pmap()) == POSITIONS


def test_the_position_map_is_a_multimap_over_the_named_locus_pairs():
    # an edit written to only one of two blocks makes a half-carrier, so every
    # locus a position hits has to be recorded -- and 984 positions hit two
    shared = {p: h for p, h in pmap().items() if len({x.locus for x in h}) > 1}
    assert len(shared) == SHARED_POSITIONS
    pairs = {}
    for hits in shared.values():
        key = tuple(sorted({h.locus for h in hits}))
        pairs[key] = pairs.get(key, 0) + 1
    assert pairs == LOCUS_PAIRS
    assert max(len({x.locus for x in h}) for h in pmap().values()) == 2


def test_a_catalogue_position_is_one_more_than_the_tokenizers():
    # cds.genome_span is 0-based half-open and the catalogue's genome_index is
    # 1-based; getting this wrong moves every edit one base along. fabG1 c.-15,
    # filed by the 3rd edition as inhA_c.-777C>T, is the landmark: at g.1673425
    # it is 5 codons before fabG1's start codon and inside inhA's promoter window.
    hits = {(h.locus, h.block): h for h in pmap()[1673425]}
    assert set(hits) == {("fabG1", "dna"), ("inhA", "regulatory")}
    assert hits[("fabG1", "dna")].coord == -5.0
    assert hits[("fabG1", "dna")].column == 85
    assert genome()[1673425 - 1] == "C"
    # and katG p.Ser315Thr's first published base is codon 315 (0-based 314) of a
    # minus-strand gene
    katg = pmap()[2155167]
    assert len(katg) == 1 and katg[0].locus == "katG"
    assert katg[0].strand == "-" and katg[0].codon == 314


def test_the_map_keeps_exactly_the_columns_the_token_cache_keeps():
    # the map is only as good as its agreement with the tokenizer: if a locus's
    # kept-column count differs, the coords this module looks tokens up by are
    # not the coords the cache was written with
    kept = np.load(wc.TOKEN_CACHE, allow_pickle=False)["kept"]
    geom = geometries()
    from models.locusfusion.tokenizer import LOCI_19
    assert list(geom) == list(LOCI_19)
    assert [int(k) for k in kept] == [geom[l][0].kept for l in LOCI_19]
    # and the map holds one entry per kept non-gap column, summed over the loci
    assert sum(len(h) for h in pmap().values()) == POSITIONS + SHARED_POSITIONS


def test_fabg1_is_reachable_only_by_position():
    # the 3rd edition absorbs fabG1 into inhA, so a gene-name join loses 825
    # positions of one of our own 19 loci
    third = wv.load_variants()
    assert "fabG1" not in set(third.gene)
    assert "fabG1" in geometries()
    fabg1 = {p for p, h in pmap().items() if any(x.locus == "fabG1" for x in h)}
    assert len(fabg1) == geometries()["fabG1"][0].kept


# ---- the 1673425 / 1673423 question --------------------------------------------
def test_fabg1_minus_15_is_at_1673425_and_1673423_is_a_different_base():
    # both coordinates appear in the 2nd edition for inhA_c.-777C>T, because it
    # records three REF>ALT blocks for it. Only the minimal one is the variant:
    # at 1673425 H37Rv reads C, which the call changes to T; 1673423 is the first
    # base of the 3 bp block GAC>TAT and H37Rv reads G there, so a C>T written at
    # 1673423 is the wrong base at the wrong position.
    assert genome()[1673425 - 1] == "C"
    assert genome()[1673423 - 1] == "G"
    assert genome()[1673423 - 1:1673423 + 2] == "GAC"
    second = wv.load_variants(edition=wv.SECOND_EDITION)
    row = second[(second.variant_id == "inhA_c.-777C>T")
                 & (second.drug == "ISONIAZID")].iloc[0]
    assert row.genome_positions == (1673425,)
    assert (row.ref_fwd, row.alt_fwd) == ("C", "T")
    # the 3rd edition agrees, and is self-consistent about why: inhA's left end
    # 1674202 minus 777, and fabG1's start codon 1673440 minus 15
    third = wv.load_variants()
    same = third[(third.variant_id == "inhA_c.-777C>T")
                 & (third.drug == "ISONIAZID")].iloc[0]
    assert same.genome_positions == (1673425,)
    assert 1674202 - 777 == 1673425 and 1673440 - 15 == 1673425
    assert genome()[1673440 - 1:1673440 + 2] == "GTG"   # fabG1's start codon


# ---- the cell table ------------------------------------------------------------
def test_one_row_per_drug_variant_and_edition():
    c = cells()
    assert c.duplicated(["drug", "variant", "edition"]).sum() == 0
    assert c.groupby("edition").size().to_dict() == CANDIDATES
    assert len(c) == sum(CANDIDATES.values())


def test_the_arms_and_the_refusals_partition_every_candidate():
    for edition, n in CANDIDATES.items():
        g = cells()[cells().edition == edition]
        assert int((g.arm == "A").sum()) == ARM_A[edition], edition
        assert int((g.arm == "B").sum()) == ARM_B[edition], edition
        refused = g[g.refusal_reason != ""]
        assert refused.refusal_reason.value_counts().to_dict() == \
            REFUSALS[edition], edition
        # exactly one of the two is set on every row
        assert ((g.arm != "") ^ (g.refusal_reason != "")).all(), edition
        assert ARM_A[edition] + ARM_B[edition] + len(refused) == n, edition
        assert set(refused.refusal_reason) <= set(wc.REFUSALS), edition


def test_every_refusal_reason_is_one_the_module_declares():
    assert set(REFUSALS[wv.THIRD_EDITION]) | set(REFUSALS[wv.SECOND_EDITION]) \
        <= set(wc.REFUSALS)


def test_the_third_edition_arm_a_breaks_down_as_measured():
    a = cells()[(cells().edition == wv.THIRD_EDITION) & (cells().arm == "A")]
    assert a.consequence.value_counts().to_dict() == ARM_A_CONSEQUENCE_3RD
    assert a.drug.value_counts().to_dict() == ARM_A_BY_DRUG_3RD
    # ethambutol and amikacin contribute nothing -- not for want of candidates:
    # every editable group-1/2 variant they have is already in the training data
    for drug in ("ETHAMBUTOL", "AMIKACIN"):
        assert drug not in ARM_A_BY_DRUG_3RD
        theirs = cells()[(cells().edition == wv.THIRD_EDITION)
                         & (cells().drug == drug)]
        assert len(theirs) > 0 and (theirs.arm == "B").all(), drug


def test_the_second_edition_contributes_more_cells_than_the_third():
    # the reason both editions are loaded: the 3rd pools most LOF-gene stops into
    # frameshift/LoF entries the 2nd graded one at a time, and spells out no
    # allele for a `p.` row
    assert ARM_A[wv.SECOND_EDITION] > 2 * ARM_A[wv.THIRD_EDITION]
    a = cells()[(cells().edition == wv.SECOND_EDITION) & (cells().arm == "A")]
    assert int((a.consequence == "stop_gained").sum()) == 109


def test_the_merged_arm_a_is_the_union_of_the_two_editions():
    merged = wc.merged_arm_a(cells())
    assert len(merged) == MERGED_ARM_A
    assert merged.source.value_counts().to_dict() == MERGED_SOURCE
    assert merged.duplicated(["drug", "variant"]).sum() == 0
    # the de-duplication is over variants, so the merged total is below the sum
    assert MERGED_ARM_A < ARM_A[wv.THIRD_EDITION] + ARM_A[wv.SECOND_EDITION]
    assert MERGED_SOURCE["both"] + MERGED_SOURCE[wv.THIRD_EDITION] == \
        ARM_A[wv.THIRD_EDITION]


def test_an_editable_cell_names_a_real_h37rv_base_and_a_different_one():
    editable = cells()[cells().arm != ""]
    for row in editable.itertuples(index=False):
        assert len(row.ref) == 1 and len(row.alt) == 1, row.variant
        assert row.ref == genome()[row.genome_position - 1], row.variant
        assert row.alt != row.ref, row.variant


def test_an_editable_cell_names_a_base_for_every_locus_the_position_hits():
    # the half-carrier hazard: `alt_by_locus` has to carry one base per block,
    # and on a minus-strand locus sharing a position with a plus-strand one the
    # two bases are complements
    editable = cells()[cells().arm != ""]
    for row in editable.itertuples(index=False):
        hits = pmap()[row.genome_position]
        assert row.n_blocks == len(hits), row.variant
        per_locus = row.alt_by_locus.split("|")
        assert len(per_locus) == len(hits), row.variant
        for entry, hit in zip(per_locus, hits):
            locus, base = entry.split(":")
            assert locus == hit.locus, (row.variant, entry)
            want = (row.alt if hit.strand == "+"
                    else row.alt.translate(wc.COMPLEMENT))
            assert base == want, (row.variant, entry, hit.strand)
    assert int((editable.n_blocks == 2).sum()) > 0


def test_a_refused_cell_carries_no_edit():
    refused = cells()[cells().refusal_reason != ""]
    assert (refused.alt == "").all()
    assert (refused.alt_by_locus == "").all()
    assert (refused.n_train == 0).all() and (refused.n_test == 0).all()


def test_novelty_is_what_arm_a_means():
    c = cells()
    editable = c[c.arm != ""]
    assert (editable.novel == (editable.arm == "A")).all()
    assert (editable[editable.arm == "A"].n_train == 0).all()
    assert (editable[editable.arm == "B"].n_train > 0).all()
    # the weaker readings are weaker: a cell novel at its position is novel at
    # its base too, never the other way round
    assert (editable[editable.novel_position].arm == "A").all()


def test_arm_a_cells_can_still_have_real_carriers_outside_training():
    # what the harness validates against: an arm-A cell with a real TEST carrier
    # can be checked against an isolate instead of only scored
    a = cells()[cells().arm == "A"]
    assert int((a.n_test > 0).sum()) == 64          # 15 (3rd) + 49 (2nd)
    assert (a[a.n_test > 0].n_all > 0).all()


def test_lineage_2_share_is_carried_and_flags_the_split_artefact():
    a = cells()[(cells().edition == wv.THIRD_EDITION) & (cells().arm == "A")]
    assert int((a.lineage_2_share > 0.8).sum()) == LINEAGE_2_HEAVY_3RD
    assert (a.lineage_2_share.dropna() <= 1.0).all()
    assert (a.lineage_2_share.dropna() >= 0.0).all()


def test_the_codon_back_solve_is_sometimes_ambiguous():
    # 29 of the 86 3rd-edition arm-A cells have TWO single-base routes to the
    # same residue, so "the" edit is not unique and n_alt has to be read
    a = cells()[(cells().edition == wv.THIRD_EDITION) & (cells().arm == "A")]
    assert a.n_alt.value_counts().to_dict() == {1: 57, 2: 29}
    # a nucleotide row always has exactly one
    nt = a[a.hgvs.str.startswith(("c.", "n."))]
    assert (nt.n_alt == 1).all()


def test_pooled_annotations_are_flagged_rather_than_hidden():
    # four 2nd-edition `<gene>_p.Met1?` rows are editable (their minimal block is
    # one base) but graded as a class, not as that base change
    a = cells()[cells().arm == "A"]
    pooled = a[a.is_pooled]
    assert len(pooled) == 4
    assert set(pooled.edition) == {wv.SECOND_EDITION}
    assert pooled.variant.str.endswith("_p.Met1?").all()


def _run_standalone():
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:                                      # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{fails} failed")
    return fails


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
