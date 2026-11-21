"""Tests for modalities/who_variants.py, against both real artifacts.

Two kinds of check. The pure ones (notation parsing, position splitting, the
drug map) need nothing on disk. The rest are *census* checks: they pin the
totals measured on the published Web Annex B down to the row, so that a rebuilt
artifact, a re-downloaded workbook or a 4th edition cannot change what the
catalogue says underneath us without a test going red. They are stated in both
units -- (drug, variant) rows and distinct variants -- because the table's row
count is 57% larger than its variant count and a number quoted in the wrong one
has already been a mistake worth making loudly.

The landmark variants at the bottom are hand-checked against the literature, not
against the file: katG S315T and rpoB S450L are the canonical INH and RIF
markers, rpsL K43R the canonical streptomycin one, and rrs 1401 the
aminoglycoside/capreomycin one. If one of those stops being group 1 for its drug,
the loader is reading the wrong column.

The 2nd-edition block at the bottom is the same idea for the other content
source, plus the two checks that make the 2nd edition usable at all: that its
minimal-representation rule picks the one-base block and not one of the longer
blocks that merely contain it, and that the consequence class this module derives
from the variant string agrees with the 3rd edition's own `effect` column on the
variants both editions grade.

Needs both artifacts built (`python -m modalities.who_variants --build` and
`--build --edition 2023_2nd`). Pure pandas, CPU, instant, runs without pytest like
the rest of the suite:

    python modalities/tests/test_who_variants.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modalities import who_variants as wv                           # noqa: E402
from modalities.regulatory.modality import DRUG_NAME_TO_WHO         # noqa: E402

#: the census, as measured on
#: WHO_TB_catalogue_3rd_ed_WebAnnexB.xlsx, sha256 2d3348e9...2861860.
ROWS = 64710
VARIANTS = 41228
GENES = 75                 # 74 real genes + the pooled `RRDR` pseudo-gene
CATALOGUE_DRUGS = 17
PROJECT_DRUGS = 11
MAPPED_ROWS = 57142        # rows for a drug we model
TIER = {"1": 28574, "2": 36136}
GROUPS = {1: 279, 2: 1718, 3: 44909, 4: 17323, 5: 481}
NOTATION = {"p.": 32424, "c.": 27242, "n.": 4887,
            "LoF": 106, "deletion": 50, "RRDR": 1}
POOLED = {"pooled_lof": 106, "pooled_deletion": 50, "pooled_start_lost": 44,
          "pooled_ablation": 13, "pooled_rrdr": 1}
NO_POSITION = 110
#: drugs the catalogue grades that this project does not model
UNMAPPED = {"Clofazimine": 2672, "Bedaquiline": 1836, "Delamanid": 1491,
            "Linezolid": 1169, "Pretomanid": 215, "Cycloserine": 185}

#: the 2nd edition's census, as measured on
#: WHO_resistance_variants_all_2023.csv, sha256 c2ce5b0f...2006eaa.
#: Its source has 203,802 rows; 46,074 pooled `<gene>_LoF` rows are dropped and
#: the remaining 157,728 REF>ALT blocks collapse to these pairs.
ROWS_2ND = 48021
VARIANTS_2ND = 30632       # 30,647 in the source, less the 15 `<gene>_LoF` names
GENES_2ND = 65
CATALOGUE_DRUGS_2ND = 15   # no Pretomanid, no Cycloserine, no pooled "FQ"
MAPPED_ROWS_2ND = 42811
GROUPS_2ND = {1: 246, 2: 1118, 3: 33794, 4: 12379, 5: 484}
SOURCE_ROWS_2ND = 203802
LOF_ROWS_2ND = 46074
LOF_GENES_2ND = 15
BLOCKS_2ND = 157728        # rows the minimal-representation rule collapsed
ONE_BP_PAIRS_2ND = 44416   # pairs whose minimal block is 1 bp -> 1 bp
UNMAPPED_2ND = {"Clofazimine": 1891, "Bedaquiline": 1458,
                "Delamanid": 934, "Linezolid": 927}
#: the one class of variant notation the 2nd edition uses and the 3rd does not
PROTEIN_FS_2ND = 2100

_FRAME = [None]
_FRAME_2ND = [None]


def frame():
    if _FRAME[0] is None:
        _FRAME[0] = wv.load_variants()
    return _FRAME[0]


def frame_2nd():
    if _FRAME_2ND[0] is None:
        _FRAME_2ND[0] = wv.load_variants(edition=wv.SECOND_EDITION)
    return _FRAME_2ND[0]


# ---- notation parsing (no artifact needed) -------------------------------------
def test_parse_hgvs_nucleotide_substitutions():
    assert wv.parse_hgvs("c.1333C>T") == ("snv", "C", "T")
    assert wv.parse_hgvs("c.-15C>T") == ("snv", "C", "T")       # promoter offset
    assert wv.parse_hgvs("n.1401A>G") == ("snv", "A", "G")      # rrs, non-coding


def test_parse_hgvs_indels_use_a_dash_for_the_absent_side():
    assert wv.parse_hgvs("c.191delG") == ("del", "G", "-")
    assert wv.parse_hgvs("c.522_532delGTTTGAGGCGA") == (
        "del", "GTTTGAGGCGA", "-")
    assert wv.parse_hgvs("c.33dupC") == ("dup", "-", "C")
    assert wv.parse_hgvs("c.131_132dupTG") == ("dup", "-", "TG")
    assert wv.parse_hgvs("c.31_32insT") == ("ins", "-", "T")
    assert wv.parse_hgvs("c.305delCinsGA") == ("delins", "C", "GA")
    # a long deletion written without its bases: the side is known to be absent,
    # the bases are not in the file
    assert wv.parse_hgvs("c.675_1098del") == ("del", "", "-")
    assert wv.parse_hgvs("c.2007_*714del") == ("del", "", "-")   # past the stop


def test_parse_hgvs_protein_rows_have_no_alleles():
    for hgvs in ("p.Ser315Thr", "p.Trp63*", "p.Leu209dup",
                 "p.Met638_Met641del", "p.Ter559Glnext*?"):
        kind, ref, alt = wv.parse_hgvs(hgvs)
        assert kind.startswith("protein_"), (hgvs, kind)
        assert (ref, alt) == ("", ""), (hgvs, ref, alt)


def test_parse_hgvs_flags_the_pooled_categories():
    for hgvs, kind in (("LoF", "pooled_lof"), ("deletion", "pooled_deletion"),
                       ("p.0?", "pooled_ablation"), ("RRDR", "pooled_rrdr"),
                       ("p.Met1?", "pooled_start_lost")):
        assert wv.parse_hgvs(hgvs) == (kind, "", "")


def test_parse_hgvs_raises_on_an_unknown_notation():
    for bad in ("g.1234A>T", "c.17Q>Z", "", "c.12delN"):
        try:
            wv.parse_hgvs(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} parsed instead of raising")


def test_split_variant_strips_the_gene_prefix_and_passes_rrdr_through():
    assert wv.split_variant("katG", "katG_p.Ser315Thr") == "p.Ser315Thr"
    assert wv.split_variant("rrs", "rrs_n.1401A>G") == "n.1401A>G"
    assert wv.split_variant("RRDR", "RRDR") == "RRDR"


def test_parse_positions_keeps_published_order():
    # katG is on the minus strand, so its codon comes out 2nd, 3rd, 1st base:
    # sorting would silently discard which base the codon starts at
    assert wv.parse_positions("2155167;2155168;2155166") == (
        2155167, 2155168, 2155166)
    assert wv.parse_positions("1673425") == (1673425,)
    assert wv.parse_positions("NA") == ()
    assert wv.parse_positions("") == ()
    assert wv.parse_positions(" 761154 ; 761155 ") == (761154, 761155)


# ---- the drug map --------------------------------------------------------------
def test_every_project_drug_is_reachable_from_the_catalogue():
    reached = {p for ps in wv.CATALOGUE_DRUG_TO_PROJECT.values() for p in ps}
    assert reached == set(DRUG_NAME_TO_WHO), reached ^ set(DRUG_NAME_TO_WHO)


def test_a_pooled_fq_row_fans_out_to_both_fluoroquinolones():
    # the 3rd edition lists them separately, so this entry is dead for this file
    # and live for a 2nd-edition one; either way it must not collapse to one drug
    assert wv.CATALOGUE_DRUG_TO_PROJECT["FQ"] == (
        "LEVOFLOXACIN", "MOXIFLOXACIN")
    assert wv.CATALOGUE_DRUG_TO_PROJECT["Levofloxacin"] == ("LEVOFLOXACIN",)
    assert wv.CATALOGUE_DRUG_TO_PROJECT["Moxifloxacin"] == ("MOXIFLOXACIN",)


def test_grade_groups_partition_marker_from_nonmarker():
    assert set(wv.GRADE_TEXT_TO_GROUP.values()) == {1, 2, 3, 4, 5}
    assert not set(wv.MARKER_GROUPS) & set(wv.NONMARKER_GROUPS)
    assert 3 not in set(wv.MARKER_GROUPS) | set(wv.NONMARKER_GROUPS)


# ---- the census ----------------------------------------------------------------
def test_row_and_variant_totals():
    f = frame()
    assert len(f) == ROWS
    assert f.variant_id.nunique() == VARIANTS
    assert f.gene.nunique() == GENES
    assert f.who_drug.nunique() == CATALOGUE_DRUGS


def test_a_row_is_one_catalogue_drug_times_one_variant():
    # the grain of the table: a variant recurs once per drug it was graded
    # against, so (who_drug, variant_id) is the key and variant_id alone is not
    f = frame()
    assert f.duplicated(["who_drug", "variant_id"]).sum() == 0
    assert f.duplicated(["variant_id"]).sum() == ROWS - VARIANTS
    mapped = f[f.drug != ""]
    assert mapped.duplicated(["drug", "variant_id"]).sum() == 0


def test_tier_and_stage_vocabularies():
    f = frame()
    assert f.tier.value_counts().to_dict() == TIER
    # 15 rows carry stage "NA" rather than a stage number -- not in the schema
    # as described, so it is pinned here rather than coerced away
    assert set(f.stage) == {"1", "2", "3", "4", "NA"}
    assert (f.stage == "NA").sum() == 15


def test_every_confidence_group_is_an_int_in_one_to_five():
    f = frame()
    assert f.confidence_group.dtype.kind in "iu"
    assert set(f.confidence_group) <= {1, 2, 3, 4, 5}
    assert f.groupby("confidence_group").size().to_dict() == GROUPS


def test_confidence_group_agrees_with_its_text_on_every_row():
    f = frame()
    want = f.confidence_text.map(wv.GRADE_TEXT_TO_GROUP)
    assert want.notna().all()
    assert (want.astype(int) == f.confidence_group).all()


def test_notation_census_by_prefix():
    f = frame()
    got = {k: 0 for k in NOTATION}
    for hgvs in f.hgvs:
        for key in NOTATION:
            if hgvs.startswith(key):
                got[key] += 1
                break
        else:
            raise AssertionError(f"no notation matched {hgvs!r}")
    assert got == NOTATION


def test_pooled_categories_are_flagged_not_treated_as_point_variants():
    f = frame()
    assert f[f.is_pooled].variant_type.value_counts().to_dict() == POOLED
    assert (f.variant_type.str.startswith("pooled_") == f.is_pooled).all()
    # and they carry no alleles, so nothing can write one into a sequence
    assert (f.loc[f.is_pooled, ["ref", "alt"]] == "").all().all()


# ---- positions -----------------------------------------------------------------
def test_genome_positions_are_tuples_of_ints():
    f = frame()
    assert all(isinstance(p, tuple) for p in f.genome_positions)
    flat = [p for row in f.genome_positions for p in row]
    assert all(isinstance(p, int) for p in flat)
    assert min(flat) > 0 and max(flat) < 4_411_533     # inside H37Rv
    assert len(flat) == int(f.n_positions.sum())


def test_rows_without_a_position_are_the_110_the_catalogue_leaves_na():
    f = frame()
    none = f[f.n_positions == 0]
    assert len(none) == NO_POSITION
    # not only pooled rows: three real point variants (atpE Asp28Ala/Gly/Val)
    # have no position either, which is why a position join must tolerate it
    assert none.variant_type.value_counts().to_dict() == {
        "pooled_lof": 106, "protein_sub": 3, "pooled_rrdr": 1}


def test_multi_position_rows_expand_to_every_nucleotide_realisation():
    f = frame()
    # a codon's three bases, in published (strand) order
    katg = f[(f.variant_id == "katG_p.Ser315Thr") & (f.drug == "ISONIAZID")]
    assert katg.genome_positions.iloc[0] == (2155167, 2155168, 2155166)
    assert katg.n_positions.iloc[0] == 3
    # two bases, because only two of rpoB codon 450's bases ever change
    rpob = f[(f.variant_id == "rpoB_p.Ser450Leu") & (f.drug == "RIFAMPICIN")]
    assert rpob.genome_positions.iloc[0] == (761154, 761155)
    # the widest row in the file: a pooled gene deletion, one position per
    # deletion event observed, NOT 837 positions of one variant
    fgd1 = f[(f.variant_id == "fgd1_deletion") & (f.who_drug == "Delamanid")]
    assert fgd1.n_positions.iloc[0] == 837
    assert fgd1.is_pooled.iloc[0]
    assert sorted(f.n_positions.value_counts().head(3).index) == [1, 2, 3]


def test_protein_rows_can_list_more_positions_than_a_codon():
    # a `p.` row's positions are every base the catalogue saw change for that
    # amino-acid call, not the codon: 69 non-pooled protein rows list 4-6 of
    # them, so code that realises a protein variant cannot assume a triple
    f = frame()
    wide = f[f.hgvs.str.startswith("p.") & ~f.is_pooled & (f.n_positions > 3)]
    assert len(wide) == 69
    assert set(wide.n_positions) == {4, 5, 6}
    row = f[(f.variant_id == "whiB7_p.Val3Ala") & (f.who_drug == "Amikacin")]
    assert row.genome_positions.iloc[0] == (3568670, 3568671, 3568672, 3568669)
    # and `p.Met1?` is an aggregate, not one start codon, which is why it is pooled
    katg = f[(f.variant_id == "katG_p.Met1?") & (f.drug == "ISONIAZID")].iloc[0]
    assert katg.variant_type == "pooled_start_lost" and katg.is_pooled
    assert katg.n_positions == 19


def test_a_multi_bp_indel_takes_one_position_not_one_per_base():
    f = frame()
    row = f[f.variant_id == "eis_c.522_532delGTTTGAGGCGA"].iloc[0]
    assert row.n_positions == 1 and row.genome_positions == (2714800,)
    assert (row.ref, row.alt) == ("GTTTGAGGCGA", "-")


# ---- alleles -------------------------------------------------------------------
def test_alleles_are_upper_case_acgt_or_a_dash():
    f = frame()
    alphabet = {"A", "C", "T", "G", "-"}
    assert {c for s in f.ref for c in s} <= alphabet
    assert {c for s in f.alt for c in s} <= alphabet


def test_alleles_are_filled_exactly_on_the_nucleotide_rows():
    f = frame()
    nt = f.hgvs.str.startswith(("c.", "n."))
    assert int(nt.sum()) == 32129
    assert (f.alt[nt] != "").all()                  # every nt row knows its alt
    assert (f.alt[~nt] == "").all()                 # no p. or pooled row does
    # the only nt rows with an empty ref are the long deletions the catalogue
    # writes without their bases
    missing_ref = f[nt & (f.ref == "")]
    assert len(missing_ref) == 151
    assert set(missing_ref.variant_type) == {"del"}


# ---- drug resolution -----------------------------------------------------------
def test_every_catalogue_drug_is_mapped_or_explicitly_unmapped():
    f = frame()
    mapped = f[f.drug != ""]
    assert len(mapped) == MAPPED_ROWS
    assert mapped.drug.nunique() == PROJECT_DRUGS
    assert set(mapped.drug) == set(DRUG_NAME_TO_WHO)
    assert wv.unmapped_drugs() == UNMAPPED
    assert len(mapped) + sum(UNMAPPED.values()) == ROWS


def test_for_drug_selects_one_drug_and_filters_on_group():
    f = frame()
    inh = wv.for_drug("isoniazid")
    assert set(inh.drug) == {"ISONIAZID"}
    assert len(inh) == (f.drug == "ISONIAZID").sum()
    markers = wv.for_drug("ISONIAZID", groups=wv.MARKER_GROUPS)
    assert set(markers.confidence_group) <= set(wv.MARKER_GROUPS)
    assert len(markers) < len(inh)


def test_for_drug_rejects_a_name_that_is_not_a_project_drug():
    for bad in ("INH", "Isoniazid_", "BEDAQUILINE"):
        try:
            wv.for_drug(bad)
        except ValueError:
            continue
        raise AssertionError(f"for_drug({bad!r}) returned instead of raising")


# ---- the fabG1 hazard ----------------------------------------------------------
def test_fabg1_is_not_a_gene_name_and_its_variants_are_filed_under_inha():
    # load-bearing for anything that joins the catalogue to our loci: the 3rd
    # edition, like the 2nd, has no fabG1 gene. fabG1 c.-15C>T is inhA_c.-777C>T
    # at g.1673425 (inhA's left end 1674202 minus 777), and inhA's
    # Gene_Coordinates row says "Includes fabG1". Join by position, not by name.
    f = frame()
    assert "fabG1" not in set(f.gene)
    assert not f.variant_id.str.startswith("fabG1").any()
    row = f[(f.variant_id == "inhA_c.-777C>T") & (f.drug == "ISONIAZID")].iloc[0]
    assert row.gene == "inhA"
    assert row.genome_positions == (1673425,)
    assert (row.ref, row.alt) == ("C", "T")
    assert row.confidence_group == 1
    # the same gene absorbs promoter variants hundreds of bases upstream of
    # inhA's own start, which is what makes a gene-name join lose them
    upstream = f[(f.gene == "inhA") & f.hgvs.str.match(r"c\.-[5-9]\d\d")]
    assert len(upstream) > 100


# ---- hand-checked landmarks ----------------------------------------------------
def test_landmark_markers_are_group_one_for_their_drug():
    f = frame()
    for variant, drug in (("katG_p.Ser315Thr", "ISONIAZID"),
                          ("rpoB_p.Ser450Leu", "RIFAMPICIN"),
                          ("rpsL_p.Lys43Arg", "STREPTOMYCIN"),
                          ("inhA_c.-777C>T", "ISONIAZID")):
        row = f[(f.variant_id == variant) & (f.drug == drug)]
        assert len(row) == 1, (variant, drug, len(row))
        assert row.confidence_group.iloc[0] == 1, (variant, drug)
        assert row.tier.iloc[0] == "1"


def test_rrs_1401_is_the_aminoglycoside_marker_at_one_genome_position():
    f = frame()
    rows = f[f.variant_id == "rrs_n.1401A>G"].set_index("drug")
    # one rrs transcript coordinate, one genome coordinate, four drugs
    assert set(rows.genome_positions) == {(1473246,)}
    for drug in ("AMIKACIN", "KANAMYCIN", "CAPREOMYCIN"):
        assert rows.loc[drug, "confidence_group"] == 1, drug
    # and it is NOT a streptomycin marker, which is the point of grading per drug
    assert rows.loc["STREPTOMYCIN", "confidence_group"] == 3


# ---- the 2nd edition: the same schema, different content -----------------------
def test_the_two_editions_carry_exactly_the_same_columns():
    # the whole point of normalising the 2nd edition: downstream code must not
    # have to know which one it is holding
    assert list(frame_2nd().columns) == list(frame().columns)
    assert set(frame().edition) == {wv.THIRD_EDITION}
    assert set(frame_2nd().edition) == {wv.SECOND_EDITION}


def test_second_edition_row_and_variant_totals():
    f = frame_2nd()
    assert len(f) == ROWS_2ND
    assert f.variant_id.nunique() == VARIANTS_2ND
    assert f.gene.nunique() == GENES_2ND
    assert f.who_drug.nunique() == CATALOGUE_DRUGS_2ND
    assert f.groupby("confidence_group").size().to_dict() == GROUPS_2ND
    mapped = f[f.drug != ""]
    assert len(mapped) == MAPPED_ROWS_2ND
    assert set(mapped.drug) == set(DRUG_NAME_TO_WHO)
    assert wv.unmapped_drugs(edition=wv.SECOND_EDITION) == UNMAPPED_2ND


def test_second_edition_is_one_row_per_drug_and_variant():
    f = frame_2nd()
    assert f.duplicated(["who_drug", "variant_id"]).sum() == 0
    assert (f.n_positions == 1).all()        # the minimal block, one position
    assert int(f.n_reps.sum()) == BLOCKS_2ND


def test_the_columns_the_second_edition_cannot_fill_are_null_not_zero():
    f, absent = frame_2nd(), wv.absent_columns(wv.SECOND_EDITION)
    # effect / tier / stage and the 24 lineage counts, named and all-null, so a
    # caller can tell "the catalogue says zero" from "this edition never said"
    for col in ("effect", "tier", "stage", "count", "lineage_2"):
        assert col in absent, col
        assert f[col].isna().all(), col
    assert len([c for c in absent if c.startswith(wv.LINEAGE_PREFIX)]) == 24
    # and the reverse: the forward-strand alleles only the 2nd edition publishes
    assert wv.absent_columns(wv.THIRD_EDITION) == ("ref_fwd", "alt_fwd", "n_reps")
    assert (frame().ref_fwd == "").all() and frame().n_reps.isna().all()


def test_the_pooled_whole_gene_lof_category_is_dropped():
    # 15 names over 46,074 source rows, standing for every loss-of-function
    # event in a gene -- the 2nd edition's equivalent of `pooled_lof`
    f = frame_2nd()
    assert not f.variant_id.str.endswith("_LoF").any()
    assert not f.gene.str.endswith("_LoF").any()
    # the 15 dropped names are the whole difference between the source's 30,647
    # distinct variants and this artifact's
    assert f.variant_id.nunique() + LOF_GENES_2ND == 30647


def test_the_minimal_representation_is_the_one_base_block():
    # the hazard this rule exists for: `inhA_c.-777C>T` has three blocks in the
    # source and two of them are DOUBLE mutants that merely contain it
    # (g.1673423 GAC>TAT is fabG1 -17 plus -15, g.1673424 AC>GT is -16 plus -15)
    f = frame_2nd()
    row = f[(f.variant_id == "inhA_c.-777C>T") & (f.drug == "ISONIAZID")].iloc[0]
    assert row.genome_positions == (1673425,)
    assert (row.ref_fwd, row.alt_fwd) == ("C", "T")
    assert row.n_reps == 3
    # and the 7-block rifampicin landmark, whose longest block is 11 bp wide
    rpob = f[(f.variant_id == "rpoB_p.Ser450Leu")
             & (f.drug == "RIFAMPICIN")].iloc[0]
    assert rpob.genome_positions == (761155,)
    assert (rpob.ref_fwd, rpob.alt_fwd) == ("C", "T")
    assert rpob.n_reps == 7


def test_most_but_not_all_minimal_blocks_are_single_substitutions():
    # quoted in both units because they differ: 44,416 pairs are 1 bp -> 1 bp,
    # while 46,473 merely have a 1 bp REF (the rest of those gain bases)
    f = frame_2nd()
    one = (f.ref_fwd.str.len() == 1) & (f.alt_fwd.str.len() == 1)
    assert int(one.sum()) == ONE_BP_PAIRS_2ND
    assert int((f.ref_fwd.str.len() == 1).sum()) > ONE_BP_PAIRS_2ND


def test_second_edition_alleles_are_forward_strand_and_hgvs_alleles_are_not():
    # ref/alt stay gene-strand on both editions (that is what the HGVS says and
    # what the aligned FASTAs store); ref_fwd/alt_fwd are the genome's own strand,
    # and on a minus-strand gene the two are complements -- 9,379 of the 20,861
    # nucleotide substitutions, which is why neither can be assumed for the other
    f = frame_2nd()
    nt = f[f.variant_type == "snv"]
    comp = str.maketrans("ACGT", "TGCA")
    same = int((nt.ref == nt.ref_fwd).sum())
    flipped = int((nt.ref.str.translate(comp) == nt.ref_fwd).sum())
    assert same + flipped == len(nt), (same, flipped, len(nt))
    assert same > 0 and flipped > 0
    # katG is on the minus strand, so its forward REF is the complement
    katg = f[(f.variant_id == "katG_p.Ser315Thr") & (f.drug == "ISONIAZID")].iloc[0]
    assert katg.genome_positions == (2155168,)
    assert (katg.ref_fwd, katg.alt_fwd) == ("C", "G")


def test_the_second_edition_writes_frameshifts_at_the_protein_level():
    # `p.Ala102fs`, a notation the 3rd edition never uses. Without its own
    # variant_type these 2,100 rows read as protein substitutions, which would put
    # frameshifts into the class of things a single base change can realise.
    assert wv.parse_hgvs("p.Ala102fs") == ("protein_fs", "", "")
    assert wv.classify_consequence("p.Ala102fs") == wv.FRAMESHIFT
    f2, f3 = frame_2nd(), frame()
    assert int((f2.variant_type == "protein_fs").sum()) == PROTEIN_FS_2ND
    assert not (f3.variant_type == "protein_fs").any()


def test_the_union_stacks_both_editions_and_says_which_is_which():
    u = wv.load_variants(edition=wv.UNION)
    assert len(u) == ROWS + ROWS_2ND
    assert u.groupby("edition").size().to_dict() == {
        wv.SECOND_EDITION: ROWS_2ND, wv.THIRD_EDITION: ROWS}
    assert list(u.columns) == list(frame().columns)


def test_load_variants_rejects_an_edition_it_does_not_have():
    for bad in ("2021_1st", "3rd", ""):
        try:
            wv.load_variants(edition=bad)
        except ValueError:
            continue
        raise AssertionError(f"load_variants(edition={bad!r}) did not raise")


# ---- the consequence classifier, checked against the 3rd edition's own effect --
def test_consequence_follows_the_stated_rules():
    cases = {"p.Ser315Thr": wv.MISSENSE, "p.Arg18*": wv.STOP_GAINED,
             "p.Trp63Ter": wv.STOP_GAINED, "p.Ter187Trpext*?": wv.STOP_LOST,
             "p.Met1?": wv.START_LOST, "p.Ala102fs": wv.FRAMESHIFT,
             "c.-15C>T": wv.UPSTREAM, "c.1333C>T": wv.SYNONYMOUS,
             "c.1A>G": wv.INITIATOR, "n.1401A>G": wv.NONCODING,
             "n.-78T>C": wv.UPSTREAM, "c.191delG": wv.FRAMESHIFT,
             "c.675_1098del": wv.FRAMESHIFT, "p.Asn438del": wv.INFRAME_DEL,
             "p.Phe433dup": wv.INFRAME_INS,
             "p.Leu430_Ser431insArg": wv.INFRAME_INS,
             "p.Gln432_Phe433delinsHis": wv.INFRAME_DEL,
             "p.Ala348delinsProSer": wv.INFRAME_INS,
             "LoF": "LoF", "deletion": "feature_ablation"}
    for hgvs, want in cases.items():
        got = wv.classify_consequence(hgvs)
        assert got == want, (hgvs, got, want)


def test_consequence_agrees_with_the_published_effect_column():
    # the evidence that the derivation is right, because the 2nd edition has no
    # effect column to check it against: on the 3rd edition it reproduces the
    # published class on 64,659 of 64,710 rows
    f = frame()
    agree = int((f.consequence == f.effect).sum())
    assert agree == 64659, agree
    # and every disagreement is one of the three known, documented kinds
    mismatch = f[f.consequence != f.effect]
    assert mismatch.groupby(["effect", "consequence"]).size().to_dict() == {
        ("stop_retained_variant", wv.SYNONYMOUS): 29,     # needs the CDS length
        ("synonymous_variant", wv.INFRAME_DEL): 21,       # a 3 bp synonymous delins
        ("stop_gained", wv.INFRAME_DEL): 1}               # p.TrpLeu266*, malformed


def test_consequence_agrees_across_the_two_editions_on_shared_variants():
    # the real cross-check: the 2nd edition's derived class against the 3rd
    # edition's published one, on the (drug, variant) pairs both grade
    f2, f3 = frame_2nd(), frame()
    key = f3[["variant_id", "drug", "effect"]].drop_duplicates(
        ["variant_id", "drug"])
    both = f2[f2.drug != ""].merge(key, on=["variant_id", "drug"],
                                   suffixes=("", "_3rd"))
    assert len(both) > 39000, len(both)
    agree = (both.consequence == both.effect_3rd).mean()
    assert agree > 0.995, agree
    # the disagreements are the same three classes, not a different failure
    kinds = set(both[both.consequence != both.effect_3rd].effect_3rd)
    assert kinds <= {"stop_retained_variant", "synonymous_variant", "stop_gained"}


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
