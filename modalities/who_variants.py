"""The WHO Catalogue of Mutations in M. tuberculosis complex as a model-ready
table: the 2026 3rd edition for the schema, the 2023 2nd edition for the content.

`who_catalogue.py` holds the 2nd edition's Tables 21/22 (which genes are
candidates, and where their promoters are) hand-transcribed from the PDF. This
module is the other half: the ~65k graded *variants* themselves, with the
confidence grade, the genomic position(s) and the alleles the in-silico mutation
experiment needs to write a variant into an isolate's sequence. The two are
independent -- nothing here reads or amends who_catalogue.py.

The source is a 40 MB xlsx whose graded sheet is 260 MB of XML. `abr_env` has no
openpyxl, so the sheet is streamed with `zipfile` + `iterparse` (same approach as
`modalities/gene_interaction/parse_gi.py`) and converted ONCE to a parquet
artifact (`paths.WHO_VARIANTS`); everything downstream reads that. The full build
is ~20 s and a few hundred MB on one core, so unlike parse_gi it is login-node
safe:

    python -m modalities.who_variants --build        # writes paths.WHO_VARIANTS
    python -m modalities.who_variants               # summarise what is there

The 2nd edition is a second *content source* behind the same columns. Its source
is the flat per-position CSV the Big-TB pipeline derived from the 2023 workbook
(`paths.WHO_CATALOGUE_2ND_CSV`): one row per (drug, variant, REF>ALT block), with
a 1-based NC_000962.3 `genome_index` and FORWARD-strand `ref_nt`/`alt_nt`. It is
normalised into exactly the columns above, so downstream code is edition-agnostic:

    python -m modalities.who_variants --build --edition 2023_2nd
    load_variants()                       # 3rd edition, unchanged
    load_variants(edition="2023_2nd")     # 2nd edition, same columns
    load_variants(edition="union")        # both, `edition` tells them apart

Why both. On the 3rd edition the editable novel group-1/2 arm is 86 cells; the
same pipeline on the 2nd edition gives 229. The 3rd edition folds most LOF-gene
stops into pooled `frameshift`/`LoF` entries that the 2nd edition graded one by
one, and the 3rd edition spells out no ref/alt for any of its 32,581 `p.` and
pooled rows, so realising one of those needs a codon back-solve. The 2nd edition
hands the alleles over explicitly and removes that whole class of bug.

Two things the 2nd edition does NOT have, and they are left null rather than
invented: the `effect` / `tier` / `stage` annotations, and the 24 `lineage_*`
counts (`absent_columns("2023_2nd")` names every one, and the build asserts they
really are all-null). `consequence` -- a class derived from the variant string
alone, in the 3rd edition's own `effect` vocabulary -- is filled on BOTH editions
so that a caller has one consequence column whichever edition it reads.

Two things about the 2nd edition's extra rows that are easy to get wrong:

**Its repeated rows are not alternative routes to one variant.** A (drug, variant)
pair can carry several rows, and the extra ones are longer REF>ALT blocks that
*contain* the variant and change other positions too -- `inhA_c.-777C>T` has three
(minimal `g.1673425 C>T`, plus `g.1673424 AC>GT` and `g.1673423 GAC>TAT`, which are
the fabG1 -16/-15 and -17/-15 double mutants), and `rpoB_p.Ser450Leu` has seven
(minimal `g.761155 C>T`, longest `g.761155 CGGCGCTGGGG>TGGGCCTTGGT`). Writing a
longer block into a sequence edits in a *different genotype* that merely shares an
annotation. The build therefore keeps the minimal representation per (drug,
variant) -- sorted by `len(ref_nt)`, then `len(alt_nt)`, then `genome_index` -- and
records how many it collapsed in `n_reps`.

**`<gene>_LoF` is a pooled whole-gene category**, 15 names over 46,074 rows
(10,871 of them for a drug we model). It is dropped, exactly as the 3rd edition's
`pooled_lof` rows must not be written into a sequence.

`ref`/`alt` stay GENE-strand on both editions, because that is what the HGVS string
says and what the aligned FASTAs store (a minus-strand locus's record is kept in
the gene's own 5'->3' direction). The 2nd edition's forward-strand alleles are kept
as well, in `ref_fwd`/`alt_fwd`, which are empty on the 3rd edition because it does
not publish them.

Things about this table that cost time if you learn them later:

**Rows are (drug, variant) pairs, not variants.** 64,710 rows carry 41,228
distinct variants; a variant appears once per drug it was graded against, with
its own grade each time. Any count has to say which unit it is in. `load_variants`
keeps the row grain and `variant_id` is the variant, so `drug` is what separates
duplicates.

**A variant can have several genomic positions, inline.** The `genomic position`
cell is semicolon-separated: a missense variant usually lists the bases of its
codon (katG p.Ser315Thr -> 2155167;2155168;2155166, in that order -- NOT sorted),
and the pooled categories list a position per event observed. `genome_positions`
is a tuple of ints in published order; `n_positions` is its length. 110 rows have
no position at all (`genomic position` = "NA"), including real point variants such
as atpE p.Asp28Ala, not only pooled rows.

**Join loci by position, never by gene name.** The 3rd edition still has no
`fabG1` gene: the `Gene_Coordinates` sheet says of inhA "Includes fabG1, which is
analysed on the nucleotide level", so fabG1's promoter variants are filed under
inhA with large negative offsets (fabG1 c.-15C>T is `inhA_c.-777C>T` at
g.1673425 = inhA's left end 1674202 minus 777). Two more genes are absorbed the
same way -- furA into katG and aftA into embC -- so three of our loci's
neighbours are invisible as gene names and visible as coordinates.

**The pooled categories are not point variants.** `<gene>_LoF` (106 rows),
`<gene>_p.Met1?` (44), `<gene>_deletion` (50), `<gene>_p.0?` (13) and the single
`RRDR` row each stand for a whole class of events across a gene or region. Their
positions are the observed events' coordinates, which for `ahpC_deletion` run tens
of kb from ahpC because the deletions that ablate it are large. They carry
`is_pooled = True` and a `pooled_*` `variant_type`; do not write one into a sequence.

One more row-level hazard for anything that realises a variant: 69 `p.` rows that
are NOT pooled still list 4-6 positions (e.g. `whiB7_p.Val3Ala` at
3568669;3568670;3568671;3568672), i.e. more bases than one codon has. A protein
row's position list is "every base the catalogue saw change for this amino-acid
call", not "this codon", so it cannot be assumed to be a codon triple.

Alleles. `ref`/`alt` are upper-case over `A C T G` with `-` for the absent side of
an indel, as the token builders expect. They are filled only where the catalogue
spells out nucleotides, i.e. the 32,129 `c.`/`n.` rows: the `p.` rows name an
amino-acid change and leave the codon realisation implicit, so ref/alt are empty
there and a caller that wants to realise one has to read the reference codon at
`genome_positions` itself. 151 of the nucleotide rows are long deletions the
catalogue writes without their bases (`eis_c.675_1098del`), so they carry
`alt = "-"` and an empty `ref`.
"""
import argparse
import re
import sys
import zipfile
from pathlib import Path
from xml.etree.ElementTree import fromstring, iterparse

import pandas as pd

from common import paths
from modalities.regulatory.modality import DRUG_NAME_TO_WHO

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

#: the sheet this module reads, and the row its column names sit on (1-based;
#: rows 1-4 hold a legend and the two merged "DATASET ALL"/"DATASET WHO" banners).
SHEET_NAME = "Graded_Mutation_List"
HEADER_ROW = 5

#: the two editions, and the pseudo-edition that stacks them. `edition` is a
#: column of every frame this module returns, so a union is self-describing.
THIRD_EDITION = "2026_3rd"
SECOND_EDITION = "2023_2nd"
EDITIONS = (THIRD_EDITION, SECOND_EDITION)
UNION = "union"

#: FINAL CONFIDENCE GRADING text -> confidence_group. The grades are an ordinal
#: 1-5 scale and the catalogue writes them as "<n>) <label>", so the number could
#: be sliced off the front -- it is spelled out instead so that a relabelled or
#: reordered grade in a future edition fails loudly here rather than silently
#: changing what group 2 means. `confidence_text` keeps the source string for audit.
GRADE_TEXT_TO_GROUP = {
    "1) Assoc w R": 1,
    "2) Assoc w R - Interim": 2,
    "3) Uncertain significance": 3,
    "4) Not assoc w R - Interim": 4,
    "5) Not assoc w R": 5,
}

#: groups that make a variant a resistance marker, and groups that make it a
#: graded non-marker. Group 3 ("uncertain significance") is deliberately in
#: neither: it is the catalogue's "no call", 69% of all rows, and treating it as
#: either arm would swamp the one it joined.
MARKER_GROUPS = (1, 2)
NONMARKER_GROUPS = (4, 5)

#: WHO abbreviation (the values of regulatory.modality.DRUG_NAME_TO_WHO) -> the
#: drug name(s) the catalogue's own `drug` column uses. The 3rd edition names
#: drugs in full and lists the two fluoroquinolones separately, so "FQ" -- the
#: 2nd edition's pooled fluoroquinolone row, and the only many-to-one entry in
#: DRUG_NAME_TO_WHO -- never appears in it. It is kept mapped so that a 2nd-edition
#: file still resolves, and because the fan-out has to go to BOTH project drugs.
WHO_ABBREV_TO_CATALOGUE = {
    "INH": ("Isoniazid",), "RIF": ("Rifampicin",), "EMB": ("Ethambutol",),
    "PZA": ("Pyrazinamide",), "STM": ("Streptomycin",), "KAN": ("Kanamycin",),
    "AMK": ("Amikacin",), "CAP": ("Capreomycin",), "ETO": ("Ethionamide",),
    "FQ": ("Levofloxacin", "Moxifloxacin", "FQ"),
}


def _catalogue_to_project():
    """Catalogue `drug` string -> the project drug names it supplies.

    Derived from DRUG_NAME_TO_WHO so the set of project drugs has exactly one
    definition in the repo. A catalogue name is matched to a project drug by
    name first (Levofloxacin -> LEVOFLOXACIN) and falls back to the abbreviation
    group, which is what makes a pooled "FQ" row fan out to both
    fluoroquinolones instead of being dropped or assigned to one of them.
    """
    by_abbrev = {}
    for project, abbrev in DRUG_NAME_TO_WHO.items():
        by_abbrev.setdefault(abbrev, []).append(project)
    out = {}
    for abbrev, projects in by_abbrev.items():
        for name in WHO_ABBREV_TO_CATALOGUE[abbrev]:
            exact = [p for p in projects if p == name.upper()]
            out.setdefault(name, []).extend(exact or projects)
    return {k: tuple(dict.fromkeys(v)) for k, v in out.items()}


#: catalogue drug name -> project drug names (empty tuple = not one of ours)
CATALOGUE_DRUG_TO_PROJECT = _catalogue_to_project()

#: columns taken from the sheet, by the header name on HEADER_ROW -> output name.
#: 44 of the sheet's 104 columns are kept (these 20 plus 24 lineage counts). The
#: 60 left behind are the two ALL/WHO statistics blocks -- SOLO counts,
#: Sens/Spec/PPV/OR and their confidence bounds, the setA-setE flags, and the
#: per-dataset Initial_ALL/Initial_WHO grades -- plus `drug_variant` (the drug and
#: variant pasted together) and the icon column that duplicates
#: `Changes vs 2nd Edition`. None of them says where a variant is or what it
#: changes; the grading columns already carry the catalogue's verdict on them.
COLUMNS = {
    "drug": "who_drug",
    "Gene": "gene",
    "variant": "variant_id",
    "stage": "stage",
    "tier": "tier",
    "effect": "effect",
    "genomic position": "_positions",
    "INITIAL CONFIDENCE GRADING": "initial_text",
    "FINAL CONFIDENCE GRADING": "confidence_text",
    "SUPPORTING DATASET": "supporting_dataset",
    "comment": "comment",
    "Changes vs 2nd Edition": "changes_vs_2nd_ed",
    "count": "count",
    "NoPheno_count": "nopheno_count",
    "RDen": "r_den",
    "SDen": "s_den",
    "anyPhenoDen": "anypheno_den",
    "UDen": "u_den",
    "totalDen": "total_den",
    "Frequency (count/totalDen)": "frequency",
}

#: kept verbatim as integer counts, one column per lineage, so a caller can ask
#: which lineages a variant was seen in. Discovered from the header, because the
#: set of lineages is the catalogue's to change.
LINEAGE_PREFIX = "lineage_"

#: output column order. Everything after `n_positions` is provenance and counts.
FIELDS = ("edition", "variant_id", "gene", "hgvs", "drug", "who_drug",
          "confidence_group", "confidence_text", "initial_text",
          "genome_positions", "n_positions", "ref", "alt",
          "ref_fwd", "alt_fwd", "n_reps",
          "variant_type", "consequence", "is_pooled", "effect", "tier", "stage",
          "supporting_dataset", "changes_vs_2nd_ed", "comment",
          "count", "nopheno_count", "r_den", "s_den", "anypheno_den",
          "u_den", "total_den", "frequency")

#: columns the 3rd edition fills that the 2nd edition's source file cannot, left
#: null there rather than guessed at. `absent_columns()` adds the 24 lineage
#: counts, which are discovered from the 3rd edition's own header.
ABSENT_IN_2ND = ("initial_text", "effect", "tier", "stage", "supporting_dataset",
                 "changes_vs_2nd_ed", "comment", "count", "nopheno_count",
                 "r_den", "s_den", "anypheno_den", "u_den", "total_den",
                 "frequency")

#: columns only the 2nd edition fills: the forward-strand alleles it publishes and
#: the number of REF>ALT blocks the minimal-representation rule collapsed.
ABSENT_IN_3RD = ("ref_fwd", "alt_fwd", "n_reps")

_NUMERIC = ("count", "nopheno_count", "r_den", "s_den", "anypheno_den",
            "u_den", "total_den", "frequency")

# --- variant notation -----------------------------------------------------------
# Nucleotide notation (c. coding, n. non-coding transcript) spells the bases out,
# so ref/alt come straight from the string. The forms that occur, all anchored:
#   c.1333C>T  c.-15C>T          substitution
#   c.191delG  c.522_532delGTTT  deletion, with the deleted bases
#   c.675_1098del  c.2007_*714del    deletion, bases not given (long, or past the stop)
#   c.33dupC  c.131_132dupTG    duplication
#   c.31_32insT                 insertion
#   c.305delCinsGA              deletion-insertion
# `*` in a coordinate means "past the stop codon" and is kept out of ref/alt.
_NT_SUB = re.compile(r"^[cn]\.-?\*?\d+([ACGT])>([ACGT])$")
_NT_DEL = re.compile(r"^[cn]\.-?\*?\d+(?:_-?\*?\d+)?del([ACGT]*)$")
_NT_DUP = re.compile(r"^[cn]\.-?\*?\d+(?:_-?\*?\d+)?dup([ACGT]*)$")
_NT_INS = re.compile(r"^[cn]\.-?\*?\d+(?:_-?\*?\d+)?ins([ACGT]+)$")
_NT_DELINS = re.compile(r"^[cn]\.-?\*?\d+(?:_-?\*?\d+)?del([ACGT]*)ins([ACGT]+)$")

#: pooled categories: one row standing for a class of events over a whole gene
#: or region, not a single variant. `p.0?` is HGVS for "no protein produced" and
#: `p.Met1?` for "the initiation codon is hit, consequence unknown"; both are
#: aggregates here, which is visible in their positions -- `katG_p.Met1?` lists 19
#: and `pncA_p.Met1?` 32, far more than a start codon has.
POOLED = {"LoF": "pooled_lof", "deletion": "pooled_deletion",
          "p.0?": "pooled_ablation", "p.Met1?": "pooled_start_lost",
          "RRDR": "pooled_rrdr"}


def parse_hgvs(hgvs):
    """(variant_type, ref, alt) for one HGVS string (gene prefix already removed).

    ref/alt are upper-case `A C T G` with `-` for the absent side of an indel,
    and empty where the catalogue does not spell the nucleotides out: every
    protein-level (`p.`) row, the pooled categories, and the handful of long
    deletions written without their bases (`c.675_1098del`). Raises on a notation
    this function does not recognise -- a silent "unknown" here would become a
    variant the experiment cannot write and nobody notices.

    `protein_fs` is a 2nd-edition-only type: it writes a frameshift at the protein
    level as `p.Ala102fs` (2,100 rows) where the 3rd edition always writes the
    nucleotide change. Without its own type those rows read as `protein_sub`, which
    would put 2,101 frameshifts into the substitution class.
    """
    if hgvs in POOLED:
        return POOLED[hgvs], "", ""
    if hgvs.startswith("p."):
        for op, kind in (("delins", "protein_delins"), ("del", "protein_del"),
                         ("dup", "protein_dup"), ("ins", "protein_ins"),
                         ("ext", "protein_ext"), ("fs", "protein_fs")):
            if op in hgvs:
                return kind, "", ""
        return "protein_sub", "", ""
    m = _NT_DELINS.match(hgvs)
    if m:
        return "delins", m.group(1) or "", m.group(2)
    m = _NT_SUB.match(hgvs)
    if m:
        return "snv", m.group(1), m.group(2)
    m = _NT_DEL.match(hgvs)
    if m:
        return "del", m.group(1) or "", "-"
    m = _NT_DUP.match(hgvs)
    if m:
        return "dup", "-", m.group(1) or ""
    m = _NT_INS.match(hgvs)
    if m:
        return "ins", "-", m.group(1)
    raise ValueError(f"unrecognised variant notation: {hgvs!r}")


# --- consequence, from the variant string alone ---------------------------------
# The 2nd edition has no `effect` column, so the class has to be read off the HGVS.
# The vocabulary is deliberately the 3rd edition's own `effect` vocabulary, which
# makes the derivation checkable: on the variants both editions grade, this
# function's answer and the 3rd edition's `effect` must agree. (They agree on
# 99.7% of 3rd-edition rows; the residue is `initiator_codon_variant` and
# `stop_retained_variant`, two classes that need the CDS length to tell apart from
# a plain coding `c.` row, plus ~200 indels whose span the catalogue writes without
# its bases. See modalities/tests/test_who_variants.py.)

#: three-letter residue names HGVS uses, `Ter` for a stop
_AA3 = ("Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile",
        "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val",
        "Ter")
AA3_TO_AA1 = dict(zip(_AA3, "ARNDCQEGHILKMFPSTWYV*"))

#: `p.Ser315Thr`, `p.Arg18*`, `p.Ter187Trpext*?` -> (from, number, to). A single
#: amino-acid substitution, which is the only protein notation that can be written
#: into a sequence by changing one codon.
_P_SUB = re.compile(r"^p\.(" + "|".join(_AA3) + r")(\d+)(" + "|".join(_AA3)
                    + r"|\*)(?:ext\*?\??)?$")
#: the leading coordinate of a nucleotide variant, sign kept
_NT_COORD = re.compile(r"^[cn]\.(-?)\*?(\d+)")

#: consequence classes, as the 3rd edition's `effect` column spells them
MISSENSE = "missense_variant"
SYNONYMOUS = "synonymous_variant"
STOP_GAINED = "stop_gained"
STOP_LOST = "stop_lost"
START_LOST = "start_lost"
INITIATOR = "initiator_codon_variant"
UPSTREAM = "upstream_gene_variant"
NONCODING = "non_coding_transcript_exon_variant"
FRAMESHIFT = "frameshift"
INFRAME_DEL = "inframe_deletion"
INFRAME_INS = "inframe_insertion"

#: `p.Gln432_Phe433delinsHis` -> the residues deleted and the ones put back, so a
#: protein delins can be called an insertion or a deletion by which side is longer
_P_DELINS = re.compile(r"^p\.(?:" + "|".join(_AA3) + r")(\d+)"
                       r"(?:_(?:" + "|".join(_AA3) + r")(\d+))?delins(.*)$")

#: pooled `variant_type` -> the 3rd edition's `effect` for it
_POOLED_EFFECT = {"pooled_lof": "LoF", "pooled_deletion": "feature_ablation",
                  "pooled_ablation": "transcript_ablation",
                  "pooled_start_lost": START_LOST, "pooled_rrdr": "RRDR"}

#: the substitution classes -- the ones a single nucleotide change can realise
SUBSTITUTION_CONSEQUENCES = (MISSENSE, SYNONYMOUS, STOP_GAINED, STOP_LOST,
                             INITIATOR, UPSTREAM, NONCODING)


def parse_protein_sub(hgvs):
    """`p.Ser315Thr` -> `("S", 315, "T")`; None if it is not a single-residue swap.

    `Ter`/`*` come back as `"*"`, so a nonsense call (`p.Arg18*`) and a stop-loss
    (`p.Ter187Trpext*?`) both parse: each replaces one residue with one other, and
    that is what a codon back-solve needs. A multi-residue del/ins/dup/delins does
    not parse, because no single nucleotide change produces it.
    """
    m = _P_SUB.match(hgvs)
    if not m:
        return None
    src, num, dst = m.group(1), int(m.group(2)), m.group(3)
    return AA3_TO_AA1.get(src, src), num, AA3_TO_AA1.get(dst, dst)


def classify_consequence(hgvs, variant_type=None):
    """A consequence class for one HGVS string, in the 3rd edition's `effect` words.

    The rules, in order:

    * a pooled category keeps the 3rd edition's own name for it (`LoF`,
      `feature_ablation`, `transcript_ablation`, `start_lost`, `RRDR`);
    * `p....fs` -> frameshift (2nd edition only; the 3rd never writes one);
    * `p.` naming or extending a stop (`ext`, or a `Ter`/`*` source) -> stop_lost,
      `p....?` -> start_lost, a target of `*`/`Ter` -> stop_gained, any other
      single-residue swap -> missense_variant, and a protein del/dup/ins/delins ->
      inframe_deletion or inframe_insertion by which side is longer;
    * a NEGATIVE leading coordinate -> upstream_gene_variant, `c.` and `n.` alike:
      rrs's own promoter variants are written `n.-78T>C` and are upstream, not
      exonic, so this test has to come before the `n.` one;
    * any other `n.` -> non_coding_transcript_exon_variant (rrs, rrl);
    * `c.` with a positive coordinate: a substitution within the start codon
      (coordinate <= 3) is initiator_codon_variant and any other substitution is
      synonymous_variant -- the catalogue names a coding change at the nucleotide
      level precisely when the protein does not change -- while an indel is
      frameshift unless its net length is a multiple of three.

    An indel the catalogue writes without its bases (`c.675_1098del`) has its span
    taken from the coordinates; one whose span crosses the stop (`c.2007_*714del`)
    cannot be measured that way and is called frameshift, which is what the 3rd
    edition calls both of ours.

    Two 3rd-edition classes are NOT reachable from the string and are knowingly
    returned as synonymous_variant: `stop_retained_variant` (a `c.` substitution in
    the terminal stop codon, 29 rows) needs the CDS length, and the 21 three-base
    `delins` rows the catalogue grades as synonymous need the codon translated.
    """
    vtype = variant_type or parse_hgvs(hgvs)[0]
    if vtype in _POOLED_EFFECT:
        return _POOLED_EFFECT[vtype]
    if hgvs.startswith("p."):
        if vtype == "protein_fs":
            return FRAMESHIFT
        if "ext" in hgvs or hgvs.startswith(("p.Ter", "p.*")):
            return STOP_LOST
        if hgvs.endswith("?"):
            return START_LOST
        sub = parse_protein_sub(hgvs)
        if sub is not None:
            src, _, dst = sub
            if dst == "*":
                return STOP_GAINED
            return SYNONYMOUS if src == dst else MISSENSE
        m = _P_DELINS.match(hgvs)
        if m:
            lost = 1 if m.group(2) is None else int(m.group(2)) - int(m.group(1)) + 1
            gained = len(re.findall("|".join(_AA3), m.group(3)))
            return INFRAME_INS if gained > lost else INFRAME_DEL
        if "ins" in hgvs or "dup" in hgvs:
            return INFRAME_INS
        return INFRAME_DEL
    m = _NT_COORD.match(hgvs)
    if m and m.group(1) == "-":
        # a negative coordinate is upstream whether the transcript codes or not:
        # rrs's own promoter variants are `n.-78T>C`, and the catalogue calls
        # those upstream_gene_variant, not non_coding_transcript_exon_variant
        return UPSTREAM
    if hgvs.startswith("n."):
        return NONCODING
    if vtype == "snv":
        return INITIATOR if m and int(m.group(2)) <= 3 else SYNONYMOUS
    net = _net_length(hgvs, vtype)
    if net is None or net % 3:
        return FRAMESHIFT
    return INFRAME_INS if net > 0 else INFRAME_DEL


def _net_length(hgvs, vtype):
    """Bases gained minus bases lost, or None when the string does not say.

    `del`/`dup`/`ins`/`delins` spell their bases out most of the time; when a
    deletion does not, its length comes from the coordinate pair, which works
    unless the span runs past the stop codon (`c.2007_*714del`).
    """
    _, ref, alt = parse_hgvs(hgvs)
    ref = "" if ref == "-" else ref
    alt = "" if alt == "-" else alt
    if vtype == "del" and not ref:
        m = re.match(r"^[cn]\.(-?)(\*?)(\d+)_(-?)(\*?)(\d+)del$", hgvs)
        if not m or m.group(2) or m.group(5):
            return None
        a = int(m.group(3)) * (-1 if m.group(1) else 1)
        b = int(m.group(6)) * (-1 if m.group(4) else 1)
        return -(abs(b - a) + 1)
    if vtype == "dup":
        return len(alt)
    return len(alt) - len(ref)


def split_variant(gene, variant_id):
    """`katG`, `katG_p.Ser315Thr` -> `p.Ser315Thr`.

    The catalogue prefixes every variant with its own gene name; the one row that
    does not (`RRDR`, the rifampicin-resistance-determining region, filed with
    gene `RRDR`) is passed through whole.
    """
    prefix = f"{gene}_"
    return variant_id[len(prefix):] if variant_id.startswith(prefix) else variant_id


def parse_positions(text):
    """`"2155167;2155168;2155166"` -> `(2155167, 2155168, 2155166)`; `"NA"` -> `()`.

    Published order is preserved -- a missense variant's codon bases come out of
    the catalogue in strand order, not ascending, and re-sorting them would
    quietly discard which base is the codon's first.
    """
    s = (text or "").strip()
    if not s or s.upper() in ("NA", "NAN", "NONE"):
        return ()
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        out.append(int(float(part)) if "." in part else int(part))
    return tuple(out)


# --- reading the xlsx -----------------------------------------------------------
# A minimal streaming reader, because abr_env has no openpyxl and a 260 MB sheet
# must not be materialised. `parse_gi.py` has a sibling copy hard-wired to its own
# sheet; this one resolves the sheet by name and handles inline strings, which the
# graded sheet uses for its merged header banners.

def _sheet_part(z, name):
    """Workbook-relative part path for the sheet called `name`."""
    book = fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target")
            for r in fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    for s in book.iter(NS + "sheet"):
        if s.get("name") == name:
            target = rels[s.get(RID)]
            return target if target.startswith("xl/") else "xl/" + target.lstrip("/")
    raise KeyError(f"no sheet named {name!r} in {z.filename}")


def _shared_strings(z):
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, el in iterparse(f):
            if el.tag == NS + "si":
                out.append("".join(t.text or "" for t in el.iter(NS + "t")))
                el.clear()
    return out


def _column_index(ref):
    """Cell reference -> 0-based column. `A1` -> 0, `AB7` -> 27."""
    i = 0
    for ch in ref:
        if not ch.isalpha():
            break
        i = i * 26 + (ord(ch.upper()) - 64)
    return i - 1


def _rows(z, part, strings):
    """Yield (row_number, list of cell strings positioned by column)."""
    with z.open(part) as f:
        for _, el in iterparse(f):
            if el.tag != NS + "row":
                continue
            vals = []
            for c in el.iter(NS + "c"):
                i = _column_index(c.get("r") or "A1")
                kind, v = c.get("t"), c.find(NS + "v")
                if kind == "inlineStr":
                    x = "".join(t.text or "" for t in c.iter(NS + "t"))
                elif v is None or v.text is None:
                    x = ""
                elif kind == "s":
                    x = strings[int(v.text)]
                else:
                    x = v.text
                while len(vals) <= i:
                    vals.append("")
                vals[i] = x
            yield int(el.get("r")), vals
            el.clear()


# --- build ----------------------------------------------------------------------

def build(xlsx=None, out=None, verbose=True):
    """Stream the graded sheet into the compact artifact and return the frame.

    One row per (project drug, variant). The only reshaping is the fluoroquinolone
    fan-out: a catalogue row for a drug serving two project drugs becomes one row
    each, so `drug` is always a single project drug name and a caller never has to
    know that an edition pooled them. The 3rd edition needs none, and the count of
    rows duplicated is printed so a future edition that does cannot slip past.
    Rows for drugs we do not model (bedaquiline, clofazimine, delamanid,
    linezolid, pretomanid, cycloserine) are kept once with `drug = ""`.
    """
    xlsx = Path(xlsx or paths.WHO_CATALOGUE_XLSX)
    out = Path(out or paths.WHO_VARIANTS)
    z = zipfile.ZipFile(xlsx)
    part = _sheet_part(z, SHEET_NAME)
    if verbose:
        print(f"[who] {xlsx}\n[who] {SHEET_NAME} -> {part}", flush=True)
    strings = _shared_strings(z)

    header, lineages, want = None, [], {}
    records, fanned, unmapped = [], 0, {}
    for rnum, vals in _rows(z, part, strings):
        if rnum < HEADER_ROW:
            continue
        if rnum == HEADER_ROW:
            header = vals
            missing = [h for h in COLUMNS if h not in header]
            if missing:
                raise SystemExit(f"columns absent from {SHEET_NAME}: {missing}")
            want = {header.index(h): name for h, name in COLUMNS.items()}
            lineages = [h for h in header if h.startswith(LINEAGE_PREFIX)]
            want.update({header.index(h): h for h in lineages})
            continue
        raw = {name: (vals[i] if i < len(vals) else "") for i, name in want.items()}
        gene = raw["gene"]
        hgvs = split_variant(gene, raw["variant_id"])
        vtype, ref, alt = parse_hgvs(hgvs)
        grade = raw["confidence_text"]
        if grade not in GRADE_TEXT_TO_GROUP:
            raise SystemExit(
                f"row {rnum}: FINAL CONFIDENCE GRADING {grade!r} is not one of "
                f"{sorted(GRADE_TEXT_TO_GROUP)} -- the grade scale has changed")
        positions = parse_positions(raw["_positions"])
        who_drug = raw["who_drug"]
        projects = CATALOGUE_DRUG_TO_PROJECT.get(who_drug, ())
        if not projects:
            unmapped[who_drug] = unmapped.get(who_drug, 0) + 1
        fanned += max(len(projects) - 1, 0)
        consequence = classify_consequence(hgvs, vtype)
        for project in projects or ("",):
            rec = {k: raw.get(k, "") for k in FIELDS if k in raw}
            rec.update(edition=THIRD_EDITION,
                       variant_id=raw["variant_id"], gene=gene, hgvs=hgvs,
                       drug=project, who_drug=who_drug,
                       confidence_group=GRADE_TEXT_TO_GROUP[grade],
                       genome_positions=positions, n_positions=len(positions),
                       ref=ref, alt=alt, ref_fwd="", alt_fwd="", n_reps=None,
                       variant_type=vtype, consequence=consequence,
                       is_pooled=vtype.startswith("pooled_"))
            rec.update({ln: raw[ln] for ln in lineages})
            records.append(rec)
        if verbose and len(records) % 20000 == 0:
            print(f"[who] {len(records):,} rows", flush=True)

    frame = pd.DataFrame.from_records(records,
                                      columns=list(FIELDS) + list(lineages))
    for col in _NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in lineages:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("Int64")
    frame["n_reps"] = pd.array([pd.NA] * len(frame), dtype="Int64")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    if verbose:
        mb = out.stat().st_size / 1e6
        print(f"[who] wrote {out} ({len(frame):,} rows x {frame.shape[1]} cols, "
              f"{mb:.1f} MB)", flush=True)
        print(f"[who] {frame.variant_id.nunique():,} distinct variants, "
              f"{frame.gene.nunique()} genes, {frame.who_drug.nunique()} "
              f"catalogue drugs", flush=True)
        print(f"[who] fluoroquinolone fan-out duplicated {fanned} rows", flush=True)
        if unmapped:
            print("[who] drugs we do not model, kept with drug = \"\": "
                  + ", ".join(f"{d} ({n:,})" for d, n in sorted(unmapped.items())),
                  flush=True)
    return frame


# --- build, 2nd edition ---------------------------------------------------------
# A flat CSV, so no streaming reader is needed; the work is all in the reshaping.
# Three operations, in this order, and each one is load-bearing:
#   1. drop `<gene>_LoF`, a pooled whole-gene category (46,074 rows, 15 names);
#   2. collapse each (catalogue drug, variant) to its MINIMAL REF>ALT block;
#   3. fan a pooled drug row out to the project drugs it serves (none needed here:
#      the 2023 file already lists Levofloxacin and Moxifloxacin separately).

#: the 2nd-edition CSV's columns, checked on read so a different export fails loudly
SECOND_COLUMNS = ("drug", "genome_index", "confidence", "gene", "variant",
                  "ref_nt", "alt_nt")

#: pooled whole-gene loss-of-function rows: `<gene>_LoF`
_LOF_SUFFIX = "_LoF"


def absent_columns(edition):
    """Columns the given edition leaves null, so a caller can tell "absent" from 0.

    The 24 `lineage_*` counts are read off the 3rd edition's artifact rather than
    listed, because which lineages the catalogue reports is the catalogue's to
    change. With no 3rd-edition artifact on disk the lineage columns are simply
    omitted from the answer.
    """
    if edition == SECOND_EDITION:
        named = ABSENT_IN_2ND
        try:
            lineages = tuple(c for c in load_variants().columns
                             if c.startswith(LINEAGE_PREFIX))
        except FileNotFoundError:
            lineages = ()
        return named + lineages
    if edition == THIRD_EDITION:
        return ABSENT_IN_3RD
    raise ValueError(f"{edition!r} is not one of {EDITIONS}")


def build_2nd(csv=None, out=None, verbose=True):
    """Normalise the 2nd-edition CSV into the 3rd edition's columns and return it.

    One row per (project drug, variant), carrying the MINIMAL REF>ALT block for
    that pair: the extra rows the file holds are longer blocks containing the
    variant, not alternative routes to it, so the shortest one is the only one that
    writes the annotated genotype and nothing else. `n_reps` records how many rows
    were collapsed, and the forward-strand alleles the file publishes are kept in
    `ref_fwd`/`alt_fwd` alongside the gene-strand `ref`/`alt` the HGVS string gives.
    """
    csv = Path(csv or paths.WHO_CATALOGUE_2ND_CSV)
    out = Path(out or paths.WHO_VARIANTS_2ND)
    raw = pd.read_csv(csv, dtype=str).fillna("")
    missing = [c for c in SECOND_COLUMNS if c not in raw.columns]
    if missing:
        raise SystemExit(f"columns absent from {csv}: {missing}")
    if verbose:
        print(f"[who2] {csv} ({len(raw):,} rows)", flush=True)

    bad = sorted(set(raw.confidence) - set(GRADE_TEXT_TO_GROUP))
    if bad:
        raise SystemExit(f"{csv}: confidence values not on the 1-5 scale: {bad}")

    lof = raw.variant.str.endswith(_LOF_SUFFIX)
    if verbose:
        names = sorted(set(raw.variant[lof]))
        print(f"[who2] dropping {int(lof.sum()):,} pooled {_LOF_SUFFIX} rows "
              f"({len(names)} genes: {', '.join(n[:-4] for n in names)})", flush=True)
    rows = raw[~lof].copy()

    rows["genome_index"] = rows.genome_index.astype(float).round().astype("int64")
    rows["_nref"] = rows.ref_nt.str.len()
    rows["_nalt"] = rows.alt_nt.str.len()
    rows = rows.sort_values(["drug", "variant", "_nref", "_nalt", "genome_index"],
                            kind="mergesort")
    n_reps = rows.groupby(["drug", "variant"], sort=False).size()
    minimal = rows.drop_duplicates(["drug", "variant"], keep="first").copy()
    minimal["n_reps"] = [int(n_reps[(d, v)])
                         for d, v in zip(minimal.drug, minimal.variant)]
    if verbose:
        snv = (minimal._nref == 1) & (minimal._nalt == 1)
        print(f"[who2] {len(minimal):,} (catalogue drug, variant) pairs after the "
              f"minimal-representation rule, collapsed from {len(rows):,} blocks; "
              f"{int(snv.sum()):,} ({snv.mean():.1%}) are 1 bp -> 1 bp "
              f"substitutions, {int((minimal._nref == 1).sum()):,} have a 1 bp REF",
              flush=True)

    records, fanned, unmapped = [], 0, {}
    for r in minimal.itertuples(index=False):
        gene, variant_id, who_drug = r.gene, r.variant, r.drug
        hgvs = split_variant(gene, variant_id)
        vtype, ref, alt = parse_hgvs(hgvs)
        projects = CATALOGUE_DRUG_TO_PROJECT.get(who_drug, ())
        if not projects:
            unmapped[who_drug] = unmapped.get(who_drug, 0) + 1
        fanned += max(len(projects) - 1, 0)
        rec = dict(edition=SECOND_EDITION, variant_id=variant_id, gene=gene,
                   hgvs=hgvs, who_drug=who_drug,
                   confidence_group=GRADE_TEXT_TO_GROUP[r.confidence],
                   confidence_text=r.confidence,
                   genome_positions=(int(r.genome_index),), n_positions=1,
                   ref=ref, alt=alt, ref_fwd=r.ref_nt, alt_fwd=r.alt_nt,
                   n_reps=int(r.n_reps), variant_type=vtype,
                   consequence=classify_consequence(hgvs, vtype),
                   is_pooled=vtype.startswith("pooled_"))
        for project in projects or ("",):
            records.append(dict(rec, drug=project))

    frame = pd.DataFrame.from_records(records, columns=list(FIELDS))
    for col in ABSENT_IN_2ND:
        frame[col] = pd.array([pd.NA] * len(frame),
                              dtype="Int64" if col in _NUMERIC else "object")
    for col in absent_columns(SECOND_EDITION):
        if col not in frame.columns:
            frame[col] = pd.array([pd.NA] * len(frame), dtype="Int64")
    frame["frequency"] = pd.array([pd.NA] * len(frame), dtype="Float64")
    frame["n_reps"] = frame.n_reps.astype("Int64")
    still = [c for c in absent_columns(SECOND_EDITION) if frame[c].notna().any()]
    if still:
        raise AssertionError(f"columns declared absent in {SECOND_EDITION} are "
                             f"filled: {still}")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    if verbose:
        mb = out.stat().st_size / 1e6
        print(f"[who2] wrote {out} ({len(frame):,} rows x {frame.shape[1]} cols, "
              f"{mb:.1f} MB)", flush=True)
        print(f"[who2] {frame.variant_id.nunique():,} distinct variants, "
              f"{frame.gene.nunique()} genes, {frame.who_drug.nunique()} "
              f"catalogue drugs", flush=True)
        print(f"[who2] fluoroquinolone fan-out duplicated {fanned} rows", flush=True)
        if unmapped:
            print("[who2] drugs we do not model, kept with drug = \"\": "
                  + ", ".join(f"{d} ({n:,})" for d, n in sorted(unmapped.items())),
                  flush=True)
    return frame


# --- load -----------------------------------------------------------------------

_CACHE = {}

#: edition -> (artifact path attribute, builder, what to run on a missing file)
_ARTIFACT = {
    THIRD_EDITION: ("WHO_VARIANTS", "--build",
                    "reads paths.WHO_CATALOGUE_XLSX, ~20 s"),
    SECOND_EDITION: ("WHO_VARIANTS_2ND", "--build --edition 2023_2nd",
                     "reads paths.WHO_CATALOGUE_2ND_CSV, ~15 s"),
}


def artifact_path(edition=THIRD_EDITION):
    """The parquet an edition is read from."""
    if edition not in _ARTIFACT:
        raise ValueError(f"{edition!r} is not one of {EDITIONS}")
    return Path(getattr(paths, _ARTIFACT[edition][0]))


def load_variants(path=None, edition=THIRD_EDITION):
    """The graded variant table, one row per (drug, variant). Cached per path.

    `edition` picks the content source -- `"2026_3rd"` (the default and the
    schema), `"2023_2nd"`, or `"union"` for both stacked, which is what an
    experiment that wants every graded variant either edition names should read.
    Both carry the same columns and an `edition` column that says which is which;
    `absent_columns(edition)` names the ones that edition leaves null.

    `genome_positions` comes back as tuples of ints: parquet stores a list column
    and pandas hands it back as numpy arrays, which do not compare or hash the way
    the rest of the code expects of a position set.
    """
    if edition == UNION:
        if path is not None:
            raise ValueError("load_variants(path=...) names one artifact; it "
                             "cannot be combined with edition='union'")
        frames = [load_variants(edition=e) for e in EDITIONS]
        return pd.concat(frames, ignore_index=True)
    key = str(path or artifact_path(edition))
    if key not in _CACHE:
        if not Path(key).exists():
            flag, how = _ARTIFACT[edition][1], _ARTIFACT[edition][2]
            raise FileNotFoundError(
                f"{key} not built yet -- run `python -m modalities.who_variants "
                f"{flag}` ({how})")
        frame = pd.read_parquet(key)
        frame["genome_positions"] = [tuple(int(p) for p in v)
                                     for v in frame["genome_positions"]]
        _CACHE[key] = frame
    return _CACHE[key].copy()


def for_drug(drug, groups=None, path=None, edition=THIRD_EDITION):
    """Rows graded against one project drug (a DRUG_NAME_TO_WHO key).

    `groups` filters on confidence_group, e.g. `MARKER_GROUPS`. Raises on a name
    that is not a project drug, so a typo or a WHO abbreviation cannot come back
    as an empty frame that looks like "this drug has no graded variants".
    """
    name = drug.upper()
    if name not in DRUG_NAME_TO_WHO:
        raise ValueError(f"{drug!r} is not a project drug name; choose from "
                         f"{sorted(DRUG_NAME_TO_WHO)}")
    frame = load_variants(path, edition)
    out = frame[frame.drug == name]
    if groups is not None:
        out = out[out.confidence_group.isin(list(groups))]
    return out.reset_index(drop=True)


def unmapped_drugs(path=None, edition=THIRD_EDITION):
    """Catalogue drugs this project does not model, with their row counts."""
    frame = load_variants(path, edition)
    rows = frame[frame.drug == ""]
    return rows.who_drug.value_counts().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true",
                    help="read the source and (re)write the artifact")
    ap.add_argument("--edition", default=THIRD_EDITION,
                    choices=list(EDITIONS) + [UNION],
                    help="which content source (default the 3rd edition; "
                         "'union' summarises both and cannot be built)")
    ap.add_argument("--source", "--xlsx", dest="source", default=None,
                    help="source workbook (3rd edition) or CSV (2nd edition)")
    ap.add_argument("--out", default=None, help="artifact path")
    args = ap.parse_args(argv)

    if args.build:
        if args.edition == UNION:
            raise SystemExit("--build takes one edition, not 'union'")
        builder = build if args.edition == THIRD_EDITION else build_2nd
        frame = builder(args.source, args.out)
    else:
        frame = load_variants(args.out, args.edition)
    print(f"{len(frame):,} (drug, variant) rows; "
          f"{frame.variant_id.nunique():,} variants; {frame.gene.nunique()} genes")
    print(frame.groupby("edition").size().to_string())
    print(frame.groupby("confidence_group").size().to_string())
    print(frame.variant_type.value_counts().to_string())
    um = frame[frame.drug == ""].who_drug.value_counts()
    if len(um):
        print("unmapped drugs:\n" + um.to_string())


if __name__ == "__main__":
    sys.exit(main())
