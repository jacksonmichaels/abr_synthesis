"""Drugs added as HELD-OUT test drugs from `master_resistance_table_updated.csv`.

The updated phenotype table carries 15 drugs beyond the 11 modelled ones. Only
those with at least 100 labelled isolates in the lineage-2 TEST split are taken
(the user's cut), which is these six:

    drug                      test n   R    S
    OFLOXACIN                  1387  389  998
    PROTHIONAMIDE               400  140  260
    PARA-AMINOSALICYLIC_ACID    307   31  276
    CYCLOSERINE                 240   68  172
    AMOXICILLIN                 149   10  139
    RIFABUTIN                   124   68   56

The nine dropped ones are not a judgement about the drugs: bedaquiline has
**zero** resistant isolates in the held-out lineage, and linezolid, delamanid
and clofazimine have one or two, so no AUC exists for them at any sample size.

Every field here is prior knowledge, exactly as `features.py` requires of a
held-out drug: nothing reads a genotype or a phenotype.

  * target genes come from the repo's transcribed WHO 2023 Table 21
    (`modalities.who_catalogue`), never from memory. Ofloxacin and
    ciprofloxacin take the FQ row, rifabutin the RIF row, prothionamide the ETO
    row -- same target genes as the already-modelled member of each class.
  * PAS, cycloserine and amoxicillin are NOT in Table 21. Their targets
    (thyA/folC/ribD, alr/ddlA/cycA, blaC/ldt*) lie outside the 19 loci, so an
    empty gene list is the honest encoding, not a gap. By the amikacin finding
    in HANDOFF.md s3 they can only ever be scored through co-resistance.
  * chemistry is PubChem PUG REST, retrieved 2026-11-19, same six descriptors
    and same parent/free-base convention as the eleven in `features.py`.

**Ofloxacin and levofloxacin collide exactly.** Levofloxacin is the
S-enantiomer of ofloxacin, so PubChem returns identical descriptors
(361.4/-0.4/73.3/1/8/2) and WHO gives them the same genes and class. Their drug
vectors are therefore identical and DrugFusion must score them identically.
That is a feature of the test, not a bug: levofloxacin has 343 labels against
ofloxacin's 5,841, so the shared vector is read out on far more test isolates.
`features.build()` already audits collisions; expect this pair to appear.
"""
import numpy as np

from modalities.loader import LOCI_19
from modalities.who_catalogue import genes_for_drug

#: the six, in descending test n
TEST_DRUGS = ["OFLOXACIN", "PROTHIONAMIDE", "PARA-AMINOSALICYLIC_ACID",
              "CYCLOSERINE", "AMOXICILLIN", "RIFABUTIN"]

#: drugs in the updated table that did NOT clear 100 test labels, kept so the
#: reason is recorded rather than lost. (test n, test R) in lineage 2.
BELOW_CUT = {
    "LINEZOLID": (70, 2), "BEDAQUILINE": (59, 0), "CLOFAZIMINE": (53, 1),
    "DELAMANID": (51, 1), "CIPROFLOXACIN": (31, 6), "CLARITHROMYCIN": (9, 6),
    "NICOTINAMIDE": (5, 4), "GATIFLOXACIN": (5, 5),
    "AMOXICILLIN_CLAVULANATE": (1, 1),
}


def _who(group):
    """WHO Table-21 genes for a drug group, scoped to the 19 modelled loci.

    `features.raw_blocks` indexes LOCI_19 directly, and `tb.DRUG_TO_LOCI` is
    already 19-locus scoped, so a WHO gene outside the 19 (Rv1129c, glpK, ...)
    has no column and is dropped here rather than crashing there.
    """
    return [g for g, _rv in genes_for_drug(group) if g in set(LOCI_19)]


#: target genes, WHO 2023 Table 21 where the drug's class is listed.
EXTRA_DRUG_TO_LOCI = {
    "OFLOXACIN": _who("FQ"),              # same row as LEVO/MOXI
    "RIFABUTIN": _who("RIF"),             # rifamycin, rpoB/rpoC
    "PROTHIONAMIDE": _who("ETO"),         # thioamide, ethA/inhA/fabG1/ethR
    # not in Table 21; targets lie outside LOCI_19
    "PARA-AMINOSALICYLIC_ACID": [],
    "CYCLOSERINE": [],
    "AMOXICILLIN": [],
}

EXTRA_DRUG_CLASS = {
    "OFLOXACIN": "fluoroquinolone",
    "RIFABUTIN": "rifamycin",
    "PROTHIONAMIDE": "thioamide",
    "PARA-AMINOSALICYLIC_ACID": "folate antagonist",
    "CYCLOSERINE": "d-alanine analogue",
    "AMOXICILLIN": "beta-lactam",
}

#: Only prothionamide has an activating enzyme among the existing vocabulary
#: (EthA, as for ethionamide). Keeping to the four known activators leaves the
#: activator block its original width, so no existing drug's vector changes.
EXTRA_ACTIVATOR = {"PROTHIONAMIDE": "ethA"}

#: PubChem PUG REST, retrieved 2026-11-19. (CID, mw, xlogp, tpsa, hbd, hba, rotb)
EXTRA_CHEM = {
    "OFLOXACIN":                ("4583",      361.4,  -0.4,  73.3, 1.0,  8.0, 2.0),
    "RIFABUTIN":                ("135415564", 847.0,   5.6, 209.0, 5.0, 14.0, 5.0),
    "PARA-AMINOSALICYLIC_ACID": ("4649",      153.14,  1.3,  83.6, 3.0,  4.0, 1.0),
    "PROTHIONAMIDE":            ("666418",    180.27,  1.5,  71.0, 1.0,  2.0, 3.0),
    "CYCLOSERINE":              ("6234",      102.09, -1.5,  64.4, 2.0,  3.0, 0.0),
    "AMOXICILLIN":              ("33613",     365.4,  -2.0, 158.0, 4.0,  7.0, 4.0),
}

assert set(TEST_DRUGS) == set(EXTRA_DRUG_TO_LOCI) == set(EXTRA_DRUG_CLASS) \
       == set(EXTRA_CHEM), "every test drug needs genes, a class and chemistry"


#: Loci inside the 19 on which an extra drug binds a site that
#: `modalities/structure/binding_sites/sites.json` already defines, so a
#: per-residue distance channel can be computed for a drug we never trained on.
#: Opt-in through `extra_drug_distances`; nothing reads it by default.
#:
#: The three absentees are the point as much as the three entries. PAS,
#: cycloserine and amoxicillin have no target inside the 19 loci at all, so
#: there is no site to measure a distance to and their channel stays "no
#: distance anywhere" -- which is the drug-blind input, not a distance input.
#:
#: And for the three that are here, the distance is **bit-identical to a
#: trained drug's**, because `sites.json` defines a site by its residues on a
#: locus and `build_distances` caches the array PER LOCUS: every drug binding
#: that site reads the same numbers. That is not an approximation we are
#: making -- ofloxacin is the racemate whose S-enantiomer is levofloxacin,
#: rifabutin binds the same rifamycin pocket of RpoB, and prothionamide is
#: activated by EthA to the same InhA-NAD adduct as ethionamide. A
#: distance-only drug input therefore hands these three exactly their trained
#: classmate's input, and the model must score them identically to it.
EXTRA_DRUG_SITES = {
    "OFLOXACIN": ("gyrA", "gyrB"),        # FQ QRDR, as LEVOFLOXACIN / MOXIFLOXACIN
    "RIFABUTIN": ("rpoB",),               # rifamycin pocket, as RIFAMPICIN
    "PROTHIONAMIDE": ("inhA", "ethR"),    # thioamide, as ETHIONAMIDE
}


def extra_drug_distances(distances, drugs=None):
    """`distances` plus a (drug, locus) row for every pair in
    `EXTRA_DRUG_SITES`, taken from the per-locus site array already in the
    table. Returns (new dict, [(drug, locus, source drug) added]).

    Only pairs whose locus already carries a protein-site distance can be
    added, and the function asserts that every drug already measuring that
    locus measures it identically -- i.e. that the array really is a property
    of the locus's site and not of the drug. A ribosome locus (rrs / rrl /
    rpsL), where the distance IS per drug because it is measured to the drug's
    own atoms in a drug-bound structure, fails that assertion and is refused
    rather than copied.
    """
    out = dict(distances)
    added = []
    for drug, loci in EXTRA_DRUG_SITES.items():
        if drugs is not None and drug not in set(drugs):
            continue
        for locus in loci:
            src = [d for (d, l) in distances if l == locus and d != drug]
            if not src:
                raise KeyError(f"no distance for {locus}: cannot give {drug} one")
            rows = {d: distances[(d, locus)] for d in src}
            first = src[0]
            for d, r in rows.items():
                if not np.array_equal(np.nan_to_num(r, nan=-1.0),
                                      np.nan_to_num(rows[first], nan=-1.0)):
                    raise ValueError(
                        f"{locus} distances differ between {first} and {d}: the array is "
                        f"per DRUG there (a drug-bound structure), so it cannot be reused "
                        f"for {drug}")
            out[(drug, locus)] = distances[(first, locus)]
            added.append((drug, locus, first))
    return out, added
