"""
DrugFusion drug features: one vector per drug, 64 dims in 7 blocks.

    block              dims  source
    class                 8  hand-coded, Dookie 2018 JAC 73:1138
    target_loci          19  bigtb.DRUG_TO_LOCI, multi-hot over LOCI_19
    activator             4  hand-coded, Gygli 2017 FEMS Microbiol Rev 41:354
    prodrug               1  derived: has an activating enzyme
    binding_site_loci    19  modalities/structure/binding_sites/distances.json
    pathway               7  Mycobrowser r5 Functional_Category of the targets
    chemistry             6  PubChem descriptors (literal table), z-scored

Two rules hold for every block. Held-out safety: every value is prior knowledge
(chemistry, target genes, published structures), so it is defined for a drug
with no training rows. No leak: nothing reads an isolate genotype or a
phenotype, Mycobrowser's `Drug Resistance Mutations` column is never read, and
only gene membership is taken from WHO, never variant grades.

Chemistry is the only continuous block. It is z-scored with statistics fit on
the TRAINING drugs alone (`build(fit_drugs=...)`), so a held-out drug never
reaches the scaler. Binary blocks stay 0/1.

Values match modalities/drug/drug.ipynb. `python -m models.drugfusion.features`
prints the table and the collision audit.
"""
import csv
import json
from pathlib import Path

import numpy as np

from common import bigtb as tb
from common import paths
from modalities.loader import LOCI_19

ROOT = Path(__file__).resolve().parents[2]
DISTANCES_JSON = ROOT / "modalities" / "structure" / "binding_sites" / "distances.json"
MYCOBROWSER = Path(paths.GF_REFS) / "mycobrowser" / "H37Rv_r5.txt"

#: drug -> target genes, a mutable copy so the held-out test drugs can be
#: merged in without touching common/bigtb.py (AGENTS.md: do not edit it).
TARGET_LOCI = {d: list(v) for d, v in tb.DRUG_TO_LOCI.items()}
DRUGS = sorted(TARGET_LOCI)

DRUG_CLASS = {
    "AMIKACIN": "aminoglycoside", "KANAMYCIN": "aminoglycoside",
    "STREPTOMYCIN": "aminoglycoside", "CAPREOMYCIN": "polypeptide",
    "LEVOFLOXACIN": "fluoroquinolone", "MOXIFLOXACIN": "fluoroquinolone",
    "RIFAMPICIN": "rifamycin", "ISONIAZID": "hydrazide",
    "ETHIONAMIDE": "thioamide", "PYRAZINAMIDE": "nicotinamide analogue",
    "ETHAMBUTOL": "ethylenediamine",
}
ACTIVATOR = {"ISONIAZID": "katG", "ETHIONAMIDE": "ethA", "PYRAZINAMIDE": "pncA"}
CLASSES = sorted(set(DRUG_CLASS.values()))
ACTIVATORS = ["katG", "ethA", "pncA", "none"]

# PubChem PUG REST, retrieved 2026-11-12; parent / free-base compound.
# Charge is 0 for all 11 and is dropped.
# CAPREOMYCIN: PubChem's own record (CID 3000502) is the IA+IB mixture with
# descriptors SUMMED over two molecules, a different scale from every other row.
# We take the mean of the congeners IA 135564597 and IB 135508550. PubChem gives
# no IA:IB ratio, so the mean is our convention, not a fact from the source.
# KANAMYCIN: CID 6032 is kanamycin A, not the clinical mixture.
CHEM_NAMES = ("mw", "xlogp", "tpsa", "hbd", "hba", "rotb")
CHEM = {
    "AMIKACIN":     ("37768",     585.6,  -7.9,  332.0, 13.0, 17.0, 10.0),
    "CAPREOMYCIN":  ("IA+IB/2",   660.7,  -7.05, 368.0, 13.5, 11.5,  9.5),
    "ETHAMBUTOL":   ("14052",     204.31, -0.1,   64.5,  4.0,  4.0,  9.0),
    "ETHIONAMIDE":  ("2761171",   166.25,  1.1,   71.0,  1.0,  2.0,  2.0),
    "ISONIAZID":    ("3767",      137.14, -0.7,   68.0,  2.0,  3.0,  1.0),
    "KANAMYCIN":    ("6032",      484.5,  -6.9,  283.0, 11.0, 15.0,  6.0),
    "LEVOFLOXACIN": ("149096",    361.4,  -0.4,   73.3,  1.0,  8.0,  2.0),
    "MOXIFLOXACIN": ("152946",    401.4,   0.6,   82.1,  2.0,  8.0,  4.0),
    "PYRAZINAMIDE": ("1046",      123.11, -0.6,   68.9,  1.0,  3.0,  1.0),
    "RIFAMPICIN":   ("135398735", 822.9,   4.9,  220.0,  6.0, 15.0,  5.0),
    "STREPTOMYCIN": ("19649",     581.6,  -8.0,  336.0, 12.0, 15.0,  9.0),
}

def enable_extra_drugs():
    """Merge the updated table's held-out test drugs into this module.

    OPT-IN, and off by default, because it widens the `class` block (three new
    classes) and so changes `d_feat`. A checkpoint trained without it cannot be
    loaded with it on, which would break the architecture figures and every
    existing run. `train.py --extra-drugs` is the only caller.

    Idempotent: calling it twice is a no-op.
    """
    from models.drugfusion import extra_drugs as ed
    global DRUGS, CLASSES
    TARGET_LOCI.update({d: list(v) for d, v in ed.EXTRA_DRUG_TO_LOCI.items()})
    DRUG_CLASS.update(ed.EXTRA_DRUG_CLASS)
    ACTIVATOR.update(ed.EXTRA_ACTIVATOR)
    CHEM.update(ed.EXTRA_CHEM)
    CLASSES = sorted(set(DRUG_CLASS.values()))
    DRUGS = sorted(TARGET_LOCI)
    return ed.TEST_DRUGS


BLOCK_ORDER = ("class", "target_loci", "activator", "prodrug",
               "binding_site_loci", "pathway", "chemistry")
CONTINUOUS_BLOCKS = ("chemistry",)

#: block sets for the Stage-4 feature ablation
FEATURE_SETS = {
    "all": BLOCK_ORDER,
    "moa": ("class", "target_loci", "activator", "prodrug"),
    "no_class": tuple(b for b in BLOCK_ORDER if b != "class"),
    "no_target": tuple(b for b in BLOCK_ORDER if b != "target_loci"),
    "no_site": tuple(b for b in BLOCK_ORDER if b != "binding_site_loci"),
    "no_pathway": tuple(b for b in BLOCK_ORDER if b != "pathway"),
    "no_chem": tuple(b for b in BLOCK_ORDER if b != "chemistry"),
}


def _binding_site_loci():
    """{drug: {locus}} for every (drug, locus) with a distance table."""
    out = {}
    for k in json.loads(DISTANCES_JSON.read_text()):
        if "|" in k:
            d, locus = k.split("|")
            out.setdefault(d, set()).add(locus)
    return out


def _locus_category():
    """Mycobrowser Functional_Category per LOCI_19 gene, matched on Name."""
    cat = {}
    with open(MYCOBROWSER) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = (r.get("Name") or "").strip()
            if n in LOCI_19:
                cat[n] = (r.get("Functional_Category") or "").strip()
    missing = set(LOCI_19) - set(cat)
    if missing:
        raise ValueError(f"{MYCOBROWSER}: no Functional_Category for {sorted(missing)}")
    return cat


def raw_blocks(drugs=DRUGS):
    """{block: (n_drugs, width) float32}, unscaled, rows in `drugs` order."""
    drugs = [d.upper() for d in drugs]
    bsite, cat = _binding_site_loci(), _locus_category()
    categories = sorted(set(cat.values()))
    n, L = len(drugs), len(LOCI_19)
    B = {"class": np.zeros((n, len(CLASSES)), np.float32),
         "target_loci": np.zeros((n, L), np.float32),
         "activator": np.zeros((n, len(ACTIVATORS)), np.float32),
         "prodrug": np.zeros((n, 1), np.float32),
         "binding_site_loci": np.zeros((n, L), np.float32),
         "pathway": np.zeros((n, len(categories)), np.float32),
         "chemistry": np.zeros((n, len(CHEM_NAMES)), np.float32)}
    for i, d in enumerate(drugs):
        B["class"][i, CLASSES.index(DRUG_CLASS[d])] = 1
        for g in TARGET_LOCI[d]:
            B["target_loci"][i, LOCI_19.index(g)] = 1
            B["pathway"][i, categories.index(cat[g])] = 1
        B["activator"][i, ACTIVATORS.index(ACTIVATOR.get(d, "none"))] = 1
        B["prodrug"][i, 0] = float(d in ACTIVATOR)
        for g in bsite.get(d, ()):
            if g in LOCI_19:                 # rpsL has a site but is in LOCI_19
                B["binding_site_loci"][i, LOCI_19.index(g)] = 1
        B["chemistry"][i] = CHEM[d][1:]
    return B


def block_feature_names():
    """{block: [name per column]} — for result JSON and figures."""
    cat = _locus_category()
    return {"class": list(CLASSES),
            "target_loci": [f"target:{g}" for g in LOCI_19],
            "activator": [f"activator:{a}" for a in ACTIVATORS],
            "prodrug": ["prodrug"],
            "binding_site_loci": [f"site:{g}" for g in LOCI_19],
            "pathway": [f"pathway:{c}" for c in sorted(set(cat.values()))],
            "chemistry": [f"chem:{c}" for c in CHEM_NAMES]}


class DrugFeatures:
    """The drug feature table the model consumes.

    `U` is (n_drugs, d_feat) with the blocks concatenated in `blocks` order;
    `spans` gives each block's [start, stop) so the drug tower can put one
    linear layer per block (58 binary dims would otherwise swamp 6 standardised
    ones — see design.md section 5).
    """

    def __init__(self, drugs, blocks, U, spans, scaler):
        self.drugs = list(drugs)
        self.blocks = tuple(blocks)
        self.U = U
        self.spans = dict(spans)
        self.scaler = scaler            # {block: (mu, sd)} for continuous blocks
        self.index = {d: i for i, d in enumerate(self.drugs)}

    @property
    def d_feat(self):
        return int(self.U.shape[1])

    def widths(self):
        return {b: int(hi - lo) for b, (lo, hi) in self.spans.items()}

    def vector(self, drug):
        return self.U[self.index[drug.upper()]]

    def subset(self, drugs):
        """The same table restricted to `drugs`, scaler unchanged."""
        rows = [self.index[d.upper()] for d in drugs]
        return DrugFeatures([self.drugs[i] for i in rows], self.blocks,
                            self.U[rows].copy(), self.spans, self.scaler)

    def cosine(self):
        n = self.U / np.linalg.norm(self.U, axis=1, keepdims=True)
        return n @ n.T

    def nearest(self):
        """{drug: (nearest other drug, cosine)} — the Stage-6 comparator."""
        S, out = self.cosine(), {}
        for i, d in enumerate(self.drugs):
            j = int(np.argmax(np.where(np.arange(len(self.drugs)) == i, -np.inf, S[i])))
            out[d] = (self.drugs[j], float(S[i, j]))
        return out

    def config(self):
        return {"drugs": self.drugs, "blocks": list(self.blocks),
                "spans": {b: [int(lo), int(hi)] for b, (lo, hi) in self.spans.items()},
                "d_feat": self.d_feat,
                "scaler": {b: [mu.tolist(), sd.tolist()]
                           for b, (mu, sd) in self.scaler.items()}}


def build(drugs=DRUGS, blocks="all", fit_drugs=None, shuffle_seed=None):
    """The drug feature table.

    drugs        rows, in order (the model's drug axis)
    blocks       a FEATURE_SETS name, or an explicit sequence of block names
    fit_drugs    drugs the continuous scaler is fit on. Default: all of `drugs`.
                 In a held-out-drug run pass the TRAINING drugs only, or the
                 z-scores leak the held-out drug's chemistry.
    shuffle_seed if set, permute the finished vectors across drugs — the
                 I-SHUF control. Drug d is then handed another drug's features,
                 so any gain over this is not drug biology.
    """
    drugs = [d.upper() for d in drugs]
    names = FEATURE_SETS[blocks] if isinstance(blocks, str) else tuple(blocks)
    unknown = set(names) - set(BLOCK_ORDER)
    if unknown:
        raise ValueError(f"unknown blocks {sorted(unknown)}")
    names = tuple(b for b in BLOCK_ORDER if b in names)       # canonical order
    B = raw_blocks(drugs)

    fit = [drugs.index(d.upper()) for d in (fit_drugs if fit_drugs is not None else drugs)]
    if not fit:
        raise ValueError("fit_drugs is empty: the scaler needs at least one training drug")
    scaler = {}
    for b in names:
        if b not in CONTINUOUS_BLOCKS:
            continue
        X = B[b]
        mu, sd = X[fit].mean(0), X[fit].std(0)
        sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
        scaler[b] = (mu.astype(np.float32), sd)
        B[b] = ((X - mu) / sd).astype(np.float32)

    spans, cols, o = {}, [], 0
    for b in names:
        w = B[b].shape[1]
        spans[b] = (o, o + w)
        cols.append(B[b])
        o += w
    U = np.concatenate(cols, axis=1).astype(np.float32)

    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(len(drugs))
        while len(drugs) > 1 and np.any(perm == np.arange(len(drugs))):
            perm = np.random.default_rng(shuffle_seed).permutation(perm)
        U = U[perm]

    return DrugFeatures(drugs, names, U, spans, scaler)


def onehot(drugs=DRUGS):
    """The A0 control: drug identity, one dimension per drug. Has no row for a
    drug outside `drugs`, which is exactly why A0 cannot score a held-out drug."""
    drugs = [d.upper() for d in drugs]
    U = np.eye(len(drugs), dtype=np.float32)
    return DrugFeatures(drugs, ("onehot",), U, {"onehot": (0, len(drugs))}, {})


def main():
    f = build()
    w = f.widths()
    print(f"{'block':20s} {'dims':>5s}")
    for b in f.blocks:
        print(f"{b:20s} {w[b]:5d}")
    print(f"{'TOTAL':20s} {f.d_feat:5d}")

    memb = build(blocks="no_chem")
    print(f"\nmembership blocks only: {len(set(map(tuple, memb.U)))} unique rows of {len(DRUGS)}")
    print(f"with chemistry added:   {len(set(map(tuple, f.U)))} unique rows of {len(DRUGS)}")

    print(f"\n{'held out':14s} {'nearest':14s} {'memb':>6s} {'+chem':>7s}  verdict")
    nb, na = memb.nearest(), f.nearest()
    for d in f.drugs:
        v1, (n2, v2) = nb[d][1], na[d]
        verdict = ("IDENTICAL - class transfer only" if v2 >= 0.999 else
                   "near-duplicate" if v2 >= 0.85 else "separable")
        print(f"{d.capitalize():14s} {n2.capitalize():14s} {v1:6.2f} {v2:7.2f}  {verdict}")


if __name__ == "__main__":
    main()
