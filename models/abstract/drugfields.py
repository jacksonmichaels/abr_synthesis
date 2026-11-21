"""The drug, as 54 numbers. Shared by all three abstract models.

This is the only thing the three designs have in common on the drug side, and
it is deliberately DATA rather than architecture: the same fields reach every
model, so a difference between them is a difference of mechanism and not of
what they were told. Each model owns its own encoder of these 54 numbers
(`effectfield.DrugCode`, `graph.DrugNode`, `metric` reads them directly).

    block        dims  source
    annotation     39  mean of gene_annotation() over the drug's target genes
    class           8  hand-coded, Dookie 2018 JAC 73:1138
    chemistry       6  PubChem descriptors, z-scored on the TRAINED drugs
    prodrug         1  derived: the drug has an activating enzyme

Everything is prior knowledge, so a drug with no training rows still has a
row here -- that is the point. Nothing reads a genotype, a phenotype, or
Mycobrowser's `Drug Resistance Mutations` column.

The annotation block is a MEAN over the drug's targets, not a 19-way one-hot
of which genes they are. Gene identity cannot generalise to a drug whose
target no trained drug shares; EC class, functional category and essentiality
can. This is the same argument `genes_dense` makes in DrugFusion, applied
without the token machinery.

`shuffle_seed` permutes whole rows across drugs: the control that decides
whether a model reads drug biology or drug identity. Run it on every design.
"""
import numpy as np

from common import bigtb as tb
from models.drugfusion.features import ACTIVATOR, CHEM, CHEM_NAMES, CLASSES, DRUG_CLASS
from models.drugfusion.representations import gene_annotation

DRUGS = sorted(tb.DRUG_TO_LOCI)
BLOCKS = ("annotation", "class", "chemistry", "prodrug")


def field_names(ann_names):
    return ([f"ann:{n}" for n in ann_names] + [f"class:{c}" for c in CLASSES]
            + [f"chem:{c}" for c in CHEM_NAMES] + ["prodrug"])


class DrugFields:
    """(n_drugs, 54) prior knowledge per drug, plus the blocks and the scaler."""

    def __init__(self, drugs, X, names, spans, scaler, shuffle_seed=None):
        self.drugs = list(drugs)
        self.index = {d: i for i, d in enumerate(self.drugs)}
        self.X = X.astype(np.float32)
        self.names = list(names)
        self.spans = dict(spans)
        self.scaler = scaler
        self.shuffle_seed = shuffle_seed

    @property
    def d_feat(self):
        return int(self.X.shape[1])

    def block(self, name):
        lo, hi = self.spans[name]
        return self.X[:, lo:hi]

    def cosine(self):
        """(n_drugs, n_drugs) cosine over the 54 fields. Used for the
        nearest-trained-drug baseline in a held-out run."""
        n = self.X / np.linalg.norm(self.X, axis=1, keepdims=True).clip(1e-8)
        return n @ n.T

    def config(self):
        return {"repr": "drugfields54", "drugs": self.drugs, "d_feat": self.d_feat,
                "blocks": {k: list(v) for k, v in self.spans.items()},
                "field_names": self.names, "shuffle_seed": self.shuffle_seed,
                "scaler": {k: [list(map(float, a)) for a in v]
                           for k, v in (self.scaler or {}).items()}}


def build(drugs=None, fit_drugs=None, shuffle_seed=None):
    """The 54-dim table.

    `fit_drugs` are the drugs the chemistry z-scores are fit on -- the TRAINED
    drugs, never all of them, or a held-out run leaks through the scaler.
    """
    drugs = [d.upper() for d in (drugs or DRUGS)]
    fit = [d.upper() for d in (fit_drugs or drugs)]
    ann_table, ann_names, _ = gene_annotation()

    n_ann, n_cls, n_chem = len(ann_names), len(CLASSES), len(CHEM_NAMES)
    spans, o = {}, 0
    for name, w in zip(BLOCKS, (n_ann, n_cls, n_chem, 1)):
        spans[name] = (o, o + w)
        o += w
    X = np.zeros((len(drugs), o), np.float32)

    for i, d in enumerate(drugs):
        genes = [g for g in tb.DRUG_TO_LOCI[d] if g in ann_table]
        if genes:
            X[i, spans["annotation"][0]:spans["annotation"][1]] = np.mean(
                [ann_table[g] for g in genes], axis=0)
        X[i, spans["class"][0] + CLASSES.index(DRUG_CLASS[d])] = 1.0
        X[i, spans["chemistry"][0]:spans["chemistry"][1]] = CHEM[d][1:]
        X[i, spans["prodrug"][0]] = float(d in ACTIVATOR)

    lo, hi = spans["chemistry"]
    rows = [drugs.index(d) for d in fit if d in drugs]
    mu = X[rows, lo:hi].mean(0)
    sd = X[rows, lo:hi].std(0)
    sd[sd < 1e-8] = 1.0
    X[:, lo:hi] = (X[:, lo:hi] - mu) / sd

    if shuffle_seed is not None:
        # permute WHOLE rows: every drug keeps a valid feature vector, it is
        # just another drug's. A model that scores the same here is reading an
        # identifier, not biology.
        perm = np.random.default_rng(shuffle_seed).permutation(len(drugs))
        X = X[perm]

    return DrugFields(drugs, X, field_names(ann_names), spans,
                      {"chemistry": [mu.tolist(), sd.tolist()]}, shuffle_seed)


def main():
    f = build()
    print(f"{len(f.drugs)} drugs x {f.d_feat} fields; blocks {f.spans}")
    S = f.cosine()
    print("\nnearest other drug by cosine over the 54 fields:")
    for i, d in enumerate(f.drugs):
        o = max((j for j in range(len(f.drugs)) if j != i), key=lambda j: S[i, j])
        print(f"  {d:14s} -> {f.drugs[o]:14s} {S[i, o]:.3f}")
    u, c = np.unique(f.X, axis=0, return_counts=True)
    print(f"\n{len(u)} distinct rows for {len(f.drugs)} drugs "
          f"({'no collisions' if len(u) == len(f.drugs) else 'COLLISION'})")


if __name__ == "__main__":
    main()
