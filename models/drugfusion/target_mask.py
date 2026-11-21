"""Arm A5's locus prior: which loci a drug is allowed to read.

Every arm up to A4 hands the readout all 19 loci and lets attention sort it
out. Rifampicin attends to `rpoB` because it learned to, with nothing stopping
signal leaking through `katG`. That leak is the most likely reason the
co-resistance control collapses: scored only on isolates susceptible to its
classmates, capreomycin reads 0.43 -- below chance -- which is a model reading
aminoglycoside loci rather than capreomycin biology.

A5 makes the drug's own biology decide, as a prior rather than something to be
learned:

    bias_d[l] = 0            if locus l is allowed for drug d
                log(floor)   otherwise          (floor < 1, so a penalty)

added to the attention logits of BOTH the across-locus fusion stage and the
readout (see the A5 branch of `DrugFusionNet.forward`): masked at the readout
alone, a disallowed locus still reaches the allowed ones through cross-locus
attention and the exclusion is cosmetic. With `floor = 0` the mask is hard and
a disallowed locus cannot contribute at all; with a small positive floor it is
a strong prior a well-evidenced locus can still overcome. `floor` is a plain
number, not a learned parameter: the point of the arm is that the restriction
is stated, inspectable and identical for every isolate.

Allowed set, in order of how much it assumes:

  "targets"   the drug's own genes (`DRUG_TO_LOCI`). Unusable for a drug with
              no trained-drug overlap, which is why it is not the default.
  "ec"        the drug's genes PLUS every locus sharing an EC level-2 class or,
              for a gene with no EC number, the Mycobrowser functional category
              with one of them. This is the generalising version: an unseen
              drug's unseen target still selects loci through the hierarchy,
              which is the whole reason the EC fields are in the token.

Nothing here reads a phenotype or a resistance catalogue, so the mask is safe
for a held-out drug: it is built from the same annotation the drug tower reads.
"""
import numpy as np

from common import bigtb as tb
from modalities.loader import LOCI_19
from models.drugfusion import features as ft


def _annotation(universe):
    """gene -> (ec2, category) strings, from the drug representation's tables."""
    from models.drugfusion.representations import _mycobrowser_rows
    rows = _mycobrowser_rows(list(universe))
    out = {}
    for g in universe:
        r = rows.get(g, {})
        ec = (r.get("Enzyme Classification") or "").split(",")[0].strip()
        ec2 = ".".join(ec.split(".")[:2]) if ec else ""
        out[g] = (ec2, (r.get("Functional_Category") or "").strip())
    return out


def allowed_matrix(drugs, universe=LOCI_19, scope="ec", drug_to_genes=None):
    """(n_drugs, n_loci) boolean: may drug d read locus l?

    Returns the matrix and a dict describing how it was built, for the run JSON.
    A drug whose allowed set would be empty gets every locus instead -- an empty
    row would mask the whole readout and produce a NaN softmax, and "we know
    nothing about this drug's targets" is better expressed as "no restriction".
    """
    if scope not in ("targets", "ec"):
        raise ValueError(f"scope {scope!r} not in ('targets', 'ec')")
    universe = list(universe)
    at = {g: i for i, g in enumerate(universe)}
    ann = _annotation(universe)
    drugs_u = [d.upper() for d in drugs]
    g_map = {d: list(drug_to_genes[d]) if drug_to_genes else list(ft.TARGET_LOCI[d])
             for d in drugs_u}

    M = np.zeros((len(drugs_u), len(universe)), bool)
    widened = []
    for i, d in enumerate(drugs_u):
        own = [g for g in g_map[d] if g in at]
        for g in own:
            M[i, at[g]] = True
        if scope == "ec":
            ec2s = {ann[g][0] for g in own if ann[g][0]}
            cats = {ann[g][1] for g in own if not ann[g][0] and ann[g][1]}
            for g in universe:
                e, c = ann[g]
                if (e and e in ec2s) or (not e and c in cats):
                    M[i, at[g]] = True
        if not M[i].any():
            M[i] = True
            widened.append(d)

    info = dict(scope=scope, loci=universe, drugs=drugs_u,
                allowed_per_drug={d: int(M[i].sum()) for i, d in enumerate(drugs_u)},
                unrestricted_drugs=widened,
                mean_allowed=float(M.sum(1).mean()))
    return M, info


def mask_bias(drugs, universe=LOCI_19, scope="ec", floor=0.0, drug_to_genes=None):
    """(n_drugs, n_loci) float additive attention bias, plus the `info` dict.

    `floor=0` gives -inf on disallowed loci (a hard mask); a positive floor
    gives log(floor), a finite penalty. -inf is safe here only because
    `allowed_matrix` guarantees at least one allowed locus per row.
    """
    if not 0.0 <= floor < 1.0:
        raise ValueError(f"floor must be in [0, 1), got {floor}")
    M, info = allowed_matrix(drugs, universe, scope, drug_to_genes)
    bias = np.zeros(M.shape, np.float32)
    bias[~M] = -np.inf if floor == 0.0 else float(np.log(floor))
    info["floor"] = float(floor)
    return bias, info
