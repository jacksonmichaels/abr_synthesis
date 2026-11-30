"""
The confound mask: which loci a drug is NOT allowed to read.

Resistance to one drug predicts resistance to another through treatment history
(an isoniazid-resistant isolate is far more likely to be rifampicin-resistant),
so a model can score drug d by reading the resistance loci of a different drug.
The mask removes that route by rule:

    a locus is hidden from drug d  <=>  it is a known resistance gene for some
                                        OTHER drug and not for d itself

"Known resistance gene" is the union of the two catalogues the repo already
uses, and nothing learned from the phenotypes:

    Big-TB's DRUG_TO_LOCI (common/bigtb.py)      the curated per-drug loci
    WHO 2023 Table 21, tier 1 + tier 2           the candidate genes per drug

"Other drug" is every one of the 11 modelled drugs plus every further drug in
Table 21 (bedaquiline, linezolid, clofazimine, delamanid, ...): their genes are
resistance genes for a drug that is not d, whether or not we model that drug.

Consequences worth knowing before reading a result:
  - A gene shared by two drugs is hidden from neither (rrs stays for all four
    injectables; inhA and fabG1 stay for both isoniazid and ethionamide), so
    cross-resistance inside a class is NOT removed, only co-resistance across
    drugs with different genes.
  - LEVOFLOXACIN and MOXIFLOXACIN have the same gene list (WHO `FQ`), so they
    get the same mask and hide nothing from each other.
  - Table 21's tier 2 holds the shared tolerance genes (glpK, Rv1129c, Rv2477c,
    Rv2752c, ...). A drug that lists one keeps it; a drug that does not loses it.
  - Among the 19 curated loci every locus is some drug's resistance gene, so the
    masked 19 is the drug's own loci and nothing else: 1 (pyrazinamide) to 4
    (ethionamide) loci. It is Big-TB's per-drug list plus fabG1 for isoniazid
    and ethionamide and eis for kanamycin, which WHO adds.

This module is gene names only. Turning them into GenomeFusion loci (genes plus
the loci carrying those genes' WHO Table-22 regulatory regions) is
`models.genomefusion.train.confound_loci`.

----------------------------------------------------------------------------

HOW the mask is applied is `MaskPolicy`, below: one train regime (hide every
confounding locus, hide a random subset of them, or hide none) and one eval
regime (score with the mask on or off), so the two questions those regimes
answer stay apart:

  measurement   train with the loci gone, score with them gone. How much of the
                score came from another drug's resistance loci?
                (`experiments/confound_mask/`, p = 1, eval masked.)
  regularisation train with a RANDOM SUBSET hidden per step, score with nothing
                hidden. Does making the co-resistant neighbour unreliable during
                training improve -- or at least not harm -- the model that has
                every locus at test time?  (`experiments/confound_augment/`,
                p < 1, eval unmasked.)

The catalogue above decides WHICH loci are candidates; the policy decides how
often and when. Both are parameters: `known_genes` is one catalogue choice
(Big-TB + WHO Table 21 tier 1+2) and has never been confirmed as the right one.
"""
import contextlib

import numpy as np

from common import bigtb as tb
from modalities import who_catalogue as who
from modalities.regulatory.modality import DRUG_NAME_TO_WHO


def _who_genes(abbrev):
    return {g for g, _ in who.genes_for_drug(abbrev)}


def known_genes(drug, own=None):
    """Drug d's own resistance genes: DRUG_TO_LOCI plus WHO tier 1 + 2.

    `own` overrides the catalogue for the drugs it names, as {DRUG: [gene, ...]}.
    Two uses, both of which the default (`own=None`) leaves untouched:

      a drug the catalogues do not list at all -- the never-trained drugs of
      `experiments/drug_generalisation/` are in `models.drugfusion.extra_drugs.
      EXTRA_DRUG_TO_LOCI`, not in Table 21, so without an override they raise;

      the scrambled-catalogue control (`scrambled_own`), which REPLACES a drug's
      genes with another drug's to break the drug->locus pairing while leaving
      the amount of masking alone.
    """
    drug = drug.upper()
    if own is not None and drug in own:
        return set(own[drug])
    if drug not in DRUG_NAME_TO_WHO:
        raise ValueError(f"no catalogue entry for {drug!r}; pass `own=` to name "
                         "its resistance genes (see EXTRA_DRUG_TO_LOCI)")
    return set(tb.DRUG_TO_LOCI.get(drug, [])) | _who_genes(DRUG_NAME_TO_WHO[drug])


def catalogue_genes(own=None):
    """Every gene that is SOME drug's known resistance gene.

    The modelled drugs, every further Table-21 drug, and any drug named in
    `own`. A drug's confounds are this set minus its own genes, which is the
    rule at the top of this module: subtracting its own is what makes a gene
    shared by two drugs hidden from neither.
    """
    genes = set()
    for d in DRUG_NAME_TO_WHO:
        genes |= known_genes(d)
    for abbrev in who.TABLE_21:
        genes |= _who_genes(abbrev)
    for g in (own or {}).values():
        genes |= set(g)
    return genes


def confound_genes(drug, own=None):
    """Genes hidden from `drug`: known for another drug, not known for this one."""
    return catalogue_genes(own) - known_genes(drug, own)


def scrambled_own(drugs, seed=0, own=None):
    """The control catalogue: every drug assigned ANOTHER drug's resistance genes.

    The mask built from this hides about as many loci as the real one and hides
    them for the same stated reason, but points each drug at the wrong genes. An
    arm that does as well under the scramble did not gain from the drug->locus
    pairing being CORRECT, only from having fewer loci to read, so this is the
    control that separates "learned to use this drug's biology" from "fewer loci
    helped".

    A drug is never handed a gene set equal to its own, so LEVOFLOXACIN and
    MOXIFLOXACIN (one shared list) are never merely swapped. Drugs the
    catalogues give no genes at all are left alone: handing one someone else's
    genes would invent a target, and handing its empty set to a real drug would
    hide every catalogued locus from that drug.
    """
    base = {d.upper(): known_genes(d, own) for d in drugs}
    movable = sorted(d for d, g in base.items() if g)
    if len(movable) < 2:
        raise ValueError("a scramble needs two drugs with resistance genes")
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        order = list(rng.permutation(movable))
        if all(base[d] != base[o] for d, o in zip(movable, order)):
            break
    else:                                     # pragma: no cover - deterministic fallback
        raise ValueError("no scramble leaves every drug a different gene set")
    out = dict(base)
    out.update({d: set(base[o]) for d, o in zip(movable, order)})
    return out


def hidden_matrix(drugs, loci, own=None):
    """(n_drugs, n_loci) bool over NAMED loci: True where the drug may not read
    the locus. For the 19-locus models, whose loci are gene names."""
    loci = list(loci)
    M = np.zeros((len(drugs), len(loci)), bool)
    for i, d in enumerate(drugs):
        bad = confound_genes(d, own)
        M[i] = [g in bad for g in loci]
    if M.all(1).any():
        raise ValueError("the confound mask hides every locus from "
                         f"{[d for d, m in zip(drugs, M) if m.all()]}")
    return M


def describe(drugs, loci, M, policy=None, own=None):
    """What a run JSON records about its mask.

    `policy` adds the regimes (see `MaskPolicy`); without it the output is
    exactly what the fixed-mask runs of `experiments/confound_mask/` recorded.
    """
    loci = list(loci)
    out = {"rule": "known resistance gene (Big-TB DRUG_TO_LOCI or WHO Table 21 "
                   "tier 1+2) of another drug and not of this one",
           "n_loci": len(loci),
           "n_hidden": {d: int(M[i].sum()) for i, d in enumerate(drugs)},
           "kept_named": ({d: [g for g, m in zip(loci, M[i]) if not m]
                           for i, d in enumerate(drugs)} if len(loci) <= 64 else None)}
    if own is not None:
        # which catalogue produced the mask, so a scrambled-control run cannot be
        # mistaken for a real-catalogue one when the JSONs are pooled
        out["own_override"] = {d: sorted(g) for d, g in sorted(own.items())}
    if policy is not None:
        out["policy"] = policy.config()
    return out


# ---- how the mask is applied -------------------------------------------------
#: the mask the model was built with, drawn in full
FIXED = "fixed"
#: a random subset of it, redrawn every step (training only)
STOCHASTIC = "stochastic"
#: nothing hidden
OFF = "off"


def sample_hidden(M, p, generator=None):
    """A random subset of the hidden cells of `M`: each True cell stays True
    with probability `p`, drawn independently.

    `M` is a bool tensor over (drug, locus). The draw is per call -- one per
    training step -- and is shared across the isolates of the batch, like
    `--drug-block-dropout`, because what is being made unreliable is a drug's
    access to a locus and not an isolate's genotype.

    The result is always a SUBSET of `M`, so a mask that leaves every drug at
    least one readable locus still does after sampling: stochastic masking
    cannot produce the all-hidden row that would make the readout's softmax
    NaN. Nothing is rescaled, for the same reason `--drug-block-dropout`
    rescales nothing: the eval-time pass is one of the regimes below, not an
    average over draws.
    """
    import torch                       # local: keeps the catalogue import cheap
    M = torch.as_tensor(M)
    if p >= 1.0:
        return M
    if p <= 0.0:
        return torch.zeros_like(M)
    # p is the probability of HIDING, as with --drug-block-dropout's P: at p = 1
    # every confounding locus is hidden (the fixed mask), at p = 0 none is
    stays_hidden = torch.rand(M.shape, device=M.device, generator=generator) < float(p)
    return M & stays_hidden


class MaskPolicy:
    """When the confound mask applies: a train regime and an eval regime.

    p     the probability that a confounding (drug, locus) cell is hidden on a
          given TRAINING step. `p = 1` (the default) is the fixed mask and
          draws no random numbers at all, so a model built without this
          parameter behaves exactly as it did before this class existed.
          `p = 0` is no mask. In between, a random subset is hidden per step.
    seed  the mask stream's seed. The stream is this policy's own
          `torch.Generator`, not the global RNG, so turning stochastic masking
          on does not shift the dropout draws of the rest of the model.

    **Eval.** Stochastic masking is OFF in `eval()`, like dropout: a `p < 1`
    model is scored with NOTHING hidden, which is the regime the augmentation
    is meant to improve. `p = 1` keeps the mask in eval, which is what the
    fixed-mask runs did. So the default eval regime is always "as trained", and
    `override` forces the other one for scoring:

        with net.locus_mask_mode("off"):     logits = net(...)   # unmasked
        with net.locus_mask_mode("fixed"):   logits = net(...)   # masked

    One checkpoint can be scored under both, which is the only way the pair
    cannot drift. Note what this does NOT give: a model whose locus axis was
    physically shrunk (LocusFusion's `--mask-mode drop`, GenomeFusion's locus
    subset) has no unmasked score at all, because the loci are not in it.
    """
    MODES = (FIXED, STOCHASTIC, OFF)
    OVERRIDES = (FIXED, OFF)

    def __init__(self, p=1.0, seed=0):
        p = float(p)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"mask p must be in [0, 1], got {p}")
        self.p, self.seed = p, int(seed)
        self._override = None
        self._gens = {}

    # -- regimes ---------------------------------------------------------
    def mode(self, training):
        """Which of MODES applies right now."""
        if self._override is not None:
            return self._override
        if self.p <= 0.0:
            return OFF
        if self.p >= 1.0:
            return FIXED
        return STOCHASTIC if training else OFF

    @property
    def stochastic(self):
        return 0.0 < self.p < 1.0

    def eval_mode(self):
        """The regime a score is taken under when nothing is overridden."""
        return self.mode(training=False)

    @contextlib.contextmanager
    def override(self, mode):
        """Force `fixed` or `off` for the scoring inside the block."""
        if mode not in self.OVERRIDES:
            raise ValueError(f"mask override must be one of {self.OVERRIDES}, got {mode!r}")
        prev, self._override = self._override, mode
        try:
            yield self
        finally:
            self._override = prev

    # -- the draw --------------------------------------------------------
    def apply(self, M, training):
        """The mask to use now: `M`, a random subset of it, or None.

        None means "nothing hidden" and callers take their unmasked path, so an
        off regime costs nothing and is numerically the unmasked model.
        """
        mode = self.mode(training)
        if mode == OFF:
            return None
        if mode == FIXED:
            return M
        return sample_hidden(M, self.p, self._gen(M.device))

    def _gen(self, device):
        import torch
        key = str(device)
        g = self._gens.get(key)
        if g is None:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            self._gens[key] = g
        return g

    def reseed(self, seed=None):
        """Restart the mask stream. The trainers call this per fold with
        `seed + fold`, so a fold's masks are reproducible from the run's seed."""
        if seed is not None:
            self.seed = int(seed)
        for g in self._gens.values():
            g.manual_seed(self.seed)
        return self

    def config(self):
        """The run's regimes, ignoring any momentary scoring override."""
        if self.p <= 0.0:
            train = eval_ = OFF
        elif self.p >= 1.0:
            train = eval_ = FIXED
        else:
            train, eval_ = STOCHASTIC, OFF
        return {"p": self.p, "seed": self.seed, "train_mode": train, "eval_mode": eval_}

    def __repr__(self):
        return f"MaskPolicy(p={self.p}, seed={self.seed})"
