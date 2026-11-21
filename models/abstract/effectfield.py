"""Design 1 -- Hypernet Effect Field.

The drug does not read the genotype. It WRITES the function that reads it.

    u_d        = DrugCode(54 drug fields)                      -> 16 numbers
    theta_d    = w_base + Hyper(u_d)                           -> 273 numbers
    lambda_v   = softplus( g[theta_d](a_v) )                   per changed site
    P(R)       = 1 - exp( -lambda_0d - sum_v lambda_v )

`g` is a 32 -> 8 -> 1 MLP whose 273 weights are produced per drug rather than
trained, so two drugs run genuinely different feature extractors over the same
sites. `Hyper` is zero-initialised: training starts at a single drug-agnostic
scorer (`w_base`) and any drug-specific structure has to be earned, which is
what makes the shuffled-fields control readable.

One consequence of that zero init, pinned by a test: at step 0 the drug code
receives EXACTLY zero gradient, because both of its consumers (`hyper` and
`base_hazard`) have zero weights and dL/du = W^T g. It bootstraps rather than
stalls -- the hypernetwork's own gradient is g (x) u, which is not zero, so
after one optimiser step W != 0 and the drug side begins to learn. Do not
"fix" this by initialising `hyper` randomly: that would start the model with
11 arbitrary per-drug scorers, which is the failure mode the design exists to
avoid.

The aggregation is an additive hazard. Each site contributes a non-negative
hazard and resistance is the probability that at least one of them fires, so a
single rpoB codon can carry an isolate on its own -- the way resistance
actually works -- and the model can never explain a resistant isolate by
REMOVING evidence. It is permutation-invariant over a set of any size, so the
19-locus run and a whole-genome run are the same model with a longer set.

Labels follow the repo: R=0, S=1, so the returned logit is P(susceptible) and
P(S) = exp(-Lambda).

What it cannot do: two variants that only matter together. The hazards add,
they do not interact. Ethambutol (embB with embC) is where that shows.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import bigtb as tb
from models.abstract import inputs as iv
from models.drugfusion.features import ACTIVATOR
from models.drugfusion.representations import gene_annotation

EF_DEFAULTS = {"drug_code": 16, "site_hidden": 8, "drug_hidden": 32, "ef_dropout": 0.0}
#: hazards are clamped into this range before the link; exp(-80) and exp(-1e-6)
#: are both already saturated in float32, so the clamp only removes infinities
LAM_MIN, LAM_MAX = 1e-6, 80.0
#: initial bias of the generated scorer's output unit. Hazards add over an
#: isolate's sites, so this sets where the model starts: softplus(-4) = 0.018
#: per site. See the comment at its use.
SCORE_BIAS = -4.0


class DrugCode(nn.Module):
    """54 drug fields -> u_d. Deliberately one small MLP: 11 drugs cannot
    support a tower, and a bottleneck is what stops u_d becoming a lookup."""

    def __init__(self, d_feat, d_code=16, hidden=32, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_feat, hidden)
        self.fc2 = nn.Linear(hidden, d_code)
        self.drop = nn.Dropout(dropout)

    def forward(self, u):
        return self.fc2(self.drop(F.gelu(self.fc1(u))))


class EffectFieldNet(nn.Module):
    """One logit per (isolate, drug) pair, from a drug-generated site scorer."""

    def __init__(self, loci, kept, drugs, drug_fields, prox=None,
                 drug_code=16, site_hidden=8, drug_hidden=32, ef_dropout=0.0,
                 out_bias=None):
        super().__init__()
        self.loci, self.drugs = list(loci), [d.upper() for d in drugs]
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        L, n_q = len(self.loci), len(self.drugs)
        self.n_loci, self.d_site, self.h = L, iv.SITE_D, int(site_hidden)

        self.register_buffer("kept", torch.as_tensor(np.asarray(kept, np.float32)))
        if prox is None:
            prox = np.full((n_q, L, 1), -1.0, np.float32)
        self.register_buffer("prox", torch.as_tensor(np.asarray(prox, np.float32)))
        self.register_buffer("U", torch.as_tensor(np.asarray(drug_fields.X, np.float32)))

        # per-locus annotation (EC / category / essentiality), projected to 8.
        # A gene the model never saw still lands somewhere through its EC class.
        ann_table, ann_names, _ = gene_annotation()
        ann = np.stack([ann_table[l] for l in self.loci]).astype(np.float32)
        self.register_buffer("ann", torch.as_tensor(ann))
        self.ann_proj = nn.Linear(ann.shape[1], iv.SITE_ANN_D)
        self.res_proj = nn.Linear(iv.SITE_IDENT, iv.SITE_RES_D)

        # which loci are this drug's own targets / its activator: 2 of the 32
        tgt = np.zeros((n_q, L), np.float32)
        act = np.zeros((n_q, L), np.float32)
        for i, d in enumerate(self.drugs):
            for g in tb.DRUG_TO_LOCI.get(d, []):
                if g in self.loci:
                    tgt[i, self.loci.index(g)] = 1.0
            a = ACTIVATOR.get(d)
            if a in self.loci:
                act[i, self.loci.index(a)] = 1.0
        self.register_buffer("is_target", torch.as_tensor(tgt))
        self.register_buffer("is_activator", torch.as_tensor(act))

        self.drug_code = DrugCode(drug_fields.d_feat, drug_code, drug_hidden, ef_dropout)
        n_theta = self.d_site * self.h + self.h + self.h + 1
        self.n_theta = n_theta
        self.w_base = nn.Parameter(torch.zeros(n_theta))
        with torch.no_grad():                      # the shared scorer, sanely scaled
            self.w_base[:self.d_site * self.h].normal_(0.0, (1.0 / self.d_site) ** 0.5)
            self.w_base[-(self.h + 1):-1].normal_(0.0, (1.0 / self.h) ** 0.5)
            # The hazards of an isolate's sites ADD, so the output bias must
            # start well negative or the sum saturates the link. At zero the
            # per-site hazard is softplus(0) = 0.69 and a typical isolate with
            # ~45 changed sites reaches Lambda = 27, i.e. P(S) = 1e-12 for
            # everything, a flat loss and no gradient. softplus(-4) = 0.018
            # puts a 45-site isolate at Lambda = 0.8 instead.
            self.w_base[-1] = SCORE_BIAS
        self.hyper = nn.Linear(drug_code, n_theta)
        nn.init.zeros_(self.hyper.weight)          # starts drug-agnostic, exactly
        nn.init.zeros_(self.hyper.bias)
        self.base_hazard = nn.Linear(drug_code, 1)
        nn.init.zeros_(self.base_hazard.weight)
        nn.init.constant_(self.base_hazard.bias, -2.0 if out_bias is None else float(out_bias))

        self.config = dict(arch="effectfield", loci=self.loci, drugs=self.drugs,
                           d_site=self.d_site, site_hidden=self.h, drug_code=drug_code,
                           drug_hidden=drug_hidden, ef_dropout=ef_dropout,
                           n_theta=n_theta, ann_fields=list(ann_names),
                           drug_fields=drug_fields.config(), out_bias=out_bias)

    # ---- pieces ------------------------------------------------------------
    def drug_vectors(self, drug_idx=None):
        return self.drug_code(self.U if drug_idx is None else self.U[drug_idx])

    def theta(self, u):
        """(n_q, n_theta) the generated scorer, as base + a drug-specific delta."""
        return self.w_base.unsqueeze(0) + self.hyper(u)

    def site_vectors(self, feat, coord, valid, site_pos, n_occ, drug_idx=None):
        """(B, L, V, 29) drug-independent part, (B, n_q, L, V, 3) drug part."""
        cont = iv.site_cont(feat, coord, valid, n_occ, self.kept)
        res = self.res_proj(iv.site_identity(feat))
        ann = self.ann_proj(self.ann).view(1, self.n_loci, 1, -1)
        a = torch.cat([cont, res, ann.expand(*cont.shape[:-1], iv.SITE_ANN_D)], dim=-1)

        pr = iv.proximity(self.prox, site_pos, drug_idx)          # (B, n_q, L, V)
        tg = self.is_target if drug_idx is None else self.is_target[drug_idx]
        ac = self.is_activator if drug_idx is None else self.is_activator[drug_idx]
        B, n_q, L, V = pr.shape
        d = torch.stack([pr,
                         tg.view(1, n_q, L, 1).expand(B, n_q, L, V),
                         ac.view(1, n_q, L, 1).expand(B, n_q, L, V)], dim=-1)
        return a * valid.unsqueeze(-1).to(a.dtype), d

    def hazards(self, feat, coord, valid, site_pos, n_occ, drug_idx=None):
        """(B, n_q, L, V) the per-site hazard. The interpretable output: for any
        drug this is a per-variant effect, so it can be enumerated into a
        predicted catalogue -- including for a drug with no training rows."""
        u = self.drug_vectors(drug_idx)
        th = self.theta(u)
        n_q, dS, h = th.shape[0], self.d_site, self.h
        W1 = th[:, :dS * h].view(n_q, dS, h)
        b1 = th[:, dS * h:dS * h + h]
        W2 = th[:, dS * h + h:dS * h + 2 * h]
        b2 = th[:, -1]

        a, d = self.site_vectors(feat, coord, valid, site_pos, n_occ, drug_idx)
        n_ind = a.shape[-1]
        z = (torch.einsum("blvc,qch->bqlvh", a, W1[:, :n_ind])
             + torch.einsum("bqlvc,qch->bqlvh", d, W1[:, n_ind:])
             + b1.view(1, n_q, 1, 1, h))
        s = torch.einsum("bqlvh,qh->bqlv", F.gelu(z), W2) + b2.view(1, n_q, 1, 1)
        return F.softplus(s) * valid.unsqueeze(1).to(s.dtype)

    def forward(self, feat, coord, valid, site_pos, n_occ, drug_idx=None):
        """(B, n_q) logits, one per (isolate, selected drug) pair."""
        lam = self.hazards(feat, coord, valid, site_pos, n_occ, drug_idx)
        u = self.drug_vectors(drug_idx)
        lam0 = F.softplus(self.base_hazard(u)).squeeze(-1)          # (n_q,)
        total = lam.sum(dim=(2, 3)) + lam0.unsqueeze(0)
        total = total.clamp(LAM_MIN, LAM_MAX)
        # P(S) = exp(-total). logit(P(S)) = -total - log(1 - exp(-total)),
        # written through expm1 so small `total` does not lose every digit.
        return -total - torch.log((-torch.expm1(-total)).clamp_min(1e-12))
