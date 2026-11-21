"""Design 3 -- Conditional Metric.

No network on either side. An isolate is a sparse set of events; a drug sets
how much each kind of event counts; the prediction is a weighted vote of the
training pairs that come out nearest.

    w_d(e)   = exp( phi(e) . (M psi_d) )          phi: 12 event fields
    sim(i,j) = <x_i, x_j>_{w_d} / sqrt(...)       weighted cosine over events
    P(S|i,d) = sum_j softmax(beta sim(i,j))_j y_{j,d}

What is fitted is a 12x12 bilinear form and one temperature -- 145 numbers
against DrugFusion's 881,537. The drug conditions extraction in the most
literal sense available: under rifampicin two isolates are near when they
share rpoB events, under isoniazid the same two may be far apart. Same input,
different measurement.

Its job in the set is to be the cheap falsifier. If 145 numbers tie the big
model, the "smallest model that keeps performance" goal is already answered
and the framing of the project changes -- and it costs CPU-minutes to find out.

Two things make it fail, and both are informative. Co-resistance is worst
here by construction: an MDR isolate's nearest neighbours are MDR isolates,
so the susceptible-subset control is the primary result, not an appendix. And
the lineage-holdout split is adversarial for a nearest-neighbour method on
purpose -- if this holds up under it, the signal is mechanistic; if it
collapses while the networks do not, that is the cleanest measurement we have
of how much of our AUC is phylogenetic.

The bank is the FOLD'S TRAINING ROWS and nothing else. A query row that is
itself in the bank is excluded from its own vote (`exclude`), or the
training objective would be a lookup.
"""
import numpy as np
import torch
import torch.nn as nn

from common import bigtb as tb

MET_DEFAULTS = {"beta": 8.0, "met_dropout": 0.0}
#: the exponent of w_d is clamped: one runaway event weight would otherwise
#: take the whole softmax
W_CLAMP = 6.0
P_EPS = 1e-6


def drug_psi(drug_fields):
    """(n_drugs, 12) the drug side of the bilinear form.

    Twelve numbers, not fifty-four: this design has 145 parameters in total,
    so the drug axis has to be narrow or the form would be the model.
    """
    cls = drug_fields.block("class")                        # 8
    pro = drug_fields.block("prodrug")                      # 1
    chem = drug_fields.block("chemistry")                   # 6, z-scored; take MW
    n_t = np.array([[len(tb.DRUG_TO_LOCI.get(d, [])) / 3.0] for d in drug_fields.drugs],
                   np.float32)
    ones = np.ones((len(cls), 1), np.float32)
    return np.concatenate([cls, pro, chem[:, :1], n_t, ones], axis=1).astype(np.float32)


class ConditionalMetricNet(nn.Module):
    """Weighted-vote predictor over a fixed bank of training rows."""

    def __init__(self, event_ann, drug_fields, drugs, beta=8.0, met_dropout=0.0,
                 vocab_info=None):
        super().__init__()
        self.drugs = [d.upper() for d in drugs]
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        E = np.asarray(event_ann, np.float32)
        psi = drug_psi(drug_fields)
        self.register_buffer("E", torch.as_tensor(E))               # (n_events, 12)
        self.register_buffer("psi", torch.as_tensor(psi))           # (n_drugs, 12)
        self.M = nn.Parameter(torch.zeros(E.shape[1], psi.shape[1]))
        self.log_beta = nn.Parameter(torch.tensor(float(np.log(beta))))
        self.bank_X = None
        self.bank_Y = None
        self.config = dict(arch="conditional_metric", drugs=self.drugs,
                           n_event_fields=int(E.shape[1]), n_drug_fields=int(psi.shape[1]),
                           n_params=int(self.M.numel() + 1), beta_init=float(beta),
                           vocab=dict(vocab_info or {}),
                           drug_fields=drug_fields.config())

    # ---- the bank ----------------------------------------------------------
    def set_bank(self, X, Y):
        """X: (n_bank, n_events) float32 on device; Y: (n_bank, n_drugs)."""
        self.bank_X, self.bank_Y = X, Y

    def event_weights(self, drug_idx=None):
        """(n_q, n_events) w_d. The readable output of this design: for any
        drug, which kinds of event it counts."""
        psi = self.psi if drug_idx is None else self.psi[drug_idx]
        return torch.exp((self.E @ (self.M @ psi.t())).clamp(-W_CLAMP, W_CLAMP)).t()

    def forward(self, Xq, drug_idx=None, exclude=None):
        """Xq: (B, n_events) -> (B, n_q) logits of P(susceptible).

        `exclude` is (B,) bank positions to drop from each query's own vote,
        -1 where the query is not in the bank.
        """
        if self.bank_X is None:
            raise RuntimeError("call set_bank() before forward()")
        W = self.event_weights(drug_idx)                             # (n_q, E)
        cols = range(len(self.drugs)) if drug_idx is None else drug_idx.tolist()
        beta = torch.exp(self.log_beta)
        out = []
        for qi, col in enumerate(cols):
            w = W[qi]
            y = self.bank_Y[:, col]
            ok = y >= 0
            if int(ok.sum()) == 0:                 # no labelled bank row for this drug
                out.append(Xq.new_zeros(Xq.shape[0]))
                continue
            Xb = self.bank_X[ok]
            yb = y[ok]
            A = Xq * w
            S = A @ Xb.t()                                           # (B, n_bank)
            nq = (Xq * w).sum(1).clamp_min(1e-6).sqrt()
            nb = (Xb * w).sum(1).clamp_min(1e-6).sqrt()
            sim = S / (nq.unsqueeze(1) * nb.unsqueeze(0) + 1e-8)
            if exclude is not None:
                # a query that sits in the bank must not vote for itself
                pos = torch.nonzero(ok).squeeze(1)
                remap = torch.full((self.bank_X.shape[0],), -1, dtype=torch.long,
                                   device=Xq.device)
                remap[pos] = torch.arange(len(pos), device=Xq.device)
                ex = torch.where(exclude >= 0, remap[exclude.clamp_min(0)],
                                 torch.full_like(exclude, -1))
                hit = ex >= 0
                if bool(hit.any()):
                    sim[torch.nonzero(hit).squeeze(1), ex[hit]] = -1e4
            p = (torch.softmax(beta * sim, dim=1) * yb.unsqueeze(0)).sum(1)
            p = p.clamp(P_EPS, 1 - P_EPS)
            out.append(torch.log(p) - torch.log1p(-p))
        return torch.stack(out, dim=1)
