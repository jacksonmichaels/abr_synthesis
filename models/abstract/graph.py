"""Design 2 -- Mechanism Graph.

The drug is a node. Everything we know about genes that did not come from this
cohort -- the Kresse interaction screen, EC numbers, functional categories,
essentiality, binding-site structures -- is the wiring, and a prediction is a
message-passing computation that starts at the drug node and comes back to it.

    nodes    19 gene nodes | 23 annotation nodes | 1 drug node   = 43
    edges    target     drug  -> gene   (DRUG_TO_LOCI)
             proximity  drug  -> gene   (closest binding-site residue)
             membership gene  -> annotation (EC level-2, category, essentiality)
             interaction gene <-> gene  (Kresse GI, as a sign-free magnitude)
    rounds   3 relational updates at width 32, readout on the drug node

Every relation is symmetrised, so a message that reaches a gene from the drug
can come back: without the return path the drug node would end where it
started. The interaction edges enter as |gi| -- both signs of a genetic
interaction mean "these genes interact", so a negative score must never
subtract attention. That rule is the one carried over from the GI design note.

There is no drug-free stage anywhere in this computation. A gene node's state
after round 1 already depends on which drug is asking, which is the structural
property arms A0-A5 of DrugFusion do not have.

What a gene node carries from the isolate is 8 numbers (inputs.BURDEN), and
that is this design's bet. LocusFusion's measured strength is single-codon
resolution; a burden count cannot represent it. If this misses v5_fixed on
rifampicin and isoniazid, the summary is the reason and the design is wrong as
specified rather than undertrained.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import bigtb as tb
from models.abstract import inputs as iv
from models.drugfusion.representations import gene_annotation

GR_DEFAULTS = {"d_node": 32, "rounds": 3, "gr_dropout": 0.1, "readout_hidden": 64}
RELATIONS = ("target", "proximity", "membership", "interaction")


def annotation_nodes(loci):
    """(n_annotation, ), and the (L, n_annotation) membership matrix.

    One node per EC level-2 class, Mycobrowser functional category and
    DeJesus essentiality call that the gene universe actually uses. These are
    what an unseen drug travels through: it has no edge to a gene it never
    targeted, but it reaches one through the class they share.
    """
    table, names, vocab = gene_annotation(loci)
    groups = [("ec2", "ec2:"), ("category", "cat:"), ("essential", "ess:")]
    cols, labels = [], []
    for key, prefix in groups:
        for v in vocab[key]:
            name = f"{prefix}{v}"
            if name in names:
                cols.append(names.index(name))
                labels.append(name)
    M = np.stack([table[l] for l in loci])[:, cols].astype(np.float32)
    return labels, M


def drug_gene_edges(drugs, loci, distances=None):
    """(n_drugs, L) target and proximity edge weights."""
    tgt = np.zeros((len(drugs), len(loci)), np.float32)
    prx = np.zeros((len(drugs), len(loci)), np.float32)
    for i, d in enumerate(drugs):
        for g in tb.DRUG_TO_LOCI.get(d, []):
            if g in loci:
                tgt[i, loci.index(g)] = 1.0
        for j, g in enumerate(loci):
            dd = (distances or {}).get((d, g))
            if dd is None:
                continue
            dd = np.asarray(dd, float)
            dd = dd[np.isfinite(dd)]
            if dd.size:
                prx[i, j] = float(np.exp(-dd.min() / 10.0))
    return tgt, prx


class MechanismGraphNet(nn.Module):
    """One logit per (isolate, drug) pair, read off the drug node."""

    def __init__(self, loci, drugs, drug_fields, distances=None, gi=None,
                 d_node=32, rounds=3, gr_dropout=0.1, readout_hidden=64,
                 out_bias=None):
        super().__init__()
        self.loci, self.drugs = list(loci), [d.upper() for d in drugs]
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        L, n_q = len(self.loci), len(self.drugs)
        self.n_loci, self.d = L, int(d_node)
        self.rounds = int(rounds)

        labels, M = annotation_nodes(self.loci)
        A = len(labels)
        self.n_ann, self.n_nodes = A, L + A + 1
        self.drug_slot = L + A

        tgt, prx = drug_gene_edges(self.drugs, self.loci, distances)
        gi = np.zeros((L, L), np.float32) if gi is None else np.asarray(gi, np.float32)
        if gi.shape != (L, L):
            raise ValueError(f"gi is {gi.shape}, want {(L, L)}")
        if not np.isfinite(gi).all():
            raise ValueError("gi has non-finite cells; zero unmeasured pairs first "
                             "(modalities.gene_interaction.load)")
        np.fill_diagonal(gi, 0.0)

        # one (n_q, n_nodes, n_nodes) adjacency per relation, row-normalised and
        # symmetrised. Built once: nothing here depends on the isolate.
        Adj = np.zeros((len(RELATIONS), n_q, self.n_nodes, self.n_nodes), np.float32)
        for q in range(n_q):
            Adj[0, q, self.drug_slot, :L] = tgt[q]
            Adj[1, q, self.drug_slot, :L] = prx[q]
            Adj[2, q, :L, L:L + A] = M
            Adj[3, q, :L, :L] = np.abs(gi)              # sign-free, by the GI rule
        Adj = Adj + Adj.transpose(0, 1, 3, 2)           # the return path
        deg = Adj.sum(-1, keepdims=True)
        Adj = Adj / np.clip(deg, 1e-6, None)
        self.register_buffer("adj", torch.as_tensor(Adj))
        self.register_buffer("U", torch.as_tensor(np.asarray(drug_fields.X, np.float32)))
        self.register_buffer("gi_used", torch.as_tensor(np.abs(gi)))

        self.node_enc = nn.Linear(len(iv.BURDEN), self.d)
        self.ann_emb = nn.Embedding(A, self.d)
        nn.init.trunc_normal_(self.ann_emb.weight, std=0.02)
        self.drug_enc = nn.Linear(drug_fields.d_feat, self.d)
        self.self_w = nn.ModuleList(nn.Linear(self.d, self.d) for _ in range(self.rounds))
        self.rel_w = nn.ModuleList(
            nn.ModuleList(nn.Linear(self.d, self.d, bias=False) for _ in RELATIONS)
            for _ in range(self.rounds))
        self.norms = nn.ModuleList(nn.LayerNorm(self.d) for _ in range(self.rounds))
        self.drop = nn.Dropout(gr_dropout)
        self.read1 = nn.Linear(self.d, readout_hidden)
        self.read_out = nn.Linear(readout_hidden, 1)
        if out_bias is not None:
            with torch.no_grad():
                self.read_out.bias.fill_(float(out_bias))

        self.config = dict(arch="mechanism_graph", loci=self.loci, drugs=self.drugs,
                           d_node=self.d, rounds=self.rounds, gr_dropout=gr_dropout,
                           readout_hidden=readout_hidden, relations=list(RELATIONS),
                           annotation_nodes=labels, n_nodes=self.n_nodes,
                           gi_nonzero=int((np.abs(gi) > 0).sum()),
                           drug_fields=drug_fields.config(), out_bias=out_bias)

    def forward(self, burden, drug_idx=None):
        """burden: (B, L, 8) -> (B, n_q) logits."""
        B = burden.shape[0]
        adj = self.adj if drug_idx is None else self.adj[:, drug_idx]
        n_q = adj.shape[1]
        U = self.U if drug_idx is None else self.U[drug_idx]

        H = burden.new_zeros(B, n_q, self.n_nodes, self.d)
        H[:, :, :self.n_loci] = self.node_enc(burden).unsqueeze(1)
        H[:, :, self.n_loci:self.drug_slot] = self.ann_emb.weight.view(1, 1, self.n_ann, -1)
        H[:, :, self.drug_slot] = self.drug_enc(U).unsqueeze(0)

        for r in range(self.rounds):
            msg = self.self_w[r](H)
            for k in range(len(RELATIONS)):
                msg = msg + self.rel_w[r][k](
                    torch.einsum("qij,bqjd->bqid", adj[k], H))
            H = self.norms[r](H + self.drop(F.gelu(msg)))
        return self.read_out(F.relu(self.read1(H[:, :, self.drug_slot]))).squeeze(-1)
