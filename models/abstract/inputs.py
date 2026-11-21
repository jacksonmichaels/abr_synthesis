"""Three views of the same tokens, one per abstract model.

The three designs share their INPUT and nothing else. They read the same
TokenSet that LocusFusion and DrugFusion read, through the same `Data` class
and the same split files, so a difference between them is a difference of
architecture rather than of data. What each one is handed:

    site view     (effectfield)  per changed site: 32 numbers, 3 of them
                                 drug-dependent. Built per batch from `feat`,
                                 not materialised, since the full array would
                                 be ~330 MB.
    burden view   (graph)        per gene: 8 numbers, drug-INDEPENDENT by
                                 design -- the drug conditions through
                                 messages, so the node features must not
                                 already know which drug is asking.
    event view    (metric)       per isolate: a sparse set of (locus, column,
                                 residue) events over a vocabulary fit on the
                                 fold's training rows.

Channel layout is models/locusfusion/layout.py; nothing here re-derives it.
"""
import numpy as np
import torch

from models.locusfusion.layout import DIST_MISSING, SLOTS

#: site view: the drug-independent continuous fields, in order
SITE_CONT = ("syn", "missense", "nonsense", "other",
             "d_mw", "d_pi", "d_hydro",
             "phase0", "phase1", "phase2",
             "is_regulatory", "is_coding", "log_coord", "occ_frac", "log_n_occ")
#: site view: what the identity block (residue one-hot + the isolate's base)
#: and the gene annotation are projected to
SITE_RES_D, SITE_ANN_D = 6, 8
#: site view: width of the identity block before projection, 23 residues + the
#: 6 nucleotide channels. The base matters because a PROMOTER token has no
#: residue, no consequence and no d_bio: without it, every promoter variant at
#: one column looks the same, and inhA -15C>T is among the most important
#: resistance variants in the cohort.
SITE_IDENT = 23 + 6
#: metric view: residue codes 0..22, then 23 + the nucleotide channel for a
#: token that reads no residue. Shared by event_ids and event_annotation.
CODE_BASE = 23 + 6
#: site view: the drug-dependent fields, appended last
SITE_DRUG = ("proximity", "is_target", "is_activator")
SITE_D = len(SITE_CONT) + SITE_RES_D + SITE_ANN_D + len(SITE_DRUG)      # 32

#: burden view: what a gene node carries from the isolate
BURDEN = ("n_missense", "n_nonsense", "n_other", "max_d_bio", "mean_d_bio",
          "log_n_occ", "occ_frac", "n_regulatory")


def site_cont(feat, coord, valid, n_occ, kept):
    """(B, L, V, 15) the drug-independent continuous site fields.

    Everything is a slice or a reduction of what the tokenizer already wrote,
    so nothing here can disagree with the token layout.
    """
    cs, ce = SLOTS["consequence"]
    ds, de = SLOTS["d_bio"]
    ps, pe = SLOTS["phase"]
    rs, re_ = SLOTS["regulatory"]
    B, L, V, _ = feat.shape
    reg = feat[..., rs:re_].sum(-1, keepdim=True).clamp(0, 1)
    cons = feat[..., cs:ce]
    coding = cons.sum(-1, keepdim=True).clamp(0, 1)
    occ = (n_occ.float() / kept.clamp_min(1).float()).unsqueeze(-1).unsqueeze(-1)
    logn = torch.log1p(n_occ.float()).unsqueeze(-1).unsqueeze(-1)
    x = torch.cat([
        cons,                                             # 4
        feat[..., ds:de],                                 # 3
        feat[..., ps:pe],                                 # 3
        reg, coding,                                      # 2
        # SIGNED: the tokenizer gives promoter columns NEGATIVE codons
        # ((arange(L) - L)/3), so abs() would map a promoter at -15 and codon
        # +15 onto the same number and make the model recover the direction
        # through the is_regulatory flag for no reason.
        (torch.sign(coord) * torch.log1p(coord.abs())).unsqueeze(-1),
        occ.expand(B, L, V, 1), logn.expand(B, L, V, 1),  # 2
    ], dim=-1)
    return x * valid.unsqueeze(-1).to(x.dtype)


def site_identity(feat):
    """(B, L, V, 29) what the site now reads: the residue one-hot, plus the
    isolate's nucleotide.

    The nucleotide is `dna` OR `regulatory` -- a token is either in the
    promoter window or in the gene record, never both, so summing them picks
    whichever applies. Without it a promoter token carries no identity at all
    (no residue, no consequence, no d_bio), and every promoter variant at one
    column collapses onto the same input.
    """
    rs, re_ = SLOTS["residue"]
    ds, de = SLOTS["dna"]
    gs, ge = SLOTS["regulatory"]
    base = feat[..., ds:de] + feat[..., gs:ge]
    return torch.cat([feat[..., rs:re_], base], dim=-1)


def proximity(prox, site_pos, drug_idx=None):
    """(B, n_q, L, V) exp(-d/10 A) to each selected drug's binding site.

    `prox` is models.locusfusion.network.proximity_table's buffer,
    (n_drugs, L, P+1), indexed by the token's `site_pos`; column P is the
    'no position' slot. DIST_MISSING where the drug has no site on that locus.
    """
    tab = prox if drug_idx is None else prox[drug_idx]
    P = tab.shape[-1] - 1
    idx = site_pos.long()
    idx = torch.where(idx < 0, torch.full_like(idx, P), idx.clamp(max=P))
    B, L, V = idx.shape
    li = torch.arange(L, device=idx.device).view(1, L, 1).expand(B, L, V)
    # (n_q, L, P+1) -> gather per (locus, position) for every query drug
    out = tab[:, li, idx]                                  # (n_q, B, L, V)
    return out.permute(1, 0, 2, 3).contiguous()


def burden_view(ts):
    """(N, L, 8) per-gene burden from the isolate, drug-independent.

    This is design 2's standing bet: eight numbers per gene in place of
    LocusFusion's 16 tokens of 60 channels. If the graph misses v5_fixed on
    rifampicin and isoniazid -- where one codon decides -- this summary is why.
    """
    cs, ce = SLOTS["consequence"]
    ds, de = SLOTS["d_bio"]
    rs, re_ = SLOTS["regulatory"]
    feat, valid = ts.feat, ts.valid
    v = valid[..., None].astype(np.float32)
    cons = feat[..., cs:ce] * v
    dbio = np.abs(feat[..., ds:de]).max(-1) * valid
    nv = valid.sum(-1).astype(np.float32)
    reg = ((feat[..., rs:re_].sum(-1) > 0) & valid).sum(-1).astype(np.float32)
    kept = np.asarray(ts.kept, np.float32).clip(1)
    out = np.stack([
        cons[..., 1].sum(-1), cons[..., 2].sum(-1), cons[..., 3].sum(-1),
        dbio.max(-1),
        dbio.sum(-1) / np.clip(nv, 1, None),
        np.log1p(ts.n_occ.astype(np.float32)),
        ts.n_occ.astype(np.float32) / kept[None, :],
        reg,
    ], axis=-1).astype(np.float32)
    return out


def event_ids(ts):
    """(N, L, V) int64 event keys, -1 where the slot is padding.

    An event is (locus, reference column, the residue the codon now reads) --
    what changed and to what, which is the grain a clinician reads a catalogue
    at. Two isolates carrying the same codon change carry the same event.
    """
    rs, re_ = SLOTS["residue"]
    ds, de = SLOTS["dna"]
    gs, ge = SLOTS["regulatory"]
    res = ts.feat[..., rs:re_]
    code = res.argmax(-1).astype(np.int64)
    # a token with no residue (promoter, rRNA) is keyed by its NUCLEOTIDE, not
    # by a single "non-coding" code: otherwise every promoter variant at one
    # column is the same event whatever base it carries
    none = res.sum(-1) == 0
    base = (ts.feat[..., ds:de] + ts.feat[..., gs:ge]).argmax(-1).astype(np.int64)
    code = np.where(none, 23 + base, code)
    col = np.rint(ts.coord * 3.0).astype(np.int64) + 100_000
    L = ts.feat.shape[1]
    li = np.arange(L, dtype=np.int64).reshape(1, L, 1)
    key = (li * 1_000_000 + col) * CODE_BASE + code
    key[~ts.valid] = -1
    return key


def event_matrix(ts, train_rows, min_count=2, max_events=8192):
    """(N, E) float32 indicator matrix over an event vocabulary.

    The vocabulary is fit on `train_rows` ONLY and keeps events carried by at
    least `min_count` of them. An event in exactly one training isolate cannot
    contribute to the similarity between any two isolates, so dropping it
    costs nothing and keeps the matrix dense-able.

    Returns (X, vocab_keys, info).
    """
    key = event_ids(ts)
    tr = key[train_rows]
    vals, counts = np.unique(tr[tr >= 0], return_counts=True)
    keep = vals[counts >= min_count]
    order = np.argsort(-counts[counts >= min_count])
    keep = keep[order][:max_events]
    keep = np.sort(keep)
    # vectorised: searchsorted into the sorted vocabulary, then scatter. A
    # python loop here is 5.5M dict lookups and takes minutes.
    N = key.shape[0]
    flat = key.reshape(N, -1)
    rows = np.repeat(np.arange(N), flat.shape[1])
    vals_f = flat.ravel()
    ok = vals_f >= 0
    rows, vals_f = rows[ok], vals_f[ok]
    pos = np.searchsorted(keep, vals_f)
    pos_ok = (pos < len(keep)) & (keep[pos.clip(max=len(keep) - 1)] == vals_f)
    X = np.zeros((N, len(keep)), np.float32)
    X[rows[pos_ok], pos[pos_ok]] = 1.0

    info = {"n_events_total": int(len(vals)), "n_events_kept": int(len(keep)),
            "min_count": int(min_count), "max_events": int(max_events),
            "mean_events_per_isolate": float(X.sum(1).mean())}
    return X, keep, info


def event_annotation(ts, keep, ann_table, loci, counts=None):
    """(E, 12) what each event in the vocabulary IS, for the metric's bilinear
    form. Annotation only -- no phenotype, no catalogue grade, nothing fit to
    this cohort beyond the event's own training frequency.
    """
    locus_of = (keep // (1_000_000 * CODE_BASE)).astype(int)
    code = (keep % CODE_BASE).astype(int)
    if counts is None:
        # one pass, not one pass per event: `(key == k).sum()` over 8,192
        # events would be 45 billion comparisons.
        key = event_ids(ts)
        flat = key.ravel()
        flat = flat[flat >= 0]
        pos = np.searchsorted(keep, flat)
        ok = (pos < len(keep)) & (keep[pos.clip(max=len(keep) - 1)] == flat)
        counts = np.bincount(pos[ok], minlength=len(keep)).astype(np.float32)
    counts = np.asarray(counts, np.float32)

    ann = np.stack([ann_table[l] for l in loci])           # (L, 39)
    # the three annotation groups that mean something at the event grain
    ec1 = ann[:, 0:7]
    ess = ann[:, -7:]
    E = np.zeros((len(keep), 12), np.float32)
    E[:, 0] = (code < 20).astype(np.float32)               # reads a residue
    E[:, 1] = (code == 20).astype(np.float32)              # STOP
    E[:, 2] = ((code == 21) | (code == 22)).astype(np.float32)   # deleted / unreadable
    E[:, 3] = (code >= 23).astype(np.float32)              # non-coding, keyed by base
    E[:, 4:7] = ec1[locus_of][:, [0, 1, 2]]                # EC 1 / 2 / 3
    E[:, 7:10] = ess[locus_of][:, [0, 3, 6]]               # ES / NE / none
    E[:, 10] = np.log1p(counts) / 10.0
    E[:, 11] = 1.0                                         # intercept
    return E
