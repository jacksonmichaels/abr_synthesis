"""
Drug representations: the swappable input side of DrugFusion.

The drug representation is expected to keep changing, so it lives behind one
interface and is chosen by name (`--drug-repr`). Everything downstream — the
six insertion arms, the training loop, the held-out-drug machinery — consumes
only what `DrugRepr` exposes and never the feature table directly.

    name      kind     per drug                              held-out drug
    ------    ------   -----------------------------------   -------------
    onehot    vector   one dimension per trained drug        IMPOSSIBLE
    vector    vector   the 64-dim feature vector, 7 blocks   via class/pathway/chemistry
    genes     tokens   one token per target gene, plus a     via gene ANNOTATION
                       chemistry token and a class token
    genes_
    dense     dense_   one token per target gene, NOTHING    via gene ANNOTATION
              tokens   else; class and chemistry become a
                       drug context term added to every
                       token. THE DEFAULT (`--drug-repr`).

`genes_dense_id` adds a gene-identity embedding; `genes_min` and
`genes_min_frac` drop the fields that mostly re-encode gene identity
(`MIN_DROP`); `genes_dense_norole` drops the two role flags (`ROLE_DROP`).
All five come out of `dense_gene_repr`.

Three kinds, one interface:

  kind="vector"  X is (n_drugs, d_feat); `spans` gives each block's columns, so
                 the tower can put one linear layer per block.
  kind="tokens"  X is (n_drugs, n_tokens, d_tok) with a boolean `mask` and an
                 integer `types` per token. Padding is masked, never zero-mixed.
  kind="dense_   the model reads `cat` (int field indices), `cont`, `ctx_cat`
       tokens"   and `ctx_cont` instead of X, and sums learned embeddings rather
                 than projecting a sparse layout. X survives as the readable
                 one-hot view for cosine, audits and figures only.

**Why `genes` is the representation to beat.** `vector` carries its targets as
19 one-hot dimensions, i.e. gene *identity*. A held-out drug whose target was
never trained on contributes nothing through such a dimension. A gene token
instead carries what *kind* of gene the target is — EC class, functional
category, essentiality, how close the drug binds — all of which are shared with
trained genes, so an unseen target still lands somewhere meaningful. Chemistry
rides as its own token because it is the only block that separates two drugs
with the same target (levofloxacin and moxifloxacin), and 44 mostly-binary
annotation dimensions would otherwise swamp 6 standardised ones.

Every field is prior knowledge — gene annotation, published structures, PubChem
descriptors — so it is defined for a drug with no training rows. Mycobrowser's
`Drug Resistance Mutations` column is never read; neither is any WHO variant
grade. Gene Ontology is deliberately not used: `GO:0046677` ("response to
antibiotic") sits on 8 of the 19 loci and is close enough to curated resistance
knowledge to be worth refusing.

Continuous fields are z-scored on the TRAINING drugs only (`fit_drugs`), so a
held-out drug never reaches the scaler.
"""
import csv
from pathlib import Path

import numpy as np

from common import bigtb as tb
from common import paths
from modalities.loader import LOCI_19
from models.drugfusion import features as ft

MYCOBROWSER = Path(paths.GF_REFS) / "mycobrowser" / "H37Rv_r5.txt"
ESSENTIALITY = Path(paths.GF_REFS) / "essentiality" / "dejesus_S3_orf_essentiality.tsv"

#: EC top-level classes, fixed by the EC scheme itself rather than by our genes
EC_CLASSES = ("1", "2", "3", "4", "5", "6", "7")
#: DeJesus final calls, the order GenomeFusion's locus features already use
ESSENTIAL_CALLS = ("ES", "ESD", "GD", "NE", "GA", "Uncertain")
TOKEN_TYPES = ("gene", "chem", "class")
#: binding-site distance summaries: proximity at the closest residue, and the
#: fraction of residues within 8 A. Both already bounded, so neither is scaled.
DIST_LENGTH = 10.0
NEAR_A = 8.0


def _mycobrowser_rows(genes):
    want, out = set(genes), {}
    with open(MYCOBROWSER) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = (r.get("Name") or "").strip()
            if n in want:
                out[n] = r
    return out


def _essentiality():
    out = {}
    with open(ESSENTIALITY, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            tag = (r.get("ORF ID") or "").strip()
            if tag:
                out[tag.lower()] = (r.get("Final Call") or "").strip()
    return out


def gene_annotation(universe=LOCI_19):
    """Per-gene annotation over a fixed gene universe.

    Returns (table, names, vocab): `table` maps gene -> float vector, `names`
    labels its columns, and `vocab` records the EC levels found, which belong in
    the checkpoint because they are fit to `universe` and a different gene set
    would give different widths.

    Fields: EC class / level-2 / level-3 (hierarchical, so an unseen target
    shares its first level with every trained enzyme of the same class), the
    7-way Mycobrowser functional category (which every gene has, and which
    carries the six genes with no EC: eis, ethR, rpsL, rrl, rrs, tlyA), and the
    DeJesus essentiality call.
    """
    universe = list(universe)
    rows, ess = _mycobrowser_rows(universe), _essentiality()
    ec_raw = {g: (rows[g].get("Enzyme Classification") or "").split(",")[0].strip()
              for g in universe if g in rows}
    lvl = lambda v, n: ".".join(v.split(".")[:n]) if v else ""     # noqa: E731
    ec2 = sorted({lvl(v, 2) for v in ec_raw.values() if v})
    ec3 = sorted({lvl(v, 3) for v in ec_raw.values() if v})
    cats = sorted({(rows[g].get("Functional_Category") or "").strip()
                   for g in universe if g in rows})
    vocab = {"ec1": list(EC_CLASSES), "ec2": ec2, "ec3": ec3, "category": cats,
             "essential": list(ESSENTIAL_CALLS), "genes": universe}
    names = ([f"ec1:{c}" for c in EC_CLASSES] + [f"ec2:{c}" for c in ec2]
             + [f"ec3:{c}" for c in ec3] + [f"cat:{c}" for c in cats]
             + [f"ess:{c}" for c in ESSENTIAL_CALLS] + ["ess:none"])
    table = {}
    for g in universe:
        v = np.zeros(len(names), np.float32)
        r = rows.get(g)
        if r is None:
            table[g] = v
            continue
        o = 0
        e = ec_raw.get(g, "")
        if e:
            v[o + EC_CLASSES.index(e.split(".")[0])] = 1
        o += len(EC_CLASSES)
        if e and lvl(e, 2) in ec2:
            v[o + ec2.index(lvl(e, 2))] = 1
        o += len(ec2)
        if e and lvl(e, 3) in ec3:
            v[o + ec3.index(lvl(e, 3))] = 1
        o += len(ec3)
        c = (r.get("Functional_Category") or "").strip()
        if c in cats:
            v[o + cats.index(c)] = 1
        o += len(cats)
        call = ess.get((r.get("Locus") or "").strip().lower(), "")
        v[o + (ESSENTIAL_CALLS.index(call) if call in ESSENTIAL_CALLS
               else len(ESSENTIAL_CALLS))] = 1
        table[g] = v
    return table, names, vocab


def _distance_summary(distances, drug, gene):
    """(proximity at the closest residue, fraction of residues within 8 A,
    has-a-structure flag) for one (drug, gene) pair."""
    d = distances.get((drug, gene))
    if d is None:
        return 0.0, 0.0, 0.0
    d = np.asarray(d, float)
    finite = d[np.isfinite(d)]
    if not finite.size:
        return 0.0, 0.0, 0.0
    return (float(np.exp(-finite.min() / DIST_LENGTH)),
            float((finite <= NEAR_A).mean()), 1.0)


class DrugRepr:
    """What the model is handed. `kind` is "vector" or "tokens"."""

    def __init__(self, name, kind, drugs, X, *, spans=None, mask=None, types=None,
                 field_names=None, token_labels=None, scaler=None, vocab=None,
                 cat=None, cont=None, ctx_cat=None, ctx_cont=None, cat_sizes=None,
                 cat_names=None, cont_names=None, audit_mask=None):
        self.name, self.kind = name, kind
        self.drugs = list(drugs)
        self.index = {d: i for i, d in enumerate(self.drugs)}
        self.X = X
        self.spans = dict(spans or {})
        self.mask = mask
        self.types = types
        self.field_names = list(field_names or [])
        self.token_labels = token_labels or []
        self.scaler = dict(scaler or {})
        self.vocab = dict(vocab or {})
        # kind="dense_tokens": what the MODEL reads. `X` stays the readable
        # one-hot view, used for cosine, audits and figures, so the similarity
        # and held-out comparator code is identical across representations.
        self.cat = cat                  # (n_drugs, T, n_cat) int64 field indices
        self.cont = cont                # (n_drugs, T, n_cont) float32
        self.ctx_cat = ctx_cat          # (n_drugs,) int64 drug class
        self.ctx_cont = ctx_cont        # (n_drugs, n_chem) float32
        self.cat_sizes = list(cat_sizes or [])
        self.cat_names = list(cat_names or [])
        self.cont_names = list(cont_names or [])
        # `X` (the readable one-hot view) can have a different token count from
        # the model arrays -- `genes_dense` drops the chemistry and class tokens
        # but keeps the 5-slot view for figures -- so it carries its own mask.
        self.audit_mask = mask if audit_mask is None else audit_mask

    # geometry
    @property
    def d_feat(self):
        return int(self.X.shape[-1])

    @property
    def n_tokens(self):
        return int(self.X.shape[1]) if self.kind == "tokens" else 1

    def vector(self, drug):
        return self.X[self.index[drug.upper()]]

    def flat(self):
        """(n_drugs, -1) with padding zeroed: for figures and audits.

        Slot-ordered, so it is NOT a similarity space: two drugs with the same
        tokens in different slots look unrelated. Use `summary` for similarity.
        """
        if self.kind == "vector":
            return self.X
        return (self.X * self.audit_mask[..., None]).reshape(len(self.drugs), -1)

    def summary(self):
        """(n_drugs, d_feat): one vector per drug that does not depend on token
        order — the mean over a drug's valid tokens.

        Cosine over `flat` would be positional: amikacin (eis, rrs, chem, class)
        and kanamycin (rrs, chem, class) hold rrs in different slots and would
        look unrelated, which would then pick the wrong nearest trained drug for
        a held-out-drug baseline.
        """
        if self.kind == "vector":
            return self.X
        m = self.audit_mask
        n = m.sum(1, keepdims=True).clip(min=1)
        return (self.X * m[..., None]).sum(1) / n

    def cosine(self):
        F = self.summary()
        n = np.linalg.norm(F, axis=1, keepdims=True)
        return (F / np.where(n > 0, n, 1.0)) @ (F / np.where(n > 0, n, 1.0)).T

    def nearest(self):
        """{drug: (nearest other drug, cosine)} — the Stage-6 comparator."""
        S, out = self.cosine(), {}
        for i, d in enumerate(self.drugs):
            j = int(np.argmax(np.where(np.arange(len(self.drugs)) == i, -np.inf, S[i])))
            out[d] = (self.drugs[j], float(S[i, j]))
        return out

    def subset(self, drugs):
        rows = [self.index[d.upper()] for d in drugs]
        pick = lambda a: None if a is None else a[rows].copy()      # noqa: E731
        return DrugRepr(self.name, self.kind, [self.drugs[i] for i in rows],
                        self.X[rows].copy(),
                        spans=self.spans,
                        mask=None if self.mask is None else self.mask[rows].copy(),
                        types=None if self.types is None else self.types[rows].copy(),
                        field_names=self.field_names,
                        token_labels=[self.token_labels[i] for i in rows]
                        if self.token_labels else [],
                        scaler=self.scaler, vocab=self.vocab,
                        audit_mask=pick(self.audit_mask),
                        cat=pick(self.cat), cont=pick(self.cont),
                        ctx_cat=pick(self.ctx_cat), ctx_cont=pick(self.ctx_cont),
                        cat_sizes=self.cat_sizes, cat_names=self.cat_names,
                        cont_names=self.cont_names)

    def config(self):
        c = {"repr": self.name, "kind": self.kind, "drugs": self.drugs,
             "d_feat": self.d_feat, "n_tokens": self.n_tokens,
             "field_names": self.field_names,
             "spans": {b: [int(a), int(z)] for b, (a, z) in self.spans.items()},
             "vocab": self.vocab,
             "scaler": {k: [np.asarray(mu).tolist(), np.asarray(sd).tolist()]
                        for k, (mu, sd) in self.scaler.items()}}
        if self.mask is not None:
            c["tokens_per_drug"] = {d: int(self.mask[i].sum())
                                    for i, d in enumerate(self.drugs)}
        if self.kind == "dense_tokens":
            c.update(cat_names=self.cat_names, cat_sizes=self.cat_sizes,
                     cont_names=self.cont_names)
        return c


# ---- the representations ---------------------------------------------------
def _from_features(name, f):
    return DrugRepr(name, "vector", f.drugs, f.U, spans=f.spans,
                    field_names=[n for b in f.blocks
                                 for n in ft.block_feature_names().get(b, [b])],
                    scaler=f.scaler)


def vector_repr(drugs, blocks="all", fit_drugs=None, shuffle_seed=None):
    return _from_features("vector", ft.build(drugs, blocks=blocks, fit_drugs=fit_drugs,
                                             shuffle_seed=shuffle_seed))


def onehot_repr(drugs, **_):
    return _from_features("onehot", ft.onehot(drugs))


def gene_token_repr(drugs, drug_to_genes=None, universe=LOCI_19, fit_drugs=None,
                    shuffle_seed=None, gene_identity=False):
    """One token per target gene, plus a chemistry token and a class token.

    A token's width is shared across token types: each type writes its own
    field group and leaves the others at zero, so one linear layer reads every
    token and a token-type one-hot says which it is.

        [type 3] [gene annotation + flags + proximity] [chemistry 6] [class 8]

    `gene_identity=True` adds a one-hot over `universe` to the gene token, so a
    token says *which* gene as well as what kind of gene it is. It is off by
    default because identity is the field that cannot generalise: a gene that no
    trained drug targets leaves it all-zero, which is the case for at least one
    target of 8 of the 11 drugs, and for every target of ethambutol,
    pyrazinamide and rifampicin. It is worth turning on when the held-out drug
    shares its targets with a trained drug (kanamycin, levofloxacin,
    moxifloxacin), and for arm A4, whose drug-to-locus bias otherwise has to
    learn the gene-to-locus correspondence through annotation alone.
    """
    drugs = [d.upper() for d in drugs]
    g_map = {d: list(drug_to_genes[d]) if drug_to_genes else list(ft.TARGET_LOCI[d])
             for d in drugs}
    ann, ann_names, vocab = gene_annotation(universe)
    distances = _load_distances()
    chem = ft.raw_blocks(drugs)["chemistry"]
    fit = [drugs.index(d.upper()) for d in (fit_drugs if fit_drugs is not None else drugs)]
    mu, sd = chem[fit].mean(0), chem[fit].std(0)
    sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
    chem_z = ((chem - mu) / sd).astype(np.float32)

    id_names = [f"id:{g}" for g in universe] if gene_identity else []
    gene_names = ann_names + id_names + ["is_target", "is_activator", "has_structure",
                                         "prox_closest", "frac_within_8A"]
    names = ([f"type:{t}" for t in TOKEN_TYPES] + [f"gene:{n}" for n in gene_names]
             + [f"chem:{c}" for c in ft.CHEM_NAMES]
             + [f"class:{c}" for c in ft.CLASSES])
    spans = {}
    o = 0
    for blk, w in (("type", len(TOKEN_TYPES)), ("gene", len(gene_names)),
                   ("chem", len(ft.CHEM_NAMES)), ("class", len(ft.CLASSES))):
        spans[blk] = (o, o + w)
        o += w
    d_tok = o
    T = max(len(v) for v in g_map.values()) + 2          # + chemistry + class

    X = np.zeros((len(drugs), T, d_tok), np.float32)
    mask = np.zeros((len(drugs), T), bool)
    types = np.zeros((len(drugs), T), np.int64)
    labels = []
    gl, gh = spans["gene"]
    for i, d in enumerate(drugs):
        row, t = [], 0
        for g in sorted(g_map[d], key=lambda x: list(universe).index(x)
                        if x in universe else 99):
            X[i, t, TOKEN_TYPES.index("gene")] = 1
            v = np.zeros(len(gene_names), np.float32)
            v[:len(ann_names)] = ann.get(g, np.zeros(len(ann_names), np.float32))
            if gene_identity and g in universe:
                v[len(ann_names) + list(universe).index(g)] = 1.0
            prox, frac, has = _distance_summary(distances, d, g)
            v[-5:] = [1.0, float(ft.ACTIVATOR.get(d) == g), has, prox, frac]
            X[i, t, gl:gh] = v
            mask[i, t], types[i, t] = True, TOKEN_TYPES.index("gene")
            row.append(f"gene:{g}")
            t += 1
        X[i, t, TOKEN_TYPES.index("chem")] = 1
        X[i, t, spans["chem"][0]:spans["chem"][1]] = chem_z[i]
        mask[i, t], types[i, t] = True, TOKEN_TYPES.index("chem")
        row.append("chem")
        t += 1
        X[i, t, TOKEN_TYPES.index("class")] = 1
        X[i, t, spans["class"][0] + ft.CLASSES.index(ft.DRUG_CLASS[d])] = 1
        mask[i, t], types[i, t] = True, TOKEN_TYPES.index("class")
        row.append("class")
        labels.append(row)

    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(len(drugs))
        while len(drugs) > 1 and np.any(perm == np.arange(len(drugs))):
            perm = np.random.default_rng(shuffle_seed).permutation(perm)
        X, mask, types = X[perm], mask[perm], types[perm]
        labels = [labels[k] for k in perm]

    vocab = {**vocab, "gene_identity": bool(gene_identity)}
    return DrugRepr("genes_id" if gene_identity else "genes", "tokens", drugs, X,
                    spans=spans, mask=mask, types=types,
                    field_names=names, token_labels=labels,
                    scaler={"chem": (mu, sd)}, vocab=vocab)


#: fields `genes_min` removes from `genes_dense`, and why each one goes.
#:   ec3            near one-to-one with the gene over 19 loci, so it mostly
#:                  re-encodes gene identity -- the thing genes_dense avoids.
#:   is_activator   non-zero for 3 drugs only (INH/katG, ETO/ethA, PZA/pncA),
#:                  i.e. close to a 3-drug one-hot.
#:   has_structure  whether an AlphaFold model exists: a property of our data
#:                  pipeline, not of the drug or the gene. Pure nuisance.
#:   prox_closest   the two binding-site distance channels. Only ethambutol
#:   frac_within_8A showed signal in the binding-site feasibility work, and the
#:                  genotype tower already carries per-drug site proximity.
MIN_DROP = ("ec3", "is_activator", "has_structure", "prox_closest", "frac_within_8A")

#: `MIN_DROP` without `frac_within_8A`. Removing BOTH distance fields collapses
#: the 24 gene tokens from 20 distinct to 12: prox_closest and frac_within_8A
#: were the only fields separating embA/embB/embC, gyrA/gyrB, rpoB/rpoC,
#: rrs/rrl and eis/tlyA, and a masked mean over duplicate tokens equals one
#: token. frac_within_8A is the more informative of the two (17 distinct values
#: against 8), so keeping it alone buys the separation back for one field.
MIN_FRAC_DROP = tuple(f for f in MIN_DROP if f != "frac_within_8A")

#: the two role flags, which `genes_dense_norole` removes.
#:   is_target      constant 1: the token set IS the target list, so the field
#:                  is a second bias and nothing else.
#:   is_activator   non-zero on 3 tokens (INH/katG, ETO/ethA, PZA/pncA), each in
#:                  a drug that is alone in its class, so the class context and
#:                  the gene annotation already separate them.
ROLE_DROP = ("is_target", "is_activator")


def dense_gene_repr(drugs, drug_to_genes=None, universe=LOCI_19, fit_drugs=None,
                    shuffle_seed=None, gene_identity=False, drop=()):
    """Dense gene tokens: one token per TARGET GENE, nothing else.

    The sparse `genes` representation spent a whole token on the drug class
    (2 non-zero fields of 61) and another on chemistry, and zeroed every other
    token type's fields in a shared 61-wide layout — 10.7% of fields non-zero
    overall. Both are drug-level facts, not per-item ones, so here they stop
    being tokens: `class` and the six chemistry descriptors become a drug
    CONTEXT vector added to every gene token, and chemistry is therefore visible
    on all of them rather than in one slot.

    What the model reads is dense by construction:

        token = emb_ec1 + emb_ec2 + emb_ec3 + emb_cat + emb_ess
              + W_cont @ [is_target, is_activator, has_structure, prox, frac8]
              + W_ctx  @ [class_embedding | 6 chemistry z-scores]

    Categorical fields are indices into learned embeddings, each with an
    explicit UNKNOWN row, so the six loci with no EC number (eis, ethR, rpsL,
    rrl, rrs, tlyA) get a learned vector rather than a row of zeros.

    `X` is still built as the readable one-hot view: cosine, the held-out
    comparator and every figure read it, so they behave identically across
    representations. The model never touches it.
    """
    base = gene_token_repr(drugs, drug_to_genes=drug_to_genes, universe=universe,
                           fit_drugs=fit_drugs, shuffle_seed=shuffle_seed,
                           gene_identity=gene_identity)
    universe = list(universe)
    ann_vocab = base.vocab
    cat_names = ["ec1", "ec2", "ec3", "category", "essential"]
    # +1 UNKNOWN row for every field whose value can be absent; `essential`
    # already carries an explicit "none" call, so it needs no extra row.
    cat_sizes = [len(ann_vocab["ec1"]) + 1, len(ann_vocab["ec2"]) + 1,
                 len(ann_vocab["ec3"]) + 1, len(ann_vocab["category"]) + 1,
                 len(ann_vocab["essential"]) + 1]
    if gene_identity:
        cat_names.append("gene")
        cat_sizes.append(len(universe) + 1)
    cont_names = ["is_target", "is_activator", "has_structure", "prox_closest",
                  "frac_within_8A"]

    rows, ess = _mycobrowser_rows(universe), _essentiality()
    ec_raw = {g: (rows[g].get("Enzyme Classification") or "").split(",")[0].strip()
              for g in universe if g in rows}
    lvl = lambda v, n: ".".join(v.split(".")[:n]) if v else ""      # noqa: E731

    def idx(vocabulary, value):
        """index of `value`, or the trailing UNKNOWN row."""
        return vocabulary.index(value) if value in vocabulary else len(vocabulary)

    drugs_u = [d.upper() for d in drugs]
    g_map = {d: list(drug_to_genes[d]) if drug_to_genes else list(ft.TARGET_LOCI[d])
             for d in drugs_u}
    T = max(len(v) for v in g_map.values())
    distances = _load_distances()
    chem = ft.raw_blocks(drugs_u)["chemistry"]
    mu, sd = base.scaler["chem"]
    chem_z = ((chem - mu) / sd).astype(np.float32)

    cat = np.zeros((len(drugs_u), T, len(cat_names)), np.int64)
    cont = np.zeros((len(drugs_u), T, len(cont_names)), np.float32)
    mask = np.zeros((len(drugs_u), T), bool)
    ctx_cat = np.zeros(len(drugs_u), np.int64)
    labels = []
    for i, d in enumerate(drugs_u):
        ctx_cat[i] = ft.CLASSES.index(ft.DRUG_CLASS[d])
        row = []
        for t, g in enumerate(sorted(g_map[d], key=lambda x: universe.index(x)
                                     if x in universe else 99)):
            e = ec_raw.get(g, "")
            r = rows.get(g, {})
            call = ess.get((r.get("Locus") or "").strip().lower(), "")
            vals = [idx(ann_vocab["ec1"], e.split(".")[0] if e else ""),
                    idx(ann_vocab["ec2"], lvl(e, 2)),
                    idx(ann_vocab["ec3"], lvl(e, 3)),
                    idx(ann_vocab["category"], (r.get("Functional_Category") or "").strip()),
                    idx(ann_vocab["essential"], call)]
            if gene_identity:
                vals.append(idx(universe, g))
            cat[i, t] = vals
            prox, frac, has = _distance_summary(distances, d, g)
            # is_target is constant 1 whenever the token set IS the BIG-TB target
            # list, and only becomes informative for a wider gene set (WHO tier
            # 1+2), where a token can be a gene that is not a known target.
            cont[i, t] = [float(g in ft.TARGET_LOCI.get(d, ())),
                          float(ft.ACTIVATOR.get(d) == g), has, prox, frac]
            mask[i, t] = True
            row.append(f"gene:{g}")
        labels.append(row)

    if shuffle_seed is not None:
        # keep the audit view and the model arrays on the same permutation
        order = [base.drugs.index(d) for d in base.drugs]
        perm = np.array(order)
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(drugs_u))
        while len(drugs_u) > 1 and np.any(perm == np.arange(len(drugs_u))):
            perm = rng.permutation(len(drugs_u))
        cat, cont, mask = cat[perm], cont[perm], mask[perm]
        ctx_cat, chem_z = ctx_cat[perm], chem_z[perm]
        labels = [labels[k] for k in perm]

    # Field removal happens last, by NAME, so the arrays above are built the
    # same way in every variant and only the kept columns reach the model. The
    # audit view `X` is deliberately left whole: cosine, the held-out comparator
    # and the figures read it, and they must stay comparable across variants.
    if drop:
        unknown = sorted(set(drop) - set(cat_names) - set(cont_names))
        if unknown:
            raise ValueError(f"cannot drop {unknown}; fields are "
                             f"{cat_names + cont_names}")
        kc = [k for k, n in enumerate(cat_names) if n not in drop]
        kt = [k for k, n in enumerate(cont_names) if n not in drop]
        if not kc or not kt:
            raise ValueError("dropping every categorical or continuous field "
                             "leaves the token with nothing to read")
        cat, cat_sizes = cat[..., kc], [cat_sizes[k] for k in kc]
        cat_names = [cat_names[k] for k in kc]
        cont = cont[..., kt]
        cont_names = [cont_names[k] for k in kt]

    name = "genes_dense_id" if gene_identity else "genes_dense"
    if drop:
        if tuple(drop) == MIN_DROP:
            name = "genes_min"
        elif tuple(drop) == MIN_FRAC_DROP:
            name = "genes_min_frac"
        elif tuple(drop) == ROLE_DROP and not gene_identity:
            name = "genes_dense_norole"
        else:
            name = f"{name}_drop"
    return DrugRepr(name,
                    "dense_tokens", drugs_u, base.X, spans=base.spans, mask=mask,
                    types=np.zeros_like(cat[..., 0]), field_names=base.field_names,
                    token_labels=labels, scaler={"chem": (mu, sd)},
                    vocab={**ann_vocab, "gene_identity": bool(gene_identity)},
                    audit_mask=base.mask,
                    cat=cat, cont=cont, ctx_cat=ctx_cat, ctx_cont=chem_z,
                    cat_sizes=cat_sizes, cat_names=cat_names, cont_names=cont_names)


def dense_gene_id_repr(drugs, **kw):
    """`genes_dense` plus a gene-identity embedding."""
    return dense_gene_repr(drugs, gene_identity=True, **kw)


def dense_gene_norole_repr(drugs, **kw):
    """`genes_dense` without `is_target` and `is_activator` (`ROLE_DROP`)."""
    return dense_gene_repr(drugs, drop=ROLE_DROP, **kw)


def dense_gene_min_frac_repr(drugs, **kw):
    """`genes_min` but keeping `frac_within_8A`, so target genes stay distinct."""
    return dense_gene_repr(drugs, drop=MIN_FRAC_DROP, **kw)


def dense_gene_min_repr(drugs, **kw):
    """`genes_dense` with `MIN_DROP` removed: the deliberately minimal token.

    What survives is what can generalise to a drug we never trained on -- the
    enzyme class of its target (ec1, ec2), the target's functional category and
    essentiality, whether the gene is a known target, the drug's class and its
    six chemistry descriptors. Everything removed was either near-identical to
    gene identity, a 3-drug indicator, or an artefact of our own pipeline.
    """
    return dense_gene_repr(drugs, drop=MIN_DROP, **kw)


def _load_distances():
    from modalities.structure.binding_sites.build_distances import load_distances
    return load_distances()


def gene_token_id_repr(drugs, **kw):
    """`genes` plus a gene-identity one-hot. See `gene_token_repr`."""
    return gene_token_repr(drugs, gene_identity=True, **kw)


REGISTRY = {"onehot": onehot_repr, "vector": vector_repr, "genes": gene_token_repr,
            "genes_id": gene_token_id_repr, "genes_dense": dense_gene_repr,
            "genes_dense_id": dense_gene_id_repr,
            "genes_dense_norole": dense_gene_norole_repr,
            "genes_min": dense_gene_min_repr,
            "genes_min_frac": dense_gene_min_frac_repr}


def build(name="genes", drugs=None, **kw):
    """The representation called `name`. Unknown keywords are rejected by the
    builder itself, so a flag that does not apply to a representation is an
    error rather than silently ignored."""
    if name not in REGISTRY:
        raise ValueError(f"unknown drug representation {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](list(drugs or ft.DRUGS), **kw)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="print a drug representation")
    ap.add_argument("--repr", default="genes", choices=sorted(REGISTRY))
    a = ap.parse_args()
    r = build(a.repr)
    print(f"{r.name}: kind={r.kind} d_feat={r.d_feat} n_tokens={r.n_tokens}")
    if r.kind == "tokens":
        print(f"token fields: {len(r.field_names)} "
              f"({', '.join(f'{b} {z - s}' for b, (s, z) in r.spans.items())})")
        for i, d in enumerate(r.drugs):
            print(f"  {d:14s} {int(r.mask[i].sum())} tokens: {', '.join(r.token_labels[i])}")
    print("\nnearest other drug by cosine:")
    for d, (n, v) in r.nearest().items():
        print(f"  {d:14s} {n:14s} {v:.3f}")


if __name__ == "__main__":
    main()
