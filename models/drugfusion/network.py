"""
DrugFusion: one logit per (isolate, drug) pair, the drug entering as features.

    P(susceptible | isolate, drug) = sigmoid( f(genotype(isolate), u_d) )

The genotype tower is LocusFusion v5_fixed, unchanged and re-used through
`encode_loci` / `fuse` / `readout`, so a trained v5_fixed checkpoint loads into
it and the frozen arm is exactly that model with a drug head on top.

The drug tower depends on the drug representation; `models/drugfusion/representations.py`
is the registry and `--drug-repr` picks the entry. The default, `genes_dense`, is
a `DenseDrugTokenTower`: one token per target gene, each token a SUM in R^128 of
five categorical embeddings (EC levels 1-3, Mycobrowser category, essentiality),
a Linear over five continuous fields, and a drug-context term (the class
embedding and the six chemistry z-scores) added to every token; then LayerNorm,
one transformer layer, a masked mean over the drug's genes, and Linear -> u_d.
Only the flat `vector` representation (models/drugfusion/features.py) gets the
MLP, as `DrugTower`: **one linear layer per feature block, then concatenate**
— 58 binary dims would otherwise swamp the 6 standardised chemistry dims, the
only ones that separate two drugs with the same target (design.md section 5).

Six arms, differing only in where u_d joins:

    A0  one-hot drug features at the readout query. The control, and about
        today's multi-drug model. Cannot score a drug absent from training.
    A1  mean-pool the fused locus set, concatenate u_d, own MLP head (DeepDTA).
    A2  u_d, projected, replaces the learned readout query.
    A3  A2 + FiLM scale/shift on the locus vectors from u_d.
    A5  A2 + a FIXED locus prior at BOTH the fusion stage and the readout:
        loci outside the drug's own biology (its targets, widened by shared
        EC level-2 class, or by Mycobrowser functional category for a gene
        with no EC number) are masked out, not merely down-weighted. Masking
        stage 2 as well as the readout is what makes the exclusion real: a
        disallowed locus would otherwise reach the allowed ones through
        cross-locus attention. Built from `models/drugfusion/target_mask.py`
        and adding NO learned parameters -- the one arm whose restriction is
        stated rather than learned, and the one aimed at the co-resistance
        confound.
    A4  A2 + an additive drug-by-locus attention bias at stage 2 and the
        readout. This is where genetic interactions will enter, as an extra
        per-locus input to the bias (`locus_feat`); the bias is sign-free by
        construction because the GI feature enters as a magnitude.
    A6  the drug-latent read. NO across-locus stage: the locus vectors get
        A3's FiLM, then `n_latents` queries built from u_d cross-attend over
        them, `latent_layers` of self-attention mix those few latents, and
        their mean is scored. Cross-locus interaction happens between latents
        that have each read loci, not between the loci themselves, so the
        per-drug cost is n_latents x n_loci instead of n_loci^2 -- which is
        the point at genome scale, where n_loci is ~700 active loci per
        isolate (see experiments/drug_latent_read/README.md).

The genotype tower is LocusFusion by default. Passing `tower=` (a
GenomeFusionNet) swaps it for the sparse whole-genome tower: the batch is then
GenomeFusion's packed dict (`forward(batch=...)`), the locus axis is the
isolate's ACTIVE loci plus a reference token, and a padding mask travels with
it. Arms A0, A2, A3 and A6 run on that tower; A1, A4 and A5 are indexed by a
fixed locus list and are not built for it.

Cost. It depends on the genotype tower's `prox_mode`. Stage 1 is the expensive
part either way: it processes 19 x (1 + 16) = 323 tokens, against 19 for stage 2
and 19 for the readout.

With `prox_mode="per_drug"` (the LF default) every drug's proximity channel sits
in every token, so stage 1 is drug-independent: `forward` runs it once per
isolate and repeats only stage 2 and the readout per drug. A0, A1 and A2 do not
condition stage 2 at all, so they fuse once for all drugs as well.

With `prox_mode="single"` the genotype token carries only the QUERIED drug's
distance, so stage 1 is itself per-drug and EVERY arm repeats the whole chain
once per (isolate, drug) -- A0, A1 and A2 included, through the
`per_drug_z is not None` branch of `forward`, which re-fuses and re-reads out
per drug because stage 1's output now differs per drug.

Labels follow the rest of the repo: R=0, S=1, so the sigmoid is P(susceptible).
Checkpoints store {"config", "state_dict"}; renaming a parameter breaks loading.
"""
import contextlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.locusfusion.network import LF_DEFAULTS, LocusFusionNet

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6")
#: the arms that run on the sparse GenomeFusion tower
SPARSE_ARMS = ("A0", "A2", "A3", "A6")
#: the arms that take the confound mask (`locus_mask`), on either tower
MASK_ARMS = ("A0", "A2", "A3", "A6")


@contextlib.contextmanager
def reference_attention():
    """Keep nn.TransformerEncoder on its reference attention path.

    torch's native encoder fast path (`torch._transformer_encoder_layer_fwd`,
    reached through `nn.TransformerEncoderLayer.forward`) takes a BOOLEAN
    "disallow" mask: its masked softmax rejects a float tensor outright, so the
    float additive mask `nn.TransformerEncoder(..., mask=...)` accepts is
    coerced to bool, and every nonzero entry of an ADDITIVE bias becomes a
    masked-out key. A4's bias is nonzero in every cell as soon as `bias_scale`
    leaves its zero init, so every key of every query row is dropped, the
    softmax normalises an all -inf row, and the whole batch comes back NaN.

    Verified on torch 2.6.0: for a float mask the fast path's output is
    bit-identical to a bool mask with the same nonzero support, and a float
    mask that is nonzero everywhere gives all-NaN output while the reference
    path gives finite output.

    The fast path is only eligible when the layer is in eval mode and nothing
    in the layer requires grad under an enabled autograd — i.e. inside
    `predict()`, and inside training too when the tower is frozen. That is why
    A4 trains to a finite loss and then returns all-NaN validation predictions
    (jobs 1934122, 1974804), and why a forward pass under `torch.no_grad()` at
    init looks healthy: at init the bias is exactly zero, so nothing is masked.
    """
    mha = getattr(torch.backends, "mha", None)
    if mha is None:                       # older torch: no fast path to disable
        yield
        return
    prev = mha.get_fastpath_enabled()
    mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        mha.set_fastpath_enabled(prev)

DF_DEFAULTS = {
    "d_block": 32,          # per-feature-block linear width in the drug tower
    "drug_hidden": 128,     # drug tower hidden width
    "head_hidden": 256,     # A1's own head
    "drug_dropout": 0.1,
    "drug_d": 0,            # dense-token tower width; 0 = d_model (128)
    "drug_encoder": 1,      # dense-token tower keeps its transformer layer
    "drug_layers": 1,       # dense-token tower: transformer layers (if drug_encoder)
    "drug_ff_mult": 2,      # dense-token tower: feed-forward width / token width
    "n_latents": 8,         # A6: queries per drug reading the loci
    "latent_layers": 1,     # A6: self-attention layers over those latents
    # the three information blocks of a dense drug vector, gated. Both default
    # to the unmodified tower; see DenseDrugTokenTower.BLOCKS.
    "drug_block_dropout": 0.0,   # train-time: drop a block per drug per step
    "drug_block_ablate": "",     # permanent: comma-separated blocks to zero
}


def parse_drug_blocks(spec):
    """`drug_block_ablate` as a tuple. "" / "none" mean no block is gated.

    Accepts a comma- or space-separated string, or an iterable of names, so a
    config read back from a checkpoint round-trips.
    """
    if spec is None:
        return ()
    names = (spec.replace(",", " ").split() if isinstance(spec, str) else list(spec))
    names = [n.strip().lower() for n in names if n and n.strip().lower() != "none"]
    unknown = set(names) - set(DenseDrugTokenTower.BLOCKS)
    if unknown:
        raise ValueError(f"unknown drug blocks {sorted(unknown)}, want a subset of "
                         f"{DenseDrugTokenTower.BLOCKS}")
    return tuple(n for n in DenseDrugTokenTower.BLOCKS if n in names)


class DenseDrugTokenTower(nn.Module):
    """Dense gene tokens -> u_d (d_model), for a `kind="dense_tokens"` repr.

    Every token is a sum of learned embeddings and projected real numbers, so
    nothing in it is a zero placeholder:

        token = sum_f emb_f(cat[f]) + W_cont @ cont + W_ctx @ [class | chemistry]

    The drug context (class embedding and the six chemistry descriptors) is
    added to EVERY gene token rather than occupying tokens of its own, which is
    what the sparse layout wasted two slots on. Each categorical field has an
    explicit UNKNOWN row, so a gene with no EC number gets a learned vector
    rather than an all-zero slice.
    """

    #: the three blocks a drug vector is made of, each separately gateable.
    #: "genes" = the gene-annotation tokens (EC, category, essentiality,
    #: distance fields), "class" = the learned drug-class vector, "chem" = the
    #: six PubChem descriptors. A held-out drug can only be read through what
    #: it shares with a trained one, so which of the three carries that is the
    #: question `drug_block_ablate` asks.
    BLOCKS = ("genes", "class", "chem")

    def __init__(self, cat_sizes, n_cont, n_chem, n_classes, d_model, nhead=4,
                 dropout=0.1, d_tower=None, use_encoder=True,
                 block_dropout=0.0, block_ablate=(), n_layers=1, ff_mult=2):
        """`d_tower` is the width the tokens live at, `d_model` the width `u_d`
        must come out at (the genotype tower's). They were the same number
        until the drug tower turned out to be 76% one transformer layer over
        1-3 tokens; `d_tower < d_model` makes the drug pass through a
        bottleneck instead of having room to memorise 11 arbitrary vectors, and
        `use_encoder=False` removes the layer whose self-attention is close to
        an identity map when a drug has a single token.
        """
        super().__init__()
        d = int(d_tower or d_model)
        self.d_tower, self.use_encoder = d, bool(use_encoder)
        self.block_dropout = float(block_dropout)
        self.block_ablate = tuple(block_ablate)
        unknown = set(self.block_ablate) - set(self.BLOCKS)
        if unknown:
            raise ValueError(f"unknown drug blocks {sorted(unknown)}, "
                             f"want a subset of {self.BLOCKS}")
        self.cat_emb = nn.ModuleList(nn.Embedding(n, d) for n in cat_sizes)
        for e in self.cat_emb:
            nn.init.trunc_normal_(e.weight, std=0.02)
        self.cont_proj = nn.Linear(n_cont, d)
        self.class_emb = nn.Embedding(n_classes, d)
        nn.init.trunc_normal_(self.class_emb.weight, std=0.02)
        self.ctx_proj = nn.Linear(d + n_chem, d)
        self.norm_in = nn.LayerNorm(d)
        # nhead must divide the width; fall back to 1 head for a narrow tower
        nh = nhead if d % nhead == 0 else 1
        if int(n_layers) < 1 or int(ff_mult) < 1:
            raise ValueError("drug_layers and drug_ff_mult must be >= 1 "
                             "(drug_encoder=0 removes the layer)")
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, nh, int(ff_mult) * d, dropout=dropout,
                                       batch_first=True, norm_first=True),
            int(n_layers), enable_nested_tensor=False) if self.use_encoder else None
        self.out = nn.Linear(d, d_model)

    def _gates(self, n, dtype, device):
        """Per-row 0/1 multipliers for (genes, class, chem), or three Nones for
        the unmodified path.

        Ablation is permanent and applies in eval too, so a run trained with a
        block ablated is also scored without it. Dropout applies in training
        only. Neither rescales what survives: `norm_in` follows immediately,
        and the eval-time pass must be the undropped one, not a rescaled
        average of the dropped ones.
        """
        if not self.block_ablate and not (self.training and self.block_dropout > 0):
            return None, None, None
        out = []
        for b in self.BLOCKS:
            if b in self.block_ablate:
                out.append(torch.zeros(n, 1, dtype=dtype, device=device))
            elif self.training and self.block_dropout > 0:
                out.append((torch.rand(n, 1, device=device)
                            >= self.block_dropout).to(dtype))
            else:
                out.append(torch.ones(n, 1, dtype=dtype, device=device))
        return tuple(out)

    def forward(self, cat, cont, mask, ctx_cat, ctx_cont):
        h = self.cont_proj(cont)
        for f, emb in enumerate(self.cat_emb):
            h = h + emb(cat[..., f])
        cls, chem = self.class_emb(ctx_cat), ctx_cont
        g_gene, g_class, g_chem = self._gates(h.shape[0], h.dtype, h.device)
        if g_gene is not None:
            h, cls, chem = h * g_gene.unsqueeze(-1), cls * g_class, chem * g_chem
        ctx = self.ctx_proj(torch.cat([cls, chem], dim=-1))
        h = self.norm_in(h + ctx.unsqueeze(1))
        if self.encoder is not None:
            # A drug with NO gene tokens is legal -- extra_drugs.py gives PAS,
            # cycloserine and amoxicillin an empty gene list on purpose, their
            # targets being outside the 19 loci. That masks every key, and
            # softmax over an all -inf row is NaN, which reaches the logits and
            # kills the run at scoring (job 1990960, 2026-11-19). Hold one slot
            # open for the encoder only; the mean below still uses the TRUE
            # mask, so such a drug contributes zero here and `out` returns its
            # bias -- "no gene information", to be scored through co-resistance.
            attn_mask = mask.clone()
            attn_mask[~mask.any(dim=1), 0] = True
            h = self.encoder(h, src_key_padding_mask=~attn_mask)
        w = mask.unsqueeze(-1).to(h.dtype)
        return self.out((h * w).sum(1) / w.sum(1).clamp_min(1.0))


class DrugTokenTower(nn.Module):
    """Drug TOKENS -> u_d (d_model), for a `kind="tokens"` representation.

    One shared linear reads every token (each token type writes its own field
    group and leaves the rest at zero, and a token-type embedding says which it
    is), a single transformer layer lets a drug's tokens see each other, and a
    masked mean over the drug's valid tokens gives u_d. Padding is masked
    throughout, never averaged in.

    One layer and a mean are deliberate: a drug has 3-5 tokens and there are 11
    drugs, so anything deeper is fitting the drug axis rather than learning from
    it.
    """

    def __init__(self, d_tok, d_model, n_types, nhead=4, dim_ff=None, dropout=0.1):
        super().__init__()
        self.tok_proj = nn.Linear(d_tok, d_model)
        self.type_emb = nn.Embedding(n_types, d_model)
        nn.init.trunc_normal_(self.type_emb.weight, std=0.02)
        self.norm_in = nn.LayerNorm(d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_ff or 2 * d_model,
                                       dropout=dropout, batch_first=True, norm_first=True),
            1, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, X, mask, types):
        """X: (n_drugs, T, d_tok), mask: (n_drugs, T) bool -> (n_drugs, d_model).

        A drug with NO gene tokens at all is legal: `extra_drugs.py` gives PAS,
        cycloserine and amoxicillin an empty gene list on purpose, because their
        targets lie outside the 19 loci and an empty list is the honest encoding.
        Such a row would mask every key, and softmax over an all -inf row is NaN,
        which then propagates to the logits -- the same failure the `target_mask`
        and `locus_mask` guards below are about. The masked mean's `clamp_min(1)`
        protects the division but runs too late to help.

        So the ENCODER sees one slot kept open on an otherwise empty row, purely
        to keep its softmax defined, while the mean still uses the TRUE mask. A
        gene-less drug therefore contributes exactly zero from this block and
        `self.out` returns its bias -- a learned constant meaning "no gene
        information", which is what we want to score such a drug through
        co-resistance alone.
        """
        h = self.norm_in(self.tok_proj(X) + self.type_emb(types))
        attn_mask = mask.clone()
        attn_mask[~mask.any(dim=1), 0] = True
        h = self.encoder(h, src_key_padding_mask=~attn_mask)
        w = mask.unsqueeze(-1).to(h.dtype)
        return self.out((h * w).sum(1) / w.sum(1).clamp_min(1.0))


class DrugTower(nn.Module):
    """Drug features -> u_d (d_model). One linear per block, then an MLP."""

    def __init__(self, spans, d_model, d_block=32, hidden=128, dropout=0.1):
        super().__init__()
        self.block_names = list(spans)
        self.spans = {b: tuple(s) for b, s in spans.items()}
        self.proj = nn.ModuleDict(
            {b: nn.Linear(hi - lo, d_block) for b, (lo, hi) in self.spans.items()})
        d_cat = d_block * len(self.proj)
        self.norm = nn.LayerNorm(d_cat)
        self.fc1 = nn.Linear(d_cat, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, u):
        """u: (n_drugs, d_feat) -> (n_drugs, d_model)."""
        parts = [F.gelu(self.proj[b](u[:, lo:hi])) for b, (lo, hi) in self.spans.items()]
        h = self.norm(torch.cat(parts, dim=-1))
        return self.fc2(self.drop(F.gelu(self.fc1(h))))


class DrugFusionNet(nn.Module):
    """LocusFusion's genotype tower plus a drug tower, joined per `arm`.

    drug_repr  : a models.drugfusion.representations.DrugRepr. Its `kind`
                 chooses the tower — "vector" gets one linear per feature block,
                 "tokens" the token encoder, "dense_tokens" (the default
                 `genes_dense`) the dense gene-token tower — and nothing
                 downstream of `drug_vectors` depends on which, so swapping the
                 drug representation does not touch the arms or the training
                 loop.
    locus_feat : optional (n_drugs, n_loci) float array of per-locus drug
                 knowledge for the A4 bias (the GI block's slot). Enters as
                 a magnitude, so it can only raise attention, never lower it.
    target_mask: arm A5 only, and required there: the (n_drugs, n_loci) additive
                 attention bias from models.drugfusion.target_mask.mask_bias --
                 0 on a locus the drug may read, -inf (or log(floor)) elsewhere.
                 A buffer, not a parameter; it is applied at both `fuse` and
                 `readout`, and no row may mask every locus.
    locus_mask : the confound mask, arms A0 / A2 / A3 / A6 on either tower:
                 (n_drugs, n_loci) bool, True where the drug may NOT read the
                 locus (modalities/confound.py: a known resistance locus of
                 another drug). Stage 1 is within-locus and shared, so hiding a
                 locus from a drug means removing it as a KEY wherever loci are
                 read on that drug's behalf: the across-locus stage and the
                 readout (A0/A2/A3), or the latent cross-attention (A6). A
                 hidden locus then cannot move that drug's logit at all, while
                 the same locus still serves the drugs that own it. A buffer,
                 no parameters. A0/A2 lose their fuse-once shortcut under it.
    locus_mask_p / locus_mask_seed :
                 WHEN that mask applies (modalities.confound.MaskPolicy).
                 `p = 1` (the default) is the fixed mask of
                 `experiments/confound_mask/`, in training and in eval, and
                 draws no random numbers, so a model built without these is
                 bit-identical to one built before they existed. `p < 1` hides
                 a random subset of each drug's confounding loci per training
                 step and hides NOTHING in eval, like dropout -- the training
                 augmentation of `experiments/confound_augment/`. Either way
                 `locus_mask_mode("fixed" | "off")` forces a regime for
                 scoring, so one checkpoint gives both scores.
    """

    def __init__(self, loci, kept, drugs, drug_repr, arm="A2",
                 prox=None, dist_drugs=(), locus_feat=None, max_variants=16,
                 d_block=32, drug_hidden=128, head_hidden=256, drug_dropout=0.1,
                 drug_d=0, drug_encoder=1, drug_layers=1, drug_ff_mult=2,
                 target_mask=None, out_bias=None,
                 n_latents=8, latent_layers=1, tower=None, locus_mask=None,
                 locus_mask_p=1.0, locus_mask_seed=0,
                 drug_block_dropout=0.0, drug_block_ablate="", **lf_kwargs):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm = arm
        self.drugs = [d.upper() for d in drugs]
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        if tower is None:
            self.tower_kind = "lf"
            cap = {**LF_DEFAULTS, **lf_kwargs}
            self.geno = LocusFusionNet(loci, kept, self.drugs, prox=prox,
                                       dist_drugs=dist_drugs, max_variants=max_variants,
                                       out_bias=out_bias, **cap)
            n_loci = len(self.geno.loci)
        else:
            # the sparse whole-genome tower, built by the caller
            self.tower_kind = "gf"
            if arm not in SPARSE_ARMS:
                raise ValueError(f"arm {arm} is indexed by a fixed locus list and is not "
                                 f"built for the GenomeFusion tower; use one of {SPARSE_ARMS}")
            if list(tower.drugs) != self.drugs:
                raise ValueError(f"the tower covers {tower.drugs}, the model {self.drugs}")
            self.geno = tower
            cap = dict(tower.config)
            n_loci = tower.n_loci
        d_model, nhead = cap["d_model"], cap["nhead"]
        self.d_model, self.nhead, self.n_loci = d_model, nhead, n_loci
        if arm == "A6" and self.tower_kind == "lf" and self.geno.genome_pos != "none":
            raise ValueError("genome_pos enters at the across-locus stage (`fuse`), "
                             "which arm A6 does not have")
        if arm == "A6" and self.tower_kind == "lf" and self.geno.prox_mode == "single":
            raise ValueError("arm A6 reads one drug-independent stage-1 pass; "
                             "prox_mode='single' makes stage 1 per drug")

        self.drug_block_dropout = float(drug_block_dropout)
        self.drug_block_ablate = parse_drug_blocks(drug_block_ablate)
        if (self.drug_block_ablate or self.drug_block_dropout > 0) \
                and drug_repr.kind != "dense_tokens":
            raise ValueError("drug_block_dropout / drug_block_ablate gate the three "
                             "blocks of a dense drug vector; they need "
                             f"--drug-repr genes_dense, not {drug_repr.name}")

        self.repr_kind = drug_repr.kind
        self.repr_name = drug_repr.name
        if list(drug_repr.drugs) != self.drugs:
            raise ValueError(f"the representation covers {drug_repr.drugs}, "
                             f"the model {self.drugs}")
        self.register_buffer("U", torch.as_tensor(np.asarray(drug_repr.X, np.float32)))
        if self.repr_kind == "dense_tokens":
            self.register_buffer("cat", torch.as_tensor(np.asarray(drug_repr.cat, np.int64)))
            self.register_buffer("cont",
                                 torch.as_tensor(np.asarray(drug_repr.cont, np.float32)))
            self.register_buffer("tok_mask",
                                 torch.as_tensor(np.asarray(drug_repr.mask, bool)))
            self.register_buffer("ctx_cat",
                                 torch.as_tensor(np.asarray(drug_repr.ctx_cat, np.int64)))
            self.register_buffer("ctx_cont",
                                 torch.as_tensor(np.asarray(drug_repr.ctx_cont, np.float32)))
            self.drug_tower = DenseDrugTokenTower(
                drug_repr.cat_sizes, self.cont.shape[-1], self.ctx_cont.shape[-1],
                int(self.ctx_cat.max()) + 1, d_model, nhead=nhead, dropout=drug_dropout,
                d_tower=(int(drug_d) or None), use_encoder=bool(int(drug_encoder)),
                block_dropout=self.drug_block_dropout,
                block_ablate=self.drug_block_ablate,
                n_layers=int(drug_layers), ff_mult=int(drug_ff_mult))
        elif self.repr_kind == "tokens":
            self.register_buffer("tok_mask", torch.as_tensor(np.asarray(drug_repr.mask, bool)))
            self.register_buffer("tok_types",
                                 torch.as_tensor(np.asarray(drug_repr.types, np.int64)))
            self.drug_tower = DrugTokenTower(drug_repr.d_feat, d_model,
                                             n_types=int(self.tok_types.max()) + 1,
                                             nhead=nhead, dropout=drug_dropout)
        else:
            self.drug_tower = DrugTower(drug_repr.spans, d_model, d_block=d_block,
                                        hidden=drug_hidden, dropout=drug_dropout)

        if locus_feat is None:
            locus_feat = np.zeros((len(self.drugs), self.n_loci), np.float32)
        lf = torch.as_tensor(np.asarray(locus_feat, np.float32))
        if tuple(lf.shape) != (len(self.drugs), self.n_loci):
            raise ValueError(f"locus_feat is {tuple(lf.shape)}, want "
                             f"({len(self.drugs)}, {self.n_loci})")
        # A NaN here is silent until it reaches the attention softmax, where it
        # takes out every logit in the batch. The parsed GI matrix is 37.7% NaN
        # as written (four of the 19 loci are absent from the screen), so refuse
        # it at construction rather than debug all-NaN predictions an epoch in.
        # modalities.gene_interaction.load.locus_bias returns it already zeroed.
        if not torch.isfinite(lf).all():
            bad = int((~torch.isfinite(lf)).sum())
            raise ValueError(
                f"locus_feat has {bad} non-finite cells of {lf.numel()}. Zero "
                "unmeasured pairs first (see modalities.gene_interaction.load).")
        self.register_buffer("locus_feat", lf)

        # the join
        if arm == "A1":
            self.head_norm = nn.LayerNorm(d_model * 2)
            self.head_fc1 = nn.Linear(d_model * 2, head_hidden)
            self.head_out = nn.Linear(head_hidden, 1)
            if out_bias is not None:
                with torch.no_grad():
                    self.head_out.bias.fill_(float(out_bias))
        else:
            self.q_proj = nn.Linear(d_model, d_model)
        if arm in ("A3", "A6"):
            self.film = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.film.weight)      # starts as the identity
            nn.init.zeros_(self.film.bias)
        if arm == "A5":
            if target_mask is None:
                raise ValueError("arm A5 needs target_mask=(n_drugs, n_loci); build "
                                 "it with models.drugfusion.target_mask.mask_bias")
            tm = torch.as_tensor(np.asarray(target_mask, np.float32))
            if tuple(tm.shape) != (len(self.drugs), self.n_loci):
                raise ValueError(f"target_mask is {tuple(tm.shape)}, want "
                                 f"({len(self.drugs)}, {self.n_loci})")
            # a fully masked row would make the readout softmax NaN; the builder
            # guarantees one allowed locus per drug, so check rather than trust
            if bool(torch.isinf(tm).all(dim=1).any()):
                raise ValueError("target_mask masks every locus for some drug")
            self.register_buffer("target_mask", tm)
        if arm == "A4":
            self.bias_locus = nn.Embedding(self.n_loci, d_model)
            nn.init.trunc_normal_(self.bias_locus.weight, std=0.02)
            self.bias_gi = nn.Parameter(torch.zeros(1))        # GI magnitude weight
            self.bias_scale = nn.Parameter(torch.zeros(1))     # starts as no bias

        self.masked = locus_mask is not None
        self.mask_policy = None
        if float(locus_mask_p) != 1.0 and not self.masked:
            raise ValueError("locus_mask_p thins a locus_mask; there is none to thin")
        if self.masked:
            if arm not in MASK_ARMS:
                raise ValueError(f"locus_mask runs on arms {MASK_ARMS}, not {arm}")
            if self.tower_kind == "lf" and self.geno.prox_mode == "single":
                raise ValueError("locus_mask is not built for prox_mode='single'")
            lm = torch.as_tensor(np.asarray(locus_mask, bool))
            if tuple(lm.shape) != (len(self.drugs), self.n_loci):
                raise ValueError(f"locus_mask is {tuple(lm.shape)}, want "
                                 f"({len(self.drugs)}, {self.n_loci})")
            # the GenomeFusion tower always has its reference token to read; the
            # LocusFusion tower has only the loci, so a fully hidden row is a NaN
            if self.tower_kind == "lf" and bool(lm.all(dim=1).any()):
                raise ValueError("locus_mask hides every locus from some drug")
            self.register_buffer("locus_mask", lm)
            # WHEN the mask applies. p = 1 (the default) returns the buffer
            # itself and draws no random numbers, so an existing masked run is
            # unchanged; p < 1 hides a random subset per training step and
            # nothing in eval. Imported here: the catalogue module is slow to
            # import and an unmasked model must not pay for it.
            from modalities.confound import MaskPolicy
            self.mask_policy = MaskPolicy(locus_mask_p, locus_mask_seed)

        self.n_latents, self.latent_layers = int(n_latents), int(latent_layers)
        if arm == "A6":
            if self.n_latents < 1:
                raise ValueError("arm A6 needs n_latents >= 1")
            # the queries are q_proj(u_d) plus one learned offset per latent, so
            # the n_latents queries of a drug differ and can read different loci
            self.lat_slots = nn.Parameter(torch.zeros(self.n_latents, d_model))
            nn.init.trunc_normal_(self.lat_slots, std=0.02)
            self.lat_mix = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, nhead, cap.get("fusion_dim_ff", 2 * d_model),
                                           dropout=cap.get("dropout", 0.1),
                                           batch_first=True, norm_first=True),
                self.latent_layers, enable_nested_tensor=False) if self.latent_layers else None

        self.frozen_tower = False
        if self.tower_kind == "gf":
            self.config = dict(arch="drugfusion", tower="genomefusion", arm=arm,
                               drugs=self.drugs, drug_repr=drug_repr.config(),
                               d_feat=int(drug_repr.d_feat), d_block=d_block,
                               drug_hidden=drug_hidden, head_hidden=head_hidden,
                               drug_dropout=drug_dropout, drug_d=int(drug_d),
                               drug_encoder=int(drug_encoder),
                               drug_block_dropout=self.drug_block_dropout,
                               drug_block_ablate=",".join(self.drug_block_ablate),
                               n_latents=self.n_latents, latent_layers=self.latent_layers,
                               locus_mask_hidden=(None if not self.masked else
                                                  self.locus_mask.sum(1).cpu().tolist()),
                               geno=dict(tower.config))
            # only when a mask exists, so every existing run's config is
            # byte-for-byte what it was
            if self.masked:
                self.config["locus_mask_p"] = self.mask_policy.p
                self.config["locus_mask_seed"] = self.mask_policy.seed
            if (int(drug_layers), int(drug_ff_mult)) != (1, 2):
                self.config.update(drug_layers=int(drug_layers),
                                   drug_ff_mult=int(drug_ff_mult))
            return
        self.config = dict(arch="drugfusion", arm=arm, loci=list(self.geno.loci),
                           drugs=self.drugs, dist_drugs=list(dist_drugs),
                           max_variants=int(max_variants),
                           drug_repr=drug_repr.config(),
                           d_feat=int(drug_repr.d_feat), d_block=d_block,
                           drug_hidden=drug_hidden, head_hidden=head_hidden,
                           drug_dropout=drug_dropout, drug_d=int(drug_d),
                           drug_encoder=int(drug_encoder),
                           drug_block_dropout=self.drug_block_dropout,
                           drug_block_ablate=",".join(self.drug_block_ablate),
                           n_latents=self.n_latents, latent_layers=self.latent_layers,
                           target_mask=(None if arm != "A5"
                                        else self.target_mask.cpu().tolist()),
                           locus_mask=(None if not self.masked
                                       else self.locus_mask.cpu().tolist()),
                           out_bias=out_bias, **cap)
        if self.masked:
            self.config["locus_mask_p"] = self.mask_policy.p
            self.config["locus_mask_seed"] = self.mask_policy.seed
        if (int(drug_layers), int(drug_ff_mult)) != (1, 2):
            self.config.update(drug_layers=int(drug_layers),
                               drug_ff_mult=int(drug_ff_mult))

    # ---- pieces ------------------------------------------------------------
    def drug_vectors(self, drug_idx=None):
        """u_d for the selected drugs, (n_q, d_model). The only place the drug
        representation is read, so a new representation changes nothing else."""
        sel = slice(None) if drug_idx is None else drug_idx
        if self.repr_kind == "dense_tokens":
            return self.drug_tower(self.cat[sel], self.cont[sel], self.tok_mask[sel],
                                   self.ctx_cat[sel], self.ctx_cont[sel])
        if self.repr_kind == "tokens":
            return self.drug_tower(self.U[sel], self.tok_mask[sel], self.tok_types[sel])
        return self.drug_tower(self.U[sel])

    def _attn_bias(self, u, drug_idx, B):
        """A4: additive (B * nhead, n_q, n_loci) bias from drug x locus."""
        e = self.bias_locus.weight                                  # (L, d)
        s = (u @ e.t()) / float(self.d_model) ** 0.5                # (n_q, L)
        gi = self.locus_feat if drug_idx is None else self.locus_feat[drug_idx]
        s = s + F.softplus(self.bias_gi) * gi.abs()                 # sign-free
        s = self.bias_scale * s
        return s.unsqueeze(0).expand(B, -1, -1).repeat_interleave(self.nhead, dim=0)

    def _fusion_bias(self, bias_j):
        """One drug's readout bias (B * nhead, 1, L) -> a stage-2 mask
        (B * nhead, L, L): every query locus sees the same per-key bias.

        `.contiguous()` only materialises the `expand`; a stride-0 float mask
        was ruled out as the cause of the all-NaN logits of jobs 1934122 and
        1974804 (that was the fast path reading the float mask as bool — see
        `reference_attention`). It costs (B * nhead, L, L) floats at L = 19,
        nothing next to stage 1, and keeps the mask a plain dense tensor.
        """
        return bias_j.expand(-1, self.n_loci, -1).contiguous()

    # ---- the confound mask in force ----------------------------------------
    @contextlib.contextmanager
    def locus_mask_mode(self, mode):
        """Score inside this block with the confound mask forced on ("fixed")
        or off ("off"), whatever the model was trained with.

        The two regimes of `experiments/confound_augment/` come from one
        checkpoint this way, so the masked and unmasked numbers of a run cannot
        drift apart. A model with no mask has only one regime and this is a
        no-op on it.
        """
        if self.mask_policy is None:
            yield self
            return
        with self.mask_policy.override(mode):
            yield self

    def hidden_now(self, drug_idx=None):
        """The (n_q, n_loci) confound mask in force for this pass, or None.

        None is the unmasked model and every caller takes its unmasked path, so
        an "off" regime is numerically the model without a mask. The rows are
        selected BEFORE a stochastic draw, so with `p < 1` the draw depends on
        `drug_idx`; training always passes every drug, and eval is unmasked.
        """
        if not self.masked:
            return None
        sel = slice(None) if drug_idx is None else drug_idx
        return self.mask_policy.apply(self.locus_mask[sel], self.training)

    # ---- forward -----------------------------------------------------------
    def _encode(self, feat, coord, valid, site_pos, n_occ, drug_idx, n_q):
        """Stage 1, once per isolate or once per (isolate, drug).

        With `prox_mode="per_drug"` every drug's proximity channel sits in every
        token, so stage 1 is drug-independent and one pass serves all drugs --
        the reason the conditioned arms do not cost 11x. With
        `prox_mode="single"` the token carries only the queried drug's distance,
        so stage 1 runs per drug. Stage 1 is ~94% of the token work (19 x 17
        tokens against 19), so this is the real price of a genotype input that
        does not name the training drugs.
        """
        if self.geno.prox_mode != "single":
            return None, self.geno.encode_loci(feat, coord, valid, site_pos, n_occ)
        cols = (list(range(n_q)) if drug_idx is None
                else [int(k) for k in torch.as_tensor(drug_idx).flatten()])
        per = [self.geno.encode_loci(feat, coord, valid, site_pos, n_occ, drug_j=j)
               for j in cols]
        return per, per[0]

    def _latent_read(self, z, u, pad=None, hidden=None):
        """A6. z: (B, L, d) locus vectors, pad: (B, L) True on padding (None =
        no padding), u: (n_q, d) -> (B, n_q) logits. `hidden` is the confound
        mask, (n_q, L) or (B, n_q, L), True on a locus that drug may not read.

        Every drug is read in ONE cross-attention call: the FiLM'd keys are
        (B * n_q, L, d) and the queries (B * n_q, n_latents, d), so the cost is
        linear in L and nothing is looped over drugs.
        """
        B, L, d = z.shape
        n_q, m = u.shape[0], self.n_latents
        gamma, beta = self.film(u).chunk(2, dim=-1)                  # (n_q, d) each
        keys = (z.unsqueeze(1) * (1.0 + gamma.view(1, n_q, 1, d))
                + beta.view(1, n_q, 1, d)).reshape(B * n_q, L, d)
        kpm = None if pad is None else pad.unsqueeze(1).expand(B, n_q, L)
        if hidden is not None:
            hidden = hidden.expand(B, n_q, L)
            kpm = hidden if kpm is None else kpm | hidden
        if kpm is not None:
            kpm = kpm.reshape(B * n_q, L)
        q = self.q_proj(u).unsqueeze(1) + self.lat_slots.unsqueeze(0)   # (n_q, m, d)
        q = q.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_q, m, d)
        lat = self.geno.attend(keys, q, key_padding_mask=kpm)        # (B * n_q, m, d)
        if self.lat_mix is not None:
            lat = self.lat_mix(lat)
        return self.geno.score(lat.mean(1)).view(B, n_q)

    def _forward_sparse(self, batch, drug_idx=None):
        """The GenomeFusion tower: `batch` is its packed dict."""
        u = self.drug_vectors(drug_idx)                             # (n_q, d)
        n_q = u.shape[0]
        z, pad = self.geno.encode_loci(batch)                       # once per isolate
        rows = self.hidden_now(drug_idx)
        hid = None if rows is None else self._slot_hidden(rows, batch, pad)
        if self.arm == "A6":
            return self._latent_read(z, u, pad, hid)
        B = z.shape[0]
        q = self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
        if self.arm in ("A0", "A2") and hid is None:
            return self.geno.readout(self.geno.fuse(z, pad), q, pad)
        # A3: the FiLM changes the locus vectors, so stage 2 re-runs per drug.
        # At genome scale this is the n_q x L^2 cost A6 exists to avoid. The
        # confound mask makes the key set per drug, so under it A0 and A2 take
        # this loop too (with no FiLM).
        film = self.arm == "A3"
        if film:
            gamma, beta = self.film(u).chunk(2, dim=-1)
        out = []
        for j in range(n_q):
            pad_j = pad if hid is None else pad | hid[:, j]
            zf = z * (1.0 + gamma[j].view(1, 1, -1)) + beta[j].view(1, 1, -1) if film else z
            zf = zf * (~pad_j).unsqueeze(-1)
            out.append(self.geno.readout(self.geno.fuse(zf, pad_j), q[:, j:j + 1], pad_j))
        return torch.cat(out, dim=1)

    def _slot_hidden(self, hid, batch, pad):
        """The confound mask on the sparse tower's slot axis: (B, n_q, Lmax),
        True where that drug may not read the locus sitting in that slot. `hid`
        is the (n_q, n_loci) mask in force (`hidden_now`). Slot 0 (the reference
        token) and padding slots carry no locus and are never hidden here."""
        lid = torch.full(pad.shape, -1, dtype=torch.long, device=pad.device)
        if batch["P"]:
            lid[batch["pair_bi"], batch["pair_slot"]] = batch["pair_lid"].long()
        h = hid[:, lid.clamp_min(0)] & (lid >= 0).unsqueeze(0)       # (n_q, B, Lmax)
        return h.permute(1, 0, 2)

    def forward(self, feat=None, coord=None, valid=None, site_pos=None, n_occ=None,
                drug_idx=None, batch=None):
        """(B, n_q) logits: one per (isolate, selected drug) pair.

        The LocusFusion tower takes the five token tensors; the GenomeFusion
        tower takes `batch`, its packed dict."""
        if self.tower_kind == "gf":
            return self._forward_sparse(batch, drug_idx)
        u = self.drug_vectors(drug_idx)                             # (n_q, d)
        n_q = u.shape[0]
        per_drug_z, z = self._encode(feat, coord, valid, site_pos, n_occ,
                                     drug_idx, n_q)
        B = z.shape[0]
        hid = self.hidden_now(drug_idx)                              # (n_q, L) or None
        if self.arm == "A6":
            return self._latent_read(z, u, hidden=hid)
        if hid is not None:
            # The confound mask (A0 / A2 / A3). The hidden loci are removed as
            # keys from BOTH the across-locus stage and the readout, per drug,
            # so a hidden locus cannot reach the logit directly or through an
            # allowed locus. Stage 1 above ran once and is shared.
            q = self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
            film = self.arm == "A3"
            if film:
                gamma, beta = self.film(u).chunk(2, dim=-1)
            out = []
            for j in range(n_q):
                kpm = hid[j].unsqueeze(0).expand(B, -1)
                zf = z * (1.0 + gamma[j].view(1, 1, -1)) + beta[j].view(1, 1, -1) if film else z
                zf = zf * (~kpm).unsqueeze(-1)
                fused = self.geno.fuse(zf, key_padding_mask=kpm)
                out.append(self.geno.score(
                    self.geno.attend(fused, q[:, j:j + 1], key_padding_mask=kpm)))
            return torch.cat(out, dim=1)

        def zj(j):
            """The genotype encoding for the j-th selected drug."""
            return z if per_drug_z is None else per_drug_z[j]

        if per_drug_z is not None and self.arm in ("A0", "A1", "A2"):
            # these arms do not condition stage 2, but stage 1 now differs per
            # drug, so each drug still needs its own fuse and readout
            q = None if self.arm == "A1" else \
                self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
            out = []
            for j in range(n_q):
                fused = self.geno.fuse(zj(j))
                if self.arm == "A1":
                    h = torch.cat([fused.mean(1), u[j].view(1, -1).expand(B, -1)], -1)
                    out.append(self.head_out(F.relu(self.head_fc1(self.head_norm(h)))))
                else:
                    out.append(self.geno.readout(fused, q[:, j:j + 1]))
            return torch.cat(out, dim=1)

        if self.arm == "A5":
            # The prior has to apply at stage 2 as well as the readout. With it
            # only at the readout, a disallowed locus still reaches the allowed
            # ones through cross-locus attention and the exclusion is cosmetic:
            # rifampicin's rpoB would absorb katG before the readout ran. Masking
            # the same keys inside `fuse` makes the exclusion real, at the cost
            # of re-fusing per drug (as A3 and A4 already do). No row can be
            # fully masked, because every drug has at least one allowed locus.
            sel = slice(None) if drug_idx is None else drug_idx
            tm = self.target_mask[sel]                               # (n_q, L)
            q = self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
            out = []
            with reference_attention():
                for j in range(n_q):
                    bj = tm[j].view(1, 1, -1).expand(
                        B * self.nhead, 1, -1).contiguous()          # (B*nhead, 1, L)
                    fused = self.geno.fuse(zj(j), attn_bias=self._fusion_bias(bj))
                    out.append(self.geno.readout(fused, q[:, j:j + 1], attn_bias=bj))
            return torch.cat(out, dim=1)

        if self.arm in ("A0", "A1", "A2"):
            fused = self.geno.fuse(z)
            if self.arm == "A1":
                pooled = fused.mean(1)                              # (B, d)
                h = torch.cat([pooled.unsqueeze(1).expand(B, n_q, -1),
                               u.unsqueeze(0).expand(B, n_q, -1)], dim=-1)
                return self.head_out(F.relu(self.head_fc1(self.head_norm(h)))).squeeze(-1)
            q = self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
            return self.geno.readout(fused, q)

        q = self.q_proj(u).unsqueeze(0).expand(B, -1, -1)
        if self.arm == "A3":
            gamma, beta = self.film(u).chunk(2, dim=-1)              # (n_q, d) each
            out = []
            for j in range(n_q):
                zf = zj(j) * (1.0 + gamma[j].view(1, 1, -1)) + beta[j].view(1, 1, -1)
                out.append(self.geno.readout(self.geno.fuse(zf), q[:, j:j + 1]))
            return torch.cat(out, dim=1)

        bias = self._attn_bias(u, drug_idx, B)                       # A4
        out = []
        # the float bias is an ADDITIVE mask; the native encoder fast path would
        # read it as a boolean one and mask every locus out (-> all-NaN logits)
        with reference_attention():
            for j in range(n_q):
                bj = bias[:, j:j + 1]                                # (B*nhead, 1, L)
                fused = self.geno.fuse(zj(j), attn_bias=self._fusion_bias(bj))
                out.append(self.geno.readout(fused, q[:, j:j + 1], attn_bias=bj))
        return torch.cat(out, dim=1)

    def load_genotype_tower(self, state_dict, strict=False):
        """Load a trained LocusFusion checkpoint's weights into the genotype tower.

        `drug_queries` is skipped: DrugFusion builds its readout query from the
        drug features, so that parameter is never read (it is reported as
        missing, which is expected). Any other parameter whose shape disagrees
        is skipped too and named in the return, so a single-drug checkpoint —
        whose proximity table has one channel, not eleven — fails loudly on
        `tok_proj` rather than silently half-loading.
        """
        own = self.geno.state_dict()
        sd, mismatched = {}, []
        for k, v in state_dict.items():
            if k == "drug_queries":
                continue
            if k in own and own[k].shape != v.shape:
                mismatched.append(f"{k} {tuple(v.shape)} != {tuple(own[k].shape)}")
                continue
            sd[k] = v
        missing, unexpected = self.geno.load_state_dict(sd, strict=strict)
        return list(missing) + mismatched, list(unexpected)

    def freeze_genotype_tower(self):
        """Train the drug side only. The tower stays in eval mode even under
        model.train(), so its dropout is off and KeyedTokenNorm keeps the
        running statistics the trained checkpoint arrived with."""
        self.frozen_tower = True
        for p in self.geno.parameters():
            p.requires_grad_(False)
        self.geno.eval()

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "frozen_tower", False):
            self.geno.eval()
        return self
