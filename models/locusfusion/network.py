"""
LocusFusion: the variant-token transformer of the 19-locus v5_fixed runs
(lineage-split CV AUC 0.9147, the model GenomeFusion is compared against).
Tokens arrive ready-made from models/locusfusion/tokenizer.py (TokenSet); the channel
layout is models/locusfusion/layout.py.

    per locus L:
        token = tok_proj(base channels | site proximity per drug)
              + pos_proj(sinusoid(codons from the start codon))
              + locus_emb[L]   (+ FiLM adapter[L])      [locus_emb="none" drops it]
        [NULL]_L = null_emb[L] + null_proj(log1p(changed columns), occupied fraction)
    stage 1:  TransformerEncoder over {[NULL]_L, variants of L} -> z_L = out[[NULL]]
              (enc_layers=0: no stage 1; z_L = mean of {[NULL]_L, variants of L})
    stage 2:  TransformerEncoder over {z_L for every locus}     -> fused
              (fusion_layers=0: no stage 2; z_L goes straight to the readout)
              (genome_pos="post_film": z_L + Linear(sinusoid(genome start), strand) first)
    readout:  one learned query per drug, cross-attending the fused set

**Site proximity, per drug.** A token carries one channel per drug in
`dist_drugs`: exp(-d / 10 A) for its distance d to that drug's binding site,
-1 where there is none (promoter, a locus with no site for that drug, a base
with no residue). A single-drug model reads one channel, its own drug's; the
multi-drug model reads all eleven, so a token says how close it is to every
drug's site and drug j's query can weigh channel j. The distances are a table
lookup (`prox`, a buffer built from binding_sites/distances.npz), indexed by
the token's `site_pos`; nothing about them is learned or per isolate. [NULL]
reads -1 on every proximity channel.

Checkpoints store {"config": model.config, "state_dict": ...}; renaming or
adding a parameter here means old weights no longer load strictly.
"""
import contextlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.locusfusion.layout import C_BASE, DIST_LENGTH, DIST_MISSING, SLOTS, kept_channels

LOCUS_ENCODERS = ("shared", "adapter", "per_locus")
#: how the [NULL] summary token is built. "projected" is the original: the
#: all-zero NULL channels go through `tok_proj` like any token and the two
#: locus codebooks are added on top. "codebook" states the intent directly --
#: the token IS its locus's learned vector plus the occupancy term, with no
#: projected-empty-slot contribution at all. The two differ only by a vector
#: that is CONSTANT across loci and isolates (`tok_proj` of the fixed NULL
#: channels, plus `pos_proj` of coord 0) and by `locus_emb`, which the NULL
#: slot already duplicates in `null_emb` -- both absorbable into `null_emb`.
NULL_TOKENS = ("projected", "codebook")
SUMMARY_NORMS = ("none", "keyed")
#: whether every token of a locus carries a learned per-locus vector.
#: "token" is the original (`locus_emb[L]` added to all 1 + V slots). "none"
#: leaves locus identity to the [NULL] summary token alone (`null_emb`), so a
#: locus is named in exactly one place; `locus_emb` is then not created.
LOCUS_EMBS = ("token", "none")
#: a LOCUS-level position for the across-locus stage: sinusoids of the locus's
#: genome start plus its strand, Linear to d_model, added to the locus vectors
#: at the top of `fuse` -- which DrugFusion calls AFTER its FiLM, so the drug
#: does not scale it. The token-level coordinate (codons from the locus's own
#: start codon) is untouched. "post_film_shuffled" is the control: the same
#: features with the loci's positions permuted, i.e. a per-locus vector of the
#: same rank that says nothing true about where the locus sits.
GENOME_POS = ("none", "post_film", "post_film_shuffled")
#: H37Rv is circular and 4,411,532 bp; the longest wavelength is one turn.
GENOME_LENGTH = 4_411_532.0
GENOME_POS_MIN_WAVELENGTH = 1_000.0     # about one gene
GENOME_POS_SHUFFLE_SEED = 0

LF_DEFAULTS = {
    "null_token": "projected",   # "codebook" = NULL is purely a per-locus vector
    "prox_mode": "per_drug",   # "single" = one channel for the queried drug + a known flag
    "d_model": 128, "nhead": 4, "dropout": 0.1,
    "enc_layers": 2, "enc_dim_ff": 256,
    "fusion_layers": 2, "fusion_dim_ff": 256,
    "pos_dims": 32, "locus_encoder": "adapter", "summary_norm": "keyed",
    "hidden": 256,
    "locus_emb": "token",        # "none" = no per-locus vector on the variant tokens
    "genome_pos": "none",        # "post_film" = locus-level genome position into stage 2
}


def genome_pos_features(locus_pos, dims, shuffle=False):
    """(n_loci, 2) rows of (genome start in bp, strand +1/-1) -> (n_loci, dims + 1)
    float32: `dims` sinusoids of the start, wavelengths from one gene to one
    turn of the chromosome, and the strand. Fixed, not learned."""
    lp = torch.as_tensor(np.asarray(locus_pos, np.float64))
    if lp.ndim != 2 or lp.shape[1] != 2:
        raise ValueError(f"locus_pos is {tuple(lp.shape)}, want (n_loci, 2)")
    if shuffle:
        g = torch.Generator().manual_seed(GENOME_POS_SHUFFLE_SEED)
        perm = torch.randperm(lp.shape[0], generator=g)
        if lp.shape[0] > 1 and bool((perm == torch.arange(lp.shape[0])).all()):
            perm = perm.roll(1)
        lp = lp[perm]
    s = _sinusoid(lp[:, 0], dims, min_wavelength=GENOME_POS_MIN_WAVELENGTH,
                  max_wavelength=GENOME_LENGTH)
    return torch.cat([s, lp[:, 1:2]], -1).float()


def _sinusoid(coord, dims, min_wavelength=1 / 3, max_wavelength=4096.0):
    """(..., ) coordinate in CODONS -> (..., dims) sinusoidal encoding.

    The band is set to the data, not to the transformer default. Coordinates run
    to ~1,355 codons for the longest locus and the finest step that means
    anything is 1/3 of a codon (a DNA column inside its codon), so the band spans
    exactly that.
    """
    half = dims // 2
    i = torch.arange(half, device=coord.device, dtype=coord.dtype)
    ratio = math.log(max_wavelength / min_wavelength)
    wavelengths = min_wavelength * torch.exp(ratio * i / max(half - 1, 1))
    ang = coord.unsqueeze(-1) * (2 * math.pi / wavelengths)
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


def locus_positions(genotype_dir, loci):
    """[(genome start of the gene's 5' end in bp, strand +1/-1)] per locus, for
    `--genome-pos`. Read from the same aligned reference rows the tokenizer
    anchors on (modalities.cds.genome_span); refuses to guess a missing one."""
    from modalities import cds                 # reads the GenBank: keep it lazy
    out = []
    for locus in loci:
        span = cds.genome_span(str(genotype_dir), locus)
        if span is None:
            raise ValueError(f"--genome-pos: no H37Rv span for locus {locus} "
                             f"(reference row or GenBank unreadable under {genotype_dir})")
        start, end, strand = span
        out.append([float(start if strand == "+" else end), 1.0 if strand == "+" else -1.0])
    return out


class KeyedTokenNorm(nn.Module):
    """Standardise each locus summary across the BATCH, with statistics kept per
    locus (the key).

    A locus summary is mostly a constant that only says which locus it is; the
    part that varies with the genotype is a tiny fraction of its norm, so the
    fusion transformer and the drug queries would see almost the same vector for
    every isolate. Subtracting the per-key mean deletes that constant and
    dividing by the per-key standard deviation puts the genotype signal at unit
    scale. The affine term is per key as well, so a locus can learn its own
    scale back.
    """

    def __init__(self, n_keys, d_model, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.eps, self.momentum, self.affine = eps, momentum, affine
        self.register_buffer("running_mean", torch.zeros(n_keys, d_model))
        self.register_buffer("running_var", torch.ones(n_keys, d_model))
        if affine:
            self.weight = nn.Parameter(torch.ones(n_keys, d_model))
            self.bias = nn.Parameter(torch.zeros(n_keys, d_model))

    def forward(self, tokens, key_ids):
        """tokens: (B, n_blocks, d) — key_ids: (n_blocks,) long, one per block."""
        out = []
        for i, k in enumerate(key_ids.tolist()):
            x = tokens[:, i]                                    # (B, d)
            if self.training and x.shape[0] > 1:
                mean = x.mean(0)
                var = x.var(0, unbiased=False)
                with torch.no_grad():
                    self.running_mean[k].mul_(1 - self.momentum).add_(
                        self.momentum * mean.detach())
                    self.running_var[k].mul_(1 - self.momentum).add_(
                        self.momentum * var.detach())
            else:
                # eval, or a batch of 1 where a batch variance is undefined
                mean, var = self.running_mean[k], self.running_var[k]
            xn = (x - mean) / torch.sqrt(var + self.eps)
            if self.affine:
                xn = xn * self.weight[k] + self.bias[k]
            out.append(xn)
        return torch.stack(out, dim=1)


def proximity_table(dist_drugs, loci, distances, length=DIST_LENGTH):
    """(n_dist, n_loci, P + 1) float32: exp(-d / length) per drug / locus /
    position, DIST_MISSING where there is no distance. Column P is the
    'no position' slot a token with site_pos -1 reads."""
    P = max([len(d) for d in distances.values()] + [1])
    tab = np.full((len(dist_drugs), len(loci), P + 1), DIST_MISSING, np.float32)
    for i, drug in enumerate(dist_drugs):
        for j, locus in enumerate(loci):
            d = distances.get((drug, locus))
            if d is not None:
                tab[i, j, :len(d)] = np.where(np.isfinite(d), np.exp(-d / length), DIST_MISSING)
    return tab


def proximity_groups(prox):
    """Drug slots grouped by an IDENTICAL proximity row: a list of index lists.

    Two drugs in one group are indistinguishable to a model whose only drug
    input is the distance channel, so the groups are what a shuffle control has
    to preserve. Over the eleven modelled drugs there are ten groups
    (LEVOFLOXACIN and MOXIFLOXACIN share the fluoroquinolone QRDR site, so they
    share a row); over seventeen there are eleven, the extra one being every
    never-trained drug at once with no distance anywhere.
    """
    prox = np.asarray(prox, np.float32)
    groups = []
    for i in range(prox.shape[0]):
        for g in groups:
            if np.array_equal(prox[i], prox[g[0]]):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def shuffle_proximity_rows(prox, seed, keep=()):
    """`prox` with its per-drug rows PERMUTED across drugs: the distance
    shuffle control. Returns (shuffled table, {drug slot: slot it now reads}).

    The control the distance channel needs is not "destroy the distances" --
    that is the no-distance floor -- but "keep every drug a unique key and
    break the drug -> geometry correspondence". So the permutation is over
    `proximity_groups`, not over drug slots:

      * drugs that shared a row still share one, so a shuffle cannot hand the
        model a finer drug identifier than the unshuffled arm had (without
        this, LEVOFLOXACIN and MOXIFLOXACIN become distinguishable under the
        shuffle and indistinguishable without it, and the control would be
        testing capacity rather than geometry);
      * the permutation over groups is a derangement where one exists, so no
        group keeps its own row;
      * slots in `keep` (held-out drugs) are left alone, so their channel stays
        physically correct and the held-out read-out is still a read-out of the
        real representation. They are also left OUT of the grouping, so a
        trained drug that shares its site with a held-out one (RIFAMPICIN with
        RIFABUTIN under `--extra-drug-sites`) is still shuffled.

    The permutation is over groups, not over rows, so a row that two drugs
    shared is replaced by one group's row and the number of copies of each
    distinct row changes. The table is still 'every drug reads some trained
    drug's real geometry', which is what the control needs.

    `seed` is its own stream: it does not touch the global rng, so the shuffled
    and unshuffled arms differ in the table and in nothing else.
    """
    prox = np.array(prox, np.float32, copy=True)
    keep = {int(k) for k in keep}
    free = [i for i in range(prox.shape[0]) if i not in keep]
    groups = []
    for i in free:
        for g in groups:
            if np.array_equal(prox[i], prox[g[0]]):
                g.append(i)
                break
        else:
            groups.append([i])
    rng = np.random.default_rng(int(seed))
    order = list(range(len(groups)))
    if len(order) > 1:
        for _ in range(1000):
            perm = list(rng.permutation(order))
            if all(p != k for k, p in enumerate(perm)):
                order = perm
                break
        else:                                   # pragma: no cover - 1000 draws
            raise RuntimeError("no derangement of the proximity groups found")
    rows = {i: i for i in sorted(keep)}
    for k, g in enumerate(groups):
        src = groups[order[k]][0]
        for i in g:
            rows[i] = src
    out = np.array(prox, np.float32, copy=True)
    for i, src in sorted(rows.items()):
        out[i] = prox[src]
    return out, rows


class LocusFusionNet(nn.Module):
    def __init__(self, loci, kept, drugs, prox=None, dist_drugs=(), max_variants=16,
                 c_base=C_BASE, prox_mode="per_drug", null_token="projected",
                 d_model=128, nhead=4, dropout=0.1, enc_layers=2, enc_dim_ff=256,
                 fusion_layers=2, fusion_dim_ff=256, pos_dims=32,
                 locus_encoder="adapter", summary_norm="keyed", hidden=256, out_bias=None,
                 locus_emb="token", genome_pos="none", locus_pos=None,
                 locus_mask=None, locus_mask_p=1.0, locus_mask_seed=0, drop_slots=()):
        """`locus_mask` is the confound mask IN THE FORWARD PASS: an
        (n_drugs, n_loci) bool array, True where that drug may not read the
        locus (`modalities/confound.py`). The locus axis keeps its full size --
        the hidden loci are removed as attention keys at the across-locus stage
        and at the readout, exactly as DrugFusion does it -- so this is NOT the
        same model as `--mask-confounders`, which drops the loci from the input
        and leaves a physically smaller model with no unmasked score at all.

        `locus_mask_p` < 1 hides a random subset of each drug's hidden loci per
        training step and nothing in eval (`modalities.confound.MaskPolicy`);
        `p = 1`, the default, is the fixed mask in training and in eval and
        draws no random numbers. `locus_mask_mode` forces a regime for scoring.

        `drop_slots` is the modality ablation: SLOTS groups (layout.py) removed
        from the token before `tok_proj`, which then reads a narrower token.
        The input `feat` keeps its cached width `c_base`; the columns are
        selected at the top of `tokens()`. `is_null` cannot be dropped.
        Removed rather than zeroed, so `n_params` and `describe_input` state
        what the model can read.

        `enc_layers=0` is the attention-stage ablation "no within-locus stage":
        no stage-1 encoder exists, and each locus vector is the mean of its
        valid normed tokens ([NULL] included, so a locus with no variant is its
        [NULL] token). `fusion_layers=0` is the mirror ablation, already used by
        DrugFusion (`la_nofuse`): no across-locus stage.
        """
        super().__init__()
        if locus_emb not in LOCUS_EMBS:
            raise ValueError(f"locus_emb must be one of {LOCUS_EMBS}")
        if genome_pos not in GENOME_POS:
            raise ValueError(f"genome_pos must be one of {GENOME_POS}")
        if locus_encoder not in LOCUS_ENCODERS:
            raise ValueError(f"locus_encoder must be one of {LOCUS_ENCODERS}")
        if summary_norm not in SUMMARY_NORMS:
            raise ValueError(f"summary_norm must be one of {SUMMARY_NORMS}")
        if null_token not in NULL_TOKENS:
            raise ValueError(f"null_token must be one of {NULL_TOKENS}")
        self.null_token = null_token
        if d_model % nhead or pos_dims % 2:
            raise ValueError("d_model must divide by nhead and pos_dims must be even")
        self.loci, self.drugs, self.dist_drugs = list(loci), list(drugs), list(dist_drugs)
        n_loci, n_drugs, n_dist = len(self.loci), len(self.drugs), len(self.dist_drugs)
        if prox is None:
            prox = np.full((n_dist, n_loci, 1), DIST_MISSING, np.float32)
        prox = torch.as_tensor(np.asarray(prox, np.float32))
        if tuple(prox.shape[:2]) != (n_dist, n_loci):
            raise ValueError(f"prox is {tuple(prox.shape)}, want ({n_dist}, {n_loci}, P+1)")
        self.register_buffer("prox", prox)
        self.register_buffer("kept", torch.as_tensor(np.asarray(kept, np.float32)).clamp_min(1))
        self.max_variants, self.pos_dims = int(max_variants), int(pos_dims)
        self.c_base = int(c_base)
        self.drop_slots = tuple(s for s in SLOTS if s in set(drop_slots))
        if set(drop_slots) - set(SLOTS) or "is_null" in self.drop_slots:
            raise ValueError(f"drop_slots must name SLOTS other than is_null, got {drop_slots}")
        if not self.drop_slots:
            self.chan_idx = None
        else:
            if self.c_base != C_BASE:
                raise ValueError("drop_slots selects from the C_BASE-wide cached token")
            keep = kept_channels(self.drop_slots)
            # not persistent: the state_dict of an ablated model has the same
            # keys as any other, and the selection is rebuilt from the config
            self.register_buffer("chan_idx", torch.as_tensor(keep, dtype=torch.long),
                                 persistent=False)
            self.c_base = len(keep)
        self.null_ch = kept_channels(self.drop_slots).index(SLOTS["is_null"][0])
        # "per_drug": one proximity channel per drug in the set, all present in
        # every token, so stage 1 is drug-independent and runs once per isolate.
        # "single": TWO channels -- the proximity for the drug being scored, and
        # a flag saying whether we have a distance for it at all. The token then
        # depends on the drug, so stage 1 must run per (isolate, drug); the
        # payoff is that the genotype input stops being indexed by the training
        # drug set, which is what a genuinely unseen drug requires.
        if prox_mode not in ("per_drug", "single"):
            raise ValueError(f"prox_mode must be 'per_drug' or 'single', got {prox_mode!r}")
        self.prox_mode = prox_mode
        self.c_tok = self.c_base + (2 if prox_mode == "single" else n_dist)
        self.config = dict(loci=self.loci, drugs=self.drugs, dist_drugs=self.dist_drugs,
                           max_variants=self.max_variants, c_base=self.c_base,
                           d_model=d_model, nhead=nhead,
                           dropout=dropout, enc_layers=enc_layers, enc_dim_ff=enc_dim_ff,
                           fusion_layers=fusion_layers, fusion_dim_ff=fusion_dim_ff,
                           pos_dims=pos_dims, locus_encoder=locus_encoder,
                           summary_norm=summary_norm, hidden=hidden, out_bias=out_bias,
                           prox_mode=prox_mode, null_token=null_token,
                           locus_emb=locus_emb, genome_pos=genome_pos,
                           locus_pos=(None if locus_pos is None else
                                      np.asarray(locus_pos, float).tolist()))
        # c_base above is the INPUT width (49); the ablation is recorded only
        # when used, so every other checkpoint's config is unchanged
        self.config["c_base"] = int(c_base)
        if self.drop_slots:
            self.config["drop_slots"] = list(self.drop_slots)

        # the confound mask, if any. Added to `config` only when it exists, so
        # every checkpoint written before this parameter is unchanged.
        self.masked = locus_mask is not None
        self.mask_policy = None
        if float(locus_mask_p) != 1.0 and not self.masked:
            raise ValueError("locus_mask_p thins a locus_mask; there is none to thin")
        if self.masked:
            lm = torch.as_tensor(np.asarray(locus_mask, bool))
            if tuple(lm.shape) != (n_drugs, n_loci):
                raise ValueError(f"locus_mask is {tuple(lm.shape)}, want ({n_drugs}, {n_loci})")
            if bool(lm.all(dim=1).any()):
                # every key masked -> the readout's softmax normalises an
                # all -inf row and the logits come back NaN
                raise ValueError("locus_mask hides every locus from some drug")
            self.register_buffer("locus_mask", lm)
            from modalities.confound import MaskPolicy    # slow import, mask-only
            self.mask_policy = MaskPolicy(locus_mask_p, locus_mask_seed)
            self.config["locus_mask"] = lm.cpu().tolist()
            self.config["locus_mask_p"] = self.mask_policy.p
            self.config["locus_mask_seed"] = self.mask_policy.seed

        self.tok_proj = nn.Linear(self.c_tok, d_model)
        self.pos_proj = nn.Linear(pos_dims, d_model)
        self.null_proj = nn.Linear(2, d_model)
        # created only when it is read, so a "none" model's parameter count is
        # honest; a checkpoint from before this flag has no `locus_emb` key in
        # its config, takes the "token" default and loads as it always did
        self.locus_emb = nn.Embedding(n_loci, d_model) if locus_emb == "token" else None
        self.null_emb = nn.Embedding(n_loci, d_model)
        self.tok_norm = nn.LayerNorm(d_model)
        if self.locus_emb is not None:
            nn.init.trunc_normal_(self.locus_emb.weight, std=0.02)
        nn.init.trunc_normal_(self.null_emb.weight, std=0.02)

        self.genome_pos = genome_pos
        if genome_pos != "none":
            # `locus_pos=None` is for rebuilding a trained model from its config
            # alone: the buffer is then filled by the state_dict. A training
            # runner must pass the real positions.
            feats = (torch.zeros(n_loci, pos_dims + 1) if locus_pos is None else
                     genome_pos_features(locus_pos, pos_dims,
                                         shuffle=genome_pos.endswith("shuffled")))
            if feats.shape[0] != n_loci:
                raise ValueError(f"locus_pos has {feats.shape[0]} rows, want {n_loci}")
            self.register_buffer("genome_pos_feat", feats)
            self.genome_pos_proj = nn.Linear(pos_dims + 1, d_model)
            nn.init.zeros_(self.genome_pos_proj.weight)     # starts as no position
            nn.init.zeros_(self.genome_pos_proj.bias)

        self.locus_encoder = locus_encoder
        if locus_encoder == "adapter":
            self.film_scale = nn.Parameter(torch.zeros(n_loci, d_model))
            self.film_shift = nn.Parameter(torch.zeros(n_loci, d_model))
        else:
            self.film_scale = self.film_shift = None

        def encoder(layers, ff):
            return nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, nhead, ff, dropout=dropout,
                                           batch_first=True, norm_first=True),
                layers, enable_nested_tensor=False)
        # enc_layers=0: no stage-1 encoder at all (an empty list), see encode_loci
        self.encoders = nn.ModuleList(encoder(enc_layers, enc_dim_ff) for _ in
                                      range((n_loci if locus_encoder == "per_locus" else 1)
                                            if enc_layers else 0))
        self.summ_norm = KeyedTokenNorm(n_loci, d_model) if summary_norm == "keyed" else None
        self.fusion = encoder(fusion_layers, fusion_dim_ff)

        self.drug_queries = nn.Parameter(torch.zeros(n_drugs, d_model))
        nn.init.trunc_normal_(self.drug_queries, std=0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc_out = nn.Linear(hidden, 1)
        if out_bias is not None:
            with torch.no_grad():
                self.fc_out.bias.fill_(float(out_bias))

    def tokens(self, feat, coord, valid, site_pos, drug_j=None):
        """Batch tensors -> (x, coord, valid) with the [NULL] slot prepended and
        the proximity channels appended: (B, L, 1 + V, c_tok).

        `drug_j` names the drug being scored and is required when
        `prox_mode="single"`; it is ignored in "per_drug" mode, where every
        drug's channel is present at once.
        """
        if self.chan_idx is not None:
            feat = feat.index_select(-1, self.chan_idx)        # the modality ablation
        B, L, V, _ = feat.shape
        dev, dt = feat.device, feat.dtype
        if self.dist_drugs:
            P = self.prox.shape[-1] - 1
            idx = site_pos.long()
            idx = torch.where(idx < 0, torch.full_like(idx, P), idx.clamp(max=P))
            tbl = self.prox.permute(1, 2, 0)                          # (L, P+1, n_dist)
            li = torch.arange(L, device=dev).view(1, L, 1).expand(B, L, V)
            dist = tbl[li, idx].to(dt)                               # (B, L, V, n_dist)
            if self.prox_mode == "single":
                if drug_j is None:
                    raise ValueError("prox_mode='single' needs drug_j: the token "
                                     "carries the queried drug's distance only")
                one = dist[..., int(drug_j):int(drug_j) + 1]          # (B, L, V, 1)
                # DIST_MISSING marks "no structure for this (drug, locus)". Split
                # that sentinel into a value and an explicit flag, so "we do not
                # know" is stated rather than encoded as an out-of-range number.
                known = (one != DIST_MISSING).to(dt)
                dist = torch.cat([torch.where(known > 0, one, torch.zeros_like(one)),
                                  known], -1)                         # (B, L, V, 2)
            feat = torch.cat([feat, dist], -1)
        null = torch.zeros(B, L, 1, self.c_tok, device=dev, dtype=dt)
        null[..., self.null_ch] = 1.0
        if self.prox_mode == "single":
            null[..., self.c_base:] = 0.0          # value 0, flag 0 = "unknown"
        else:
            null[..., self.c_base:] = DIST_MISSING
        x = torch.cat([null, feat], 2)
        # padding slots are masked out of attention; zero them so nothing leaks
        x[:, :, 1:] = x[:, :, 1:] * valid.unsqueeze(-1).to(dt)
        coord = torch.cat([torch.zeros(B, L, 1, device=dev, dtype=dt), coord * valid.to(dt)], 2)
        valid = torch.cat([torch.ones(B, L, 1, device=dev, dtype=torch.bool), valid], 2)
        return x, coord, valid

    def encode_loci(self, feat, coord, valid, site_pos, n_occ, drug_j=None):
        """Stage 1: tokens -> one vector per locus, (B, n_loci, d_model).

        Under `prox_mode="per_drug"` this is drug-independent -- every drug's
        proximity channel is read here, whichever drug is being asked about, and
        `drug_j` is ignored -- so a DrugFusion arm runs it once per isolate and
        repeats only `fuse` and `readout` per drug. Under `prox_mode="single"`
        the tokens carry only drug `drug_j`'s channel, so it runs once per
        (isolate, drug) and no arm shares it between drugs.
        """
        x, coord, valid = self.tokens(feat, coord, valid, site_pos, drug_j=drug_j)
        B, L, T, _ = x.shape
        li = torch.arange(L, device=x.device)
        n_occ = n_occ.to(x.dtype)
        stats = torch.stack([torch.log1p(n_occ), n_occ / self.kept], -1)       # (B, L, 2)

        tok = self.tok_proj(x) + self.pos_proj(_sinusoid(coord, self.pos_dims))
        if self.locus_emb is not None:
            tok = tok + self.locus_emb(li).view(1, L, 1, -1)
        if self.null_token == "codebook":
            # the summary token is its locus's learned vector, full stop: no
            # projection of the empty channels, no second locus embedding.
            tok = torch.cat([(self.null_emb(li).unsqueeze(0) + self.null_proj(stats)
                              ).unsqueeze(2), tok[:, :, 1:]], dim=2)
        else:
            tok[:, :, 0] = (tok[:, :, 0] + self.null_emb(li).unsqueeze(0)
                            + self.null_proj(stats))
        if self.film_scale is not None:
            tok = tok * (1.0 + self.film_scale.view(1, L, 1, -1)) + self.film_shift.view(1, L, 1, -1)
        tok = self.tok_norm(tok) * valid.unsqueeze(-1).to(tok.dtype)

        pad = ~valid
        if not len(self.encoders):
            # no within-locus stage: the locus is the mean of its valid tokens
            # (padding is already zeroed above; [NULL] is always valid)
            v = valid.unsqueeze(-1).to(tok.dtype)
            out = tok.sum(2) / v.sum(2)
            return self.summ_norm(out, li) if self.summ_norm is not None else out
        if self.locus_encoder == "per_locus":
            z = torch.stack([enc(tok[:, i], src_key_padding_mask=pad[:, i])
                             for i, enc in enumerate(self.encoders)], 1)
        else:
            z = self.encoders[0](tok.reshape(B * L, T, -1),
                                 src_key_padding_mask=pad.reshape(B * L, T)).reshape(B, L, T, -1)
        out = z[:, :, 0]
        if self.summ_norm is not None:
            out = self.summ_norm(out, li)
        return out

    def fuse(self, z, attn_bias=None, key_padding_mask=None):
        """Stage 2: the across-locus transformer. `attn_bias` is an additive
        float mask over (key) loci, (B * nhead, n_loci, n_loci) — DrugFusion's
        A4 bias and A5 locus mask; None reproduces v5_fixed. `key_padding_mask`
        is a boolean (B, n_loci), True on a locus no other locus may read —
        DrugFusion's confound mask. With `fusion_layers=0` there is no
        across-locus stage and `z` passes through (nn.TransformerEncoder cannot
        run with zero layers).

        With `genome_pos` on, the locus-level position is added here, to
        whatever the caller hands in -- for DrugFusion's A3 that is the FiLM'd
        locus vectors, so the position enters after the drug has scaled them.
        It is added with zero fusion layers as well, where it reaches the
        readout's keys directly."""
        if self.genome_pos != "none":
            z = z + self.genome_pos_proj(self.genome_pos_feat).to(z.dtype).unsqueeze(0)
        if not len(self.fusion.layers):
            return z
        return self.fusion(z, mask=attn_bias, src_key_padding_mask=key_padding_mask)

    def attend(self, keys, q, attn_bias=None, key_padding_mask=None):
        """The readout's cross-attention on its own: queries `q` (B, n_q, d)
        read `keys` (B, n_loci, d) -> (B, n_q, d). `readout` is `score(attend)`;
        DrugFusion's A6 puts a latent stage between the two."""
        pooled, _ = self.pool_attn(q, keys, keys, attn_mask=attn_bias,
                                   key_padding_mask=key_padding_mask, need_weights=False)
        return pooled

    def score(self, pooled):
        """The readout head: (..., d_model) -> (...) logits."""
        return self.fc_out(F.relu(self.fc1(self.norm(pooled)))).squeeze(-1)

    def readout(self, fused, q, attn_bias=None, return_attn=False):
        """Cross-attend `fused` from queries `q` (B, n_q, d_model) and score.
        Returns (B, n_q) logits. `attn_bias` is an additive float mask,
        (B * nhead, n_q, n_loci)."""
        pooled, attn = self.pool_attn(q, fused, fused, attn_mask=attn_bias,
                                      need_weights=return_attn)
        logits = self.fc_out(F.relu(self.fc1(self.norm(pooled)))).squeeze(-1)
        return (logits, attn) if return_attn else logits

    @contextlib.contextmanager
    def locus_mask_mode(self, mode):
        """Score inside this block with the confound mask forced on ("fixed")
        or off ("off"), whatever this model was trained with. A model built
        without `locus_mask` has only one regime and this is a no-op on it."""
        if self.mask_policy is None:
            yield self
            return
        with self.mask_policy.override(mode):
            yield self

    def hidden_now(self):
        """The (n_drugs, n_loci) confound mask in force for this pass, or None
        (= the unmasked model, which then takes the unmasked path below)."""
        if not self.masked:
            return None
        return self.mask_policy.apply(self.locus_mask, self.training)

    def forward(self, feat, coord, valid, site_pos, n_occ, return_attn=False):
        z = self.encode_loci(feat, coord, valid, site_pos, n_occ)
        hid = self.hidden_now()
        q = self.drug_queries.unsqueeze(0).expand(z.shape[0], -1, -1)
        if hid is None:
            fused = self.fuse(z)
            return self.readout(fused, q, return_attn=return_attn)   # (B, n_drugs)
        if return_attn:
            raise ValueError("return_attn is not available under the confound mask: "
                             "the masked read-out is attend() + score()")
        # The hidden loci are removed as keys from BOTH the across-locus stage
        # and the readout, per drug, so a hidden locus cannot reach the logit
        # directly or through an allowed locus. Stage 1 above ran once and is
        # shared, exactly as in DrugFusion's masked branch; the loop is over the
        # output queries, and a specialist has one.
        B, out = z.shape[0], []
        for j in range(len(self.drugs)):
            kpm = hid[j].unsqueeze(0).expand(B, -1)
            zj = z * (~kpm).unsqueeze(-1)
            fused = self.fuse(zj, key_padding_mask=kpm)
            out.append(self.score(self.attend(fused, q[:, j:j + 1], key_padding_mask=kpm)))
        return torch.cat(out, dim=1)                                 # (B, n_drugs)
