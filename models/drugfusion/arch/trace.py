"""
The trained canonical DrugFusion model and one real forward pass, as frozen data.

    python -m models.drugfusion.arch.trace          # the full audit, writes nothing

Every figure module in `models/drugfusion/arch/` reads its numbers from here and
from nowhere else, so no figure can show something the model does not do. The
single entry point is memoised:

    tr = trace.load()            # -> Trace, the model and every tensor
    f  = trace.facts(tr)         # -> dict, every number the prose may print

What is real
------------
* **the weights** -- `CKPT`, the run's own best-fold checkpoint, loaded as
  `train.py` saved it. Structure (token width, layer counts, the three
  removals) is read from `ck["config"]` and `ck["state_dict"]`, NEVER from the
  run JSON: `--no-distance` runs misreport their own token width there
  (`train.py:419` adds `len(drugs)` unconditionally), so the JSON claims 60
  channels and eleven `site_proximity:*` channels this model never had.
* **the isolate** -- one row of the multi-drug token cache, read through a
  memory map of the uncompressed .npz, so the 1.1 GB cache is never loaded.
  Because the cache is touched at all, this module must run in a job and not on
  the login node.
* **every intermediate** -- captured with forward hooks on the real modules and
  by calling the real stages, so nothing is re-implemented. The trace is
  asserted equal to `net.forward` for all 11 drugs, and its P(S) is asserted
  equal to the run's own saved test predictions for this isolate.

The three rates
---------------
1. once per isolate -- the genotype tokens and stage 1 (323 token slots);
2. once per drug -- the drug tower, batched over all 11 drugs, never sees an
   isolate;
3. once per (isolate, drug) pair -- FiLM, stage 2, the readout, the logit.

The no-variant counterfactual
-----------------------------
`Trace.z_novariant` is stage 1 run on the *same isolate with every changed
position replaced by the reference base*. In this tokenizer a position equal to
H37Rv produces no token at all, so "reference everywhere" is exactly "no
variant tokens": `valid` all False, `n_occ` (changed columns before the cap) 0,
`feat`/`coord` zeroed and `site_pos` at its -1 "no position" sentinel. Stage 1
then sees only the 19 [NULL] summary tokens, each carrying its locus codebook
vector and an occupancy of 0/kept. `_counterfactual_is_exact` asserts that
leaving `feat`, `coord` and `site_pos` at their real values and only clearing
`valid` and `n_occ` gives the identical result, i.e. that nothing of the
variants survives the mask and the counterfactual is a clean "no changed
positions".
"""
from __future__ import annotations

import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.drugfusion import features as ft                           # noqa: E402
from models.drugfusion import representations as reps                  # noqa: E402
from models.drugfusion.network import DrugFusionNet                    # noqa: E402
from models.locusfusion.layout import (C_BASE, CONSEQUENCES,           # noqa: E402
                                       RESIDUE_SYMBOLS, SLOTS, channel_names)
from models.locusfusion.network import LF_DEFAULTS                     # noqa: E402

#: the canonical run: arm A3, `genes_dense`, three removals from LF v5_fixed
RUN = "df_Z_LEAN_L2"
CKPT = ROOT / "outputs" / "model_weights_df" / RUN / "MULTIDRUG" / "best.pt"
PRED = ROOT / "outputs" / "results" / "drugfusion" / RUN / "MULTIDRUG_test_predictions.csv"
CACHE = ROOT / "outputs" / "token_cache_lf" / "tokens_multidrug11_nosyn_res_6e00647ca1.npz"
#: a TEST isolate of this checkpoint's split, with katG 315 and rpoB 450 changed
ISOLATE = "SAMEA1118476"
EXAMPLE_DRUG = "ISONIAZID"
SECOND_DRUG = "RIFAMPICIN"

#: the parameter blocks, as a partition of every named parameter of the net
PARAM_BLOCKS = (("genotype_tower", "geno."), ("drug_tower", "drug_tower."),
                ("film", "film."), ("q_proj", "q_proj."))
#: float tolerance for "the trace is the model"
ATOL = 1e-5


# ---------------------------------------------------------------- the dataclass
@dataclass(eq=False)
class Trace:
    """The model, the isolate, and every tensor of one forward pass.

    Tensors are numpy float32 with the batch axis dropped, except `z` and
    `z_novariant`, which keep it as (1, n_loci, d_model). L = 19 loci,
    T = 1 + max_variants = 17 token slots per locus, C = 49 channels,
    D = 11 drugs, d = 128, G = 3 gene-token slots per drug.
    """

    # ---- the model -----------------------------------------------------------
    net: Any                       # DrugFusionNet, eval mode, on CPU
    repr_: Any                     # DrugRepr rebuilt from the checkpoint config
    ck: dict                       # the raw checkpoint
    cfg: dict                      # ck["config"]
    drugs: list                    # (D,) drug names, the model's own order
    loci: list                     # (L,) locus names, the model's own order
    kept: np.ndarray               # (L,) int, alignment columns kept per locus
    ckpt: Path
    isolate: str

    # ---- the input -----------------------------------------------------------
    xb: dict                       # batch of one: feat/coord/valid/site_pos/n_occ
    Y: np.ndarray                  # (D,) 0 = R, 1 = S, -1 = no label
    meta: dict                     # the token cache's meta block

    # ---- genotype side -------------------------------------------------------
    x: np.ndarray                  # (L, T, C) the token tensor entering stage 1
    addends: dict                  # 5 x (L, T, d): what the stage-1 token sums
    tok_emb: np.ndarray            # (L, T, d) LayerNorm(sum of addends) * valid
    stage1_tokens: np.ndarray      # (L, T, d) stage-1 transformer output, all slots
    valid: np.ndarray              # (L, T) bool, token present
    pad: np.ndarray                # (L, T) bool, ~valid: masked out of attention
    is_null: np.ndarray            # (L, T) bool, the [NULL] summary slot
    n_occ: np.ndarray              # (L,) int, changed columns before the cap
    occupied: np.ndarray           # (L,) float, n_occ / kept
    coord: np.ndarray              # (L, T) float, codons from the start codon
    channels: list                 # (C,) channel names, layout.channel_names
    groups: list                   # [(group, lo, hi)] channel-group spans
    locus_kind: list               # (L,) "protein" / "rna" / ...
    token_rows: list               # [(locus index, slot, label)] for occupied slots
    z: np.ndarray                  # (1, L, d) stage-1 output, the [NULL] slot
    z_novariant: np.ndarray        # (1, L, d) the same with no changed positions

    # ---- drug side -----------------------------------------------------------
    drug_tokens_in: np.ndarray     # (D, G, d) gene tokens before the transformer
    drug_tokens_out: np.ndarray    # (D, G, d) gene tokens after it
    drug_tok_mask: np.ndarray      # (D, G) bool, a real gene token
    gene_names: list               # (D,) lists of gene names, one per token
    targets: dict                  # drug -> its target loci present in `loci`
    u_d: np.ndarray                # (D, d) the drug vector

    # ---- the join ------------------------------------------------------------
    gamma: np.ndarray              # (D, d) FiLM scale (applied as 1 + gamma)
    beta: np.ndarray               # (D, d) FiLM shift
    q: np.ndarray                  # (D, d) readout query, q_proj(u_d)
    z_prime: np.ndarray            # (D, L, d) z * (1 + gamma) + beta
    fused: np.ndarray              # (D, L, d) stage-2 output
    attn: np.ndarray               # (D, L) readout attention, mean over heads
    logits: np.ndarray             # (D,)
    p_s: np.ndarray                # (D,) sigmoid(logits) = P(susceptible)
    y: np.ndarray                  # (D,) 0 = R, 1 = S, -1 = no label
    labelled: np.ndarray           # (D,) bool, y != -1
    p_s_saved: np.ndarray          # (D,) the run's own saved test P(S)

    # ---- audit ---------------------------------------------------------------
    audit: dict                    # what every assertion actually compared

    # convenience, used by every figure module
    @property
    def j(self):
        """The index of EXAMPLE_DRUG."""
        return self.drugs.index(EXAMPLE_DRUG)

    @property
    def j2(self):
        """The index of SECOND_DRUG."""
        return self.drugs.index(SECOND_DRUG)


# ------------------------------------------- one isolate, without the whole cache
def _member(path, name):
    """Memory-map one array of an uncompressed .npz.

    The .npy header's `fortran_order` is honoured: this cache stores `Y`
    column-major, and reading it C-major silently returns a different isolate's
    labels (`models/drugfusion/fig_matrices.py` did exactly that, which is why
    it was deleted on 2026-11-19).
    """
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path} is compressed; {name} cannot be memory-mapped")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(head[26:28], "little")
                + int.from_bytes(head[28:30], "little"))
        version = np.lib.format.read_magic(fh)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(fh)
        return np.memmap(path, dtype=dtype, mode="r", offset=fh.tell(), shape=shape,
                         order="F" if fortran else "C")


def _one_row(cache, name, i):
    return np.array(_member(cache, name)[i:i + 1])


def load_isolate(cache=CACHE, isolate=ISOLATE):
    """One isolate's token arrays as a batch of one, its labels, and the meta."""
    with zipfile.ZipFile(cache) as z:
        meta = json.loads(str(np.lib.format.read_array(z.open("meta.npy"))))
    i = meta["isolate_ids"].index(isolate)
    xb = {k: torch.as_tensor(_one_row(cache, k, i))
          for k in ("feat", "coord", "valid", "site_pos", "n_occ")}
    xb["coord"] = xb["coord"].float()            # as train.Data does
    y = np.asarray(_member(cache, "Y")[i], np.float32)
    kept = np.asarray(_member(cache, "kept"), np.int64)
    return xb, y, kept, meta


# ---------------------------------------------------------------- the trained net
def load_model(ckpt=CKPT):
    """The checkpoint's model, rebuilt from its own config and state_dict."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, sd = ck["config"], ck["state_dict"]
    drugs = list(cfg["drugs"])
    # `train.py` fits the continuous scaler on the TRAINED drugs; this run held
    # none out, so the trained set is every drug. The buffer comparison below is
    # what proves the rebuilt representation is the one the run trained on.
    repr_ = reps.build(cfg["drug_repr"]["repr"], drugs, fit_drugs=list(drugs),
                       shuffle_seed=None)
    cap = {k: cfg[k] for k in LF_DEFAULTS if k in cfg}
    net = DrugFusionNet(cfg["loci"], np.asarray(ck["kept"]), drugs, repr_,
                        arm=cfg["arm"],
                        prox=(sd["geno.prox"].numpy() if "geno.prox" in sd else None),
                        dist_drugs=cfg["dist_drugs"], max_variants=cfg["max_variants"],
                        drug_d=cfg.get("drug_d", 0),
                        drug_encoder=cfg.get("drug_encoder", 1), **cap)
    net.load_state_dict(sd)
    net.eval()
    return net, repr_, ck


def param_blocks(net):
    """{block: n_params} as a partition of every named parameter, and the total."""
    out = {name: 0 for name, _ in PARAM_BLOCKS}
    for n, p in net.named_parameters():
        hit = [name for name, pre in PARAM_BLOCKS if n.startswith(pre)]
        assert len(hit) == 1, f"parameter {n} falls in blocks {hit}, want exactly one"
        out[hit[0]] += p.numel()
    total = sum(p.numel() for p in net.parameters())
    assert sum(out.values()) == total, \
        f"blocks sum to {sum(out.values())}, the net has {total} parameters"
    return out, total


# ----------------------------------------------------------- structural assertions
def check_structure(net, ck):
    """The checkpoint is self-consistent, and the three removals are real.

    Everything compared here is derived from the checkpoint; nothing is typed in.
    Returns what was compared, for the audit print.
    """
    cfg, sd = ck["config"], ck["state_dict"]
    g = net.geno
    a = {}

    # token width from the input projection's weight, then cross-checked
    width = int(sd["geno.tok_proj.weight"].shape[1])
    a["token_width"] = width
    assert width == g.c_tok, f"tok_proj reads {width}, the net builds {g.c_tok}"
    assert width == len(channel_names(g.dist_drugs, g.prox_mode)), \
        "the channel-name layout disagrees with the input projection"
    assert width == C_BASE + len(g.dist_drugs), \
        f"width {width} != C_BASE {C_BASE} + {len(g.dist_drugs)} distance channels"

    blocks, total = param_blocks(net)
    a["params"], a["n_params"] = blocks, total

    # removal 1: the binding-site distance channels.
    # The contract says `geno.prox` is ABSENT from the state_dict. It is not:
    # LocusFusionNet always registers the buffer, so the key is there with shape
    # (0, 19, 1) -- EMPTY. That emptiness, not the key's absence, is the
    # evidence `--no-distance` took effect, so that is what is asserted.
    prox_keys = [k for k in sd if k.split(".")[-1] == "prox"]
    assert prox_keys == ["geno.prox"], f"unexpected proximity buffers {prox_keys}"
    assert int(sd["geno.prox"].numel()) == 0, \
        f"geno.prox holds {int(sd['geno.prox'].numel())} distances; want none"
    assert list(cfg["dist_drugs"]) == [] and list(g.dist_drugs) == [], \
        "the model still reads binding-site distances"
    assert not [n for n in channel_names(g.dist_drugs, g.prox_mode)
                if n.startswith("site_proximity")], \
        "a site_proximity channel survived --no-distance"
    a["prox"] = f"geno.prox present but empty, {tuple(sd['geno.prox'].shape)}"

    # removal 2: the per-locus FiLM adapter
    adapter = [k for k in sd if k.split(".")[-1] in ("film_scale", "film_shift")]
    assert adapter == [], f"per-locus adapter present: {adapter}"
    assert g.film_scale is None and g.film_shift is None
    assert cfg["locus_encoder"] == "shared" and len(g.encoders) == 1, \
        f"locus_encoder is {cfg['locus_encoder']} with {len(g.encoders)} encoders"
    a["adapter"] = "absent (locus_encoder=shared, one shared stage-1 encoder)"

    # removal 3: the keyed summary norm
    keyed = [k for k in sd if "summ_norm" in k]
    assert keyed == [], f"keyed summary norm present: {keyed}"
    assert g.summ_norm is None and cfg["summary_norm"] == "none"
    a["keyed_norm"] = "absent (summary_norm=none)"

    # what each removal cost, from this model's own dimensions
    d, L, D = net.d_model, len(g.loci), len(net.drugs)
    a["removed"] = {"distance_channels": D * d, "locus_adapter": 2 * L * d,
                    "keyed_summary_norm": 2 * L * d}
    a["params_without_removals"] = total + sum(a["removed"].values())

    # the arm and the rate structure the figures draw
    assert net.arm == "A3", f"the canonical model is arm A3, this is {net.arm}"
    assert g.prox_mode != "single", \
        "prox_mode='single' makes stage 1 per drug; the canonical model is per_drug"
    assert net.repr_kind == "dense_tokens" and net.repr_name.startswith("genes_dense")
    return a


def check_representation(net, repr_):
    """The representation rebuilt from cfg is the one baked into the buffers."""
    pairs = {"cat": repr_.cat, "cont": repr_.cont, "mask": repr_.mask,
             "ctx_cat": repr_.ctx_cat, "ctx_cont": repr_.ctx_cont, "X": repr_.X}
    buf = {"cat": net.cat, "cont": net.cont, "mask": net.tok_mask,
           "ctx_cat": net.ctx_cat, "ctx_cont": net.ctx_cont, "X": net.U}
    out = {}
    for k, want in pairs.items():
        got = buf[k].numpy()
        want = np.asarray(want)
        assert got.shape == want.shape, f"{k}: buffer {got.shape} != rebuilt {want.shape}"
        if np.issubdtype(got.dtype, np.floating):
            dmax = float(np.abs(got.astype(np.float64) - want.astype(np.float64)).max())
            assert dmax < 1e-6, f"{k} differs from the buffer by {dmax:.2e}"
            out[k] = f"{tuple(got.shape)} " + ("exact" if dmax == 0 else f"max {dmax:.1e}")
        else:
            assert np.array_equal(got, want), f"{k} differs from the buffer"
            out[k] = f"{tuple(got.shape)} exact"
    return out


# ------------------------------------------------------------------- the forward pass
def _grab(store, key):
    def hook(_m, _i, out):
        store[key] = out.detach() if torch.is_tensor(out) else out
    return hook


def _novariant_batch(xb, blank_tokens=True):
    """The same isolate with every changed position replaced by the reference.

    A reference position produces no token at all, so this clears `valid` and
    sets `n_occ` (changed columns before the cap) to zero. With
    `blank_tokens=True` the variant channels, coordinates and site positions are
    blanked too, which is the honest statement of "nothing is there";
    `blank_tokens=False` leaves them in place to prove they cannot be read.
    """
    out = dict(xb)
    out["valid"] = torch.zeros_like(xb["valid"])
    out["n_occ"] = torch.zeros_like(xb["n_occ"])
    if blank_tokens:
        out["feat"] = torch.zeros_like(xb["feat"])
        out["coord"] = torch.zeros_like(xb["coord"])
        out["site_pos"] = torch.full_like(xb["site_pos"], -1)
    return out


def _token_rows(x, valid, coord, loci, locus_kind):
    """[(locus index, slot, label)] for every occupied slot, [NULL] first."""
    res0, nres = SLOTS["residue"][0], len(RESIDUE_SYMBOLS)
    cons0, ncons = SLOTS["consequence"][0], len(CONSEQUENCES)
    reg0, reg1 = SLOTS["regulatory"]
    rows = []
    for li, locus in enumerate(loci):
        rows.append((li, 0, "[NULL]"))
        for s in np.flatnonzero(valid[li, 1:]):
            v, c = x[li, 1 + int(s)], float(coord[li, 1 + int(s)])
            if v[reg0:reg1].any():
                lab = f"promoter {round(c * 3):+d} bp"
            elif locus_kind[li] != "protein":
                lab = f"nucleotide {round(c * 3) + 1}"
            else:
                res = RESIDUE_SYMBOLS[int(v[res0:res0 + nres].argmax())]
                cv = v[cons0:cons0 + ncons]
                cons = f", {CONSEQUENCES[int(cv.argmax())]}" if cv.any() else ""
                lab = f"codon {int(np.floor(c)) + 1} to {res}{cons}"
            rows.append((li, 1 + int(s), lab))
    return rows


def forward_trace(net, xb):
    """Every intermediate of arm A3's forward pass for one isolate.

    Stage 1 runs once (prox_mode='per_drug'); FiLM, stage 2 and the readout run
    once per drug. Nothing here re-implements a stage: the addends and the token
    matrices come off forward hooks on the real modules, and the per-drug chain
    calls `geno.fuse` / `geno.readout` themselves. `audit` records that the
    result equals `net.forward`.
    """
    g, D = net.geno, len(net.drugs)
    L, d = len(g.loci), net.d_model
    got = {}
    hooks = [m.register_forward_hook(_grab(got, k)) for k, m in
             (("tok_proj", g.tok_proj), ("pos_proj", g.pos_proj),
              ("null_proj", g.null_proj), ("locus_emb", g.locus_emb),
              ("null_emb", g.null_emb), ("tok_norm", g.tok_norm),
              ("stage1", g.encoders[0]), ("drug_in", net.drug_tower.norm_in))]
    if net.drug_tower.encoder is not None:
        hooks.append(net.drug_tower.encoder.register_forward_hook(_grab(got, "drug_enc")))

    with torch.no_grad():
        # the genotype token tensor and its masks, from the model's own builder
        x, coord, valid = g.tokens(xb["feat"], xb["coord"], xb["valid"], xb["site_pos"])
        # stage 1, once per isolate
        z = g.encode_loci(xb["feat"], xb["coord"], xb["valid"], xb["site_pos"],
                          xb["n_occ"])
        # the drug tower, once per drug, batched over all 11
        u = net.drug_vectors()
        gamma, beta = net.film(u).chunk(2, dim=-1)
        q = net.q_proj(u)
        zp, fused, attn, logit = [], [], [], []
        for j in range(D):                        # once per (isolate, drug) pair
            zf = z * (1.0 + gamma[j].view(1, 1, -1)) + beta[j].view(1, 1, -1)
            fu = g.fuse(zf)
            lo, at = g.readout(fu, q[j].view(1, 1, -1), return_attn=True)
            zp.append(zf[0]), fused.append(fu[0])
            attn.append(at[0, 0]), logit.append(lo[0, 0])
        logits = torch.stack(logit)

    for h in hooks:
        h.remove()

    # the addends of the stage-1 token, as full (1, L, T, d) terms
    with torch.no_grad():
        add = {"tok_proj": got["tok_proj"], "pos_proj": got["pos_proj"],
               "locus_emb": got["locus_emb"].view(1, L, 1, d).expand_as(got["tok_proj"]),
               "null_emb": torch.zeros_like(got["tok_proj"]),
               "null_proj": torch.zeros_like(got["tok_proj"])}
        add["null_emb"][:, :, 0] = got["null_emb"].view(1, L, d)
        add["null_proj"][:, :, 0] = got["null_proj"]
        total = sum(add.values())
        emb = g.tok_norm(total) * valid.unsqueeze(-1).to(total.dtype)
        hooked = got["tok_norm"] * valid.unsqueeze(-1).to(total.dtype)
        # the decomposition is the model's, not a re-derivation of it
        assert torch.allclose(emb, hooked, atol=ATOL), \
            "the stage-1 token is not the sum of the captured addends"

        # the counterfactual, and the proof that it is exactly "no variants"
        cf = _novariant_batch(xb)
        z0 = g.encode_loci(**cf)
        z0_masked_only = g.encode_loci(**_novariant_batch(xb, blank_tokens=False))
        assert torch.allclose(z0, z0_masked_only, atol=0, rtol=0), \
            "clearing `valid` alone differs from blanking the variant tokens"
        # and the trace is the model
        check = net(**xb)[0]
    assert torch.allclose(logits, check, atol=ATOL), "the trace is not net.forward"

    npy = lambda t: t.detach().cpu().numpy()                          # noqa: E731
    t = dict(
        x=npy(x[0]), coord=npy(coord[0]), valid=npy(valid[0]),
        tok_emb=npy(emb[0]),
        addends={k: npy(v[0]) for k, v in add.items()},
        stage1_tokens=npy(got["stage1"]).reshape(L, -1, d),
        z=npy(z), z_novariant=npy(z0),
        drug_tokens_in=npy(got["drug_in"]),
        drug_tokens_out=npy(got.get("drug_enc", got["drug_in"])),
        u_d=npy(u), gamma=npy(gamma), beta=npy(beta), q=npy(q),
        z_prime=np.stack([npy(v) for v in zp]),
        fused=np.stack([npy(v) for v in fused]),
        attn=np.stack([npy(v) for v in attn]),
        logits=npy(logits),
    )
    t["audit"] = {
        "trace_vs_forward_max_abs": float(np.abs(t["logits"] - npy(check)).max()),
        "addends_max_abs": float(np.abs(npy(emb) - npy(hooked)).max()),
        "counterfactual": "valid=False, n_occ=0; identical with the variant "
                          "channels left in place (exact equality)",
    }
    return t


def saved_predictions(drugs, isolate=ISOLATE, pred=PRED):
    """The run's own saved test P(S) and label for this isolate, per drug."""
    import pandas as pd
    df = pd.read_csv(pred, dtype={"New_ID": str}).set_index("New_ID")
    if isolate not in df.index:
        raise ValueError(f"{isolate} is not in {pred}; it is not a test isolate")
    row = df.loc[isolate]
    return (np.array([float(row[f"P_S_{d}"]) for d in drugs], np.float32),
            np.array([float(row[f"y_{d}"]) for d in drugs], np.float32))


# -------------------------------------------------------------------------- load
_MEMO: dict = {}


def load(ckpt=CKPT, isolate=ISOLATE):
    """The trained canonical model and one real forward pass. Memoised."""
    key = (str(ckpt), str(isolate))
    if key not in _MEMO:
        _MEMO[key] = _build(Path(ckpt), str(isolate))
    return _MEMO[key]


def _build(ckpt, isolate):
    torch.set_num_threads(min(2, torch.get_num_threads()))
    net, repr_, ck = load_model(ckpt)
    cfg = ck["config"]
    drugs, loci = list(net.drugs), list(net.geno.loci)

    audit = {"structure": check_structure(net, ck),
             "representation": check_representation(net, repr_)}

    xb, Y, kept, meta = load_isolate(CACHE, isolate)
    assert list(meta["drugs"]) == drugs, \
        f"the cache's drug order {meta['drugs']} is not the model's {drugs}"
    assert list(meta["loci"]) == loci, "the cache's locus order is not the model's"
    assert np.array_equal(kept, np.asarray(ck["kept"], np.int64)), \
        "the cache's `kept` is not the checkpoint's"

    t = forward_trace(net, xb)
    audit.update(t.pop("audit"))

    p_s = 1.0 / (1.0 + np.exp(-t["logits"].astype(np.float64)))
    p_saved, y_saved = saved_predictions(drugs, isolate)
    # the CSV stores P(susceptible), not logits, so the comparison is in P(S)
    dmax = float(np.abs(p_s - p_saved).max())
    assert dmax < 1e-4, (f"traced P(S) differs from {PRED.name} by {dmax:.2e}; "
                         f"traced {p_s}, saved {p_saved}")
    assert np.array_equal(y_saved, Y), (
        f"the CSV's labels are not the cache's:\n  csv   {list(y_saved)}\n"
        f"  cache {list(Y)}\n  drugs {drugs}")
    audit["p_s_vs_saved_max_abs"] = dmax
    audit["p_s_space"] = ("the run's CSV stores P_S_<drug> = sigmoid(logit), not "
                          "logits, so the comparison is made in P(S)")

    valid, n_occ = t["valid"], np.asarray(xb["n_occ"][0].numpy(), np.int64)
    is_null = np.zeros_like(valid)
    is_null[:, 0] = True
    groups = [(k, lo, hi) for k, (lo, hi) in SLOTS.items()]
    if net.geno.c_tok > net.geno.c_base:        # never, for this model
        groups.append(("prox", net.geno.c_base, net.geno.c_tok))

    return Trace(
        net=net, repr_=repr_, ck=ck, cfg=cfg, drugs=drugs, loci=loci, kept=kept,
        ckpt=Path(ckpt), isolate=isolate, xb=xb, Y=Y, meta=meta,
        x=t["x"], addends=t["addends"], tok_emb=t["tok_emb"],
        stage1_tokens=t["stage1_tokens"], valid=valid, pad=~valid, is_null=is_null,
        n_occ=n_occ, occupied=n_occ / np.maximum(kept, 1), coord=t["coord"],
        channels=channel_names(net.geno.dist_drugs, net.geno.prox_mode),
        groups=groups, locus_kind=list(meta["locus_kind"]),
        token_rows=_token_rows(t["x"], valid, t["coord"], loci, meta["locus_kind"]),
        z=t["z"], z_novariant=t["z_novariant"],
        drug_tokens_in=t["drug_tokens_in"], drug_tokens_out=t["drug_tokens_out"],
        drug_tok_mask=net.tok_mask.numpy(),
        gene_names=[[s.split(":", 1)[1] for s in row] for row in repr_.token_labels],
        targets={d: [l for l in ft.TARGET_LOCI.get(d, ()) if l in loci] for d in drugs},
        u_d=t["u_d"], gamma=t["gamma"], beta=t["beta"], q=t["q"],
        z_prime=t["z_prime"], fused=t["fused"], attn=t["attn"], logits=t["logits"],
        p_s=p_s.astype(np.float32), y=Y, labelled=(Y != -1),
        p_s_saved=p_saved, audit=audit)


# ------------------------------------------------------------------------- facts
def _encoder_facts(enc, name, d_model):
    """Layers, heads, width and FF width of an nn.TransformerEncoder, read from it."""
    layer = enc.layers[0]
    return {"name": name, "layers": len(enc.layers), "heads": int(layer.self_attn.num_heads),
            "d_model": int(layer.linear1.in_features),
            "dim_ff": int(layer.linear1.out_features),
            "norm_first": bool(layer.norm_first),
            "params": sum(p.numel() for p in enc.parameters()),
            "d_model_matches_tower": int(layer.linear1.in_features) == d_model}


def facts(tr=None):
    """Every number the notebook prose may print, all of it read from `tr`."""
    tr = load() if tr is None else tr
    net, g, cfg = tr.net, tr.net.geno, tr.cfg
    D, L, d = len(tr.drugs), len(tr.loci), net.d_model
    T = tr.valid.shape[1]
    blocks, total = param_blocks(net)
    width = int(net.geno.tok_proj.in_features)
    n_changed = int(tr.valid[:, 1:].sum())
    tower = net.drug_tower

    removal_flags = []
    if not g.dist_drugs:
        removal_flags.append("--no-distance")
    removal_flags.append(f"--locus-encoder {cfg['locus_encoder']}")
    removal_flags.append(f"--summary-norm {cfg['summary_norm']}")

    f = {
        "run": RUN, "ckpt": str(tr.ckpt), "pred_csv": str(PRED), "cache": str(CACHE),
        "isolate": tr.isolate, "example_drug": EXAMPLE_DRUG, "second_drug": SECOND_DRUG,
        "arm": net.arm, "drug_repr": net.repr_name, "best_fold": tr.ck.get("fold"),
        "drugs": list(tr.drugs), "loci": list(tr.loci), "n_drugs": D, "n_loci": L,

        # parameters: the blocks partition every named parameter of the net
        "params": {"total": total, **blocks},
        "params_blocks_sum": sum(blocks.values()),
        "params_without_removals": tr.audit["structure"]["params_without_removals"],
        "params_removed": tr.audit["structure"]["removed"],
        # counted in `total`, but arm A3 builds its query from u_d and never
        # reads LocusFusion's learned per-drug queries
        "params_unread_by_A3": {"geno.drug_queries": int(net.geno.drug_queries.numel())},

        # the token
        "token_width": width,
        "channel_groups": [(k, hi - lo) for k, lo, hi in tr.groups],
        "channels": list(tr.channels),
        "d_model": d, "max_variants": int(cfg["max_variants"]),

        # the transformers, read from the modules themselves
        "stage1": _encoder_facts(g.encoders[0], "stage 1, within-locus", d),
        "stage2": _encoder_facts(g.fusion, "stage 2, across-locus", d),
        "drug_transformer": (_encoder_facts(tower.encoder, "drug tower", d)
                             if tower.encoder is not None else None),
        "readout": {"heads": int(g.pool_attn.num_heads), "hidden": int(g.fc1.out_features),
                    "d_model": int(g.pool_attn.embed_dim)},
        "drug_tower": {"d_tower": int(tower.d_tower), "d_model_out": int(tower.out.out_features),
                       "cat_fields": list(tr.repr_.cat_names),
                       "cat_sizes": [int(e.num_embeddings) for e in tower.cat_emb],
                       "cont_fields": list(tr.repr_.cont_names),
                       "n_chem": int(net.ctx_cont.shape[1]),
                       "n_classes": int(tower.class_emb.num_embeddings)},

        # token counts
        "tokens": {
            "stage1_slots": L * T, "stage1_slots_per_locus": T,
            "stage1_occupied": int(tr.valid.sum()),
            "stage1_null": int(tr.is_null.sum()), "stage1_variant": n_changed,
            "stage1_padding": int(tr.pad.sum()),
            "stage2": L,
            "drug_token_slots": int(tr.drug_tok_mask.size),
            "drug_tokens_used": int(tr.drug_tok_mask.sum()),
            "drug_tokens_per_drug": {dr: int(m.sum())
                                     for dr, m in zip(tr.drugs, tr.drug_tok_mask)},
        },
        "n_changed_positions": n_changed,
        "n_changed_columns_before_cap": int(tr.n_occ.sum()),
        "changed_positions_per_locus": {l: int(v) for l, v
                                        in zip(tr.loci, tr.valid[:, 1:].sum(1)) if v},
        "kept_columns_per_locus": {l: int(v) for l, v in zip(tr.loci, tr.kept)},

        # the three removals that define this model
        "removals": {
            "flags": " ".join(removal_flags),
            "distance_channels": f"token width {C_BASE + D} -> {width}; the genotype "
                                 f"token carries nothing indexed by the drug set",
            "locus_adapter": tr.audit["structure"]["adapter"],
            "keyed_summary_norm": tr.audit["structure"]["keyed_norm"],
            "prox_buffer": tr.audit["structure"]["prox"],
        },

        # the three rates
        "rates": [
            {"rate": "once per isolate", "calls": 1,
             "runs": f"the genotype tokens and stage 1 ({L * T} token slots, "
                     f"{int(tr.valid.sum())} occupied)"},
            {"rate": "once per drug", "calls": D,
             "runs": f"the drug tower over {int(tr.drug_tok_mask.sum())} gene tokens, "
                     f"batched over all {D} drugs; it never sees an isolate"},
            {"rate": "once per (isolate, drug) pair", "calls": D,
             "runs": "FiLM on the locus vectors, stage 2, the readout "
                     "cross-attention and the logit"},
        ],

        # this isolate's outputs
        "logits": {dr: float(v) for dr, v in zip(tr.drugs, tr.logits)},
        "p_s": {dr: float(v) for dr, v in zip(tr.drugs, tr.p_s)},
        "p_s_saved": {dr: float(v) for dr, v in zip(tr.drugs, tr.p_s_saved)},
        "phenotype": {dr: ("R" if v == 0 else "S" if v == 1 else None)
                      for dr, v in zip(tr.drugs, tr.y)},
        "n_labelled": int(tr.labelled.sum()),
        "attention_top_locus": {dr: tr.loci[int(row.argmax())]
                                for dr, row in zip(tr.drugs, tr.attn)},
        "targets": {k: list(v) for k, v in tr.targets.items()},
        "audit": tr.audit,
    }
    assert f["params_blocks_sum"] == f["params"]["total"], \
        "the parameter blocks do not sum to the total"
    assert sum(v for k, v in f["params"].items() if k != "total") == f["params"]["total"]
    return f


# -------------------------------------------------------------------------- audit
def main():
    tr = load()
    f = facts(tr)
    P = print
    P(f"DrugFusion {f['arm']} ({f['run']}), isolate {f['isolate']}")
    P(f"  checkpoint   {f['ckpt']}")
    P(f"  best fold    {f['best_fold']}   drug repr {f['drug_repr']}")
    P("")
    P("structure, read from the checkpoint")
    P(f"  token width            {f['token_width']}  "
      f"({' + '.join(f'{k} {w}' for k, w in f['channel_groups'])})")
    P(f"  d_model                {f['d_model']}")
    for key in ("stage1", "stage2", "drug_transformer"):
        e = f[key]
        if e is None:
            P(f"  {key:<24s} none")
            continue
        P(f"  {e['name']:<24s} {e['layers']} layer(s), {e['heads']} heads, "
          f"d_model {e['d_model']}, FF {e['dim_ff']}, {e['params']:,} params")
    P(f"  readout                  {f['readout']['heads']} heads, "
      f"MLP hidden {f['readout']['hidden']}")
    P(f"  drug tower               d_tower {f['drug_tower']['d_tower']} -> "
      f"{f['drug_tower']['d_model_out']}, {len(f['drug_tower']['cat_fields'])} categorical "
      f"+ {len(f['drug_tower']['cont_fields'])} continuous fields, "
      f"{f['drug_tower']['n_chem']} chemistry, {f['drug_tower']['n_classes']} classes")
    P("")
    P("parameters")
    for k, v in f["params"].items():
        if k != "total":
            P(f"  {k:<22s} {v:>9,}")
    P(f"  {'TOTAL':<22s} {f['params']['total']:>9,}   "
      f"(blocks sum {f['params_blocks_sum']:,})")
    P(f"  unread by A3           {f['params_unread_by_A3']}")
    P(f"  the three removals cost {f['params_removed']}, so a model with none of "
      f"them would hold {f['params_without_removals']:,}")
    P("")
    P("the three removals")
    P(f"  configuration  {f['removals']['flags']}")
    for k in ("distance_channels", "locus_adapter", "keyed_summary_norm", "prox_buffer"):
        P(f"  {k:<22s} {f['removals'][k]}")
    P("")
    P("the three rates")
    for r in f["rates"]:
        P(f"  {r['rate']:<32s} x{r['calls']:<3d} {r['runs']}")
    P("")
    P("tokens")
    for k, v in f["tokens"].items():
        if k != "drug_tokens_per_drug":
            P(f"  {k:<26s} {v}")
    P(f"  changed positions in this isolate   {f['n_changed_positions']} "
      f"({f['n_changed_columns_before_cap']} changed columns before the cap)")
    P(f"  per locus   {f['changed_positions_per_locus']}")
    P("")
    P("tensor shapes")
    for name, v in (("x", tr.x), ("tok_emb", tr.tok_emb),
                    ("stage1_tokens", tr.stage1_tokens), ("z", tr.z),
                    ("z_novariant", tr.z_novariant),
                    ("drug_tokens_in", tr.drug_tokens_in),
                    ("drug_tokens_out", tr.drug_tokens_out), ("u_d", tr.u_d),
                    ("gamma", tr.gamma), ("beta", tr.beta), ("q", tr.q),
                    ("z_prime", tr.z_prime), ("fused", tr.fused), ("attn", tr.attn),
                    ("logits", tr.logits), ("p_s", tr.p_s)):
        P(f"  {name:<18s} {tuple(v.shape)}  {v.dtype}")
    for k, v in tr.addends.items():
        P(f"  addends[{k}]".ljust(20) + f" {tuple(v.shape)}  {v.dtype}")
    P(f"  valid {tuple(tr.valid.shape)}  is_null {tuple(tr.is_null.shape)}  "
      f"pad {tuple(tr.pad.shape)}  n_occ {tuple(tr.n_occ.shape)}")
    P("")
    P("this isolate")
    P(f"  {'drug':<16s} {'logit':>8s} {'P(S)':>8s} {'saved P(S)':>11s} "
      f"{'label':>6s} {'top locus':>10s}")
    for k, dr in enumerate(f["drugs"]):
        P(f"  {dr:<16s} {tr.logits[k]:>8.3f} {tr.p_s[k]:>8.4f} "
          f"{tr.p_s_saved[k]:>11.4f} {str(f['phenotype'][dr] or '-'):>6s} "
          f"{f['attention_top_locus'][dr]:>10s}")
    P(f"  {f['n_labelled']} of {f['n_drugs']} drugs are labelled for this isolate")
    P("")
    P("assertions")
    P(f"  trace == net.forward for all {f['n_drugs']} drugs, max |delta| "
      f"{tr.audit['trace_vs_forward_max_abs']:.2e} (atol {ATOL:g})")
    P(f"  stage-1 token == LayerNorm(sum of addends), max |delta| "
      f"{tr.audit['addends_max_abs']:.2e}")
    P(f"  traced P(S) == {Path(f['pred_csv']).name}, max |delta| "
      f"{tr.audit['p_s_vs_saved_max_abs']:.2e}")
    P(f"  {tr.audit['p_s_space']}")
    P(f"  drug representation rebuilt from cfg == the net's buffers "
      f"{tr.audit['representation']}")
    P(f"  counterfactual: {tr.audit['counterfactual']}")
    P(f"  no per-locus adapter: {tr.audit['structure']['adapter']}")
    P(f"  no keyed summary norm: {tr.audit['structure']['keyed_norm']}")
    P(f"  binding-site distances: {tr.audit['structure']['prox']}")
    P("  parameter blocks sum to the total")
    P("")
    P("[ok] trace audit clean")


if __name__ == "__main__":
    main()
