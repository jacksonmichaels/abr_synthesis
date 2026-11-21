"""
The lean DrugFusion forward pass as one poster: every matrix, every step.

    sbatch --job-name=arch_map --mem=16G -c 4 -t 00:30:00 job.sbatch \
        python -m common.matrix_map.render models.drugfusion.arch.fig_map

(`render` runs `main()` here and then cuts the full-resolution review crops into
`outputs/results/figures/drugfusion/arch_matrix_map_crops/`.)

The model-independent half of this module -- the inch canvas, arrows, the audit
that records each assertion, the poster writer -- is `common/matrix_map/`; see
its README for making the same figure for another model. What stays here is
what only DrugFusion can say: which tensors exist, how each module breaks into
single operations, and where each matrix sits.

`arch_matrix_map`
    every tensor between input and output drawn as a labelled heatmap of the
    real pass in `trace.py`, about forty of them, poster-sized and meant to be
    zoomed. Modules are broken into their steps -- the five addends of a
    genotype token and the three of a gene token, each transformer layer, FiLM
    as multiply then add, the readout as attention, pooled vector, hidden layer,
    logit -- and **every arrow carries the one operation it performs**. Derived
    matrices that are not model steps (a difference, a cosine) hang off a dashed
    grey link.

Delivered as a file path, deliberately **not** embedded in a notebook: at
46 x ~90 inches it is useless at notebook width.

What this replaces, and why it is a rewrite
-------------------------------------------
`models/drugfusion/fig_matrix_map.py` (deleted 2026-11-19) drew the same poster from
`fig_matrices.py`, whose `_member()` memory-maps the token cache's `.npy`
arrays while ignoring the header's `fortran_order` flag. `Y.npy` in the
multi-drug cache is column-major, so that module reads **another isolate's
phenotype labels**: it shows this isolate as `[0,0,1,0,1,0,1,1,1,0,0]` where the
truth is `[0,0,0,-1,-1,-1,-1,-1,-1,-1,-1]`. `arch/trace.py` honours
`order="F"` and cross-checks the labels and P(S) against the run's own saved
predictions CSV, which is where that bug surfaced; every number here comes from
`trace.py` and nothing is imported from the old module.

What the lean model changed in the map
--------------------------------------
The canonical run is `df_Z_LEAN_L2` (arm A3, `genes_dense`), which removes three
mechanisms from the LocusFusion v5_fixed defaults, two of them visible here:

* **no per-locus FiLM adapter** and **no keyed summary norm**, so the genotype
  tower has two fewer steps than the old poster drew. The stage-1 token is the
  sum of its addends under one LayerNorm, and `z` *is* the [NULL] row of the
  last within-locus layer -- there is no normalisation between them.
* **no binding-site distance channels**: the token is 49 channels wide and
  carries no channel indexed by the drug set, so stage 1 is drug-independent.
  It is drawn once, outside any per-drug plate, and the same `z` feeds all
  eleven drugs. Only FiLM, stage 2, the readout and the logit repeat per
  (isolate, drug).

`steps()` recomputes every breakdown from the model's own layers and asserts it
against the hooked tensors of the real pass, so no panel can drift from the
model; `facts()["assertions"]` reports what was compared and by how much it
differed.
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle

from common import matrix_map as mm
from models.drugfusion import features as ft
from models.drugfusion.arch import style as st
from models.drugfusion.arch import trace as T
from models.locusfusion.network import _sinusoid

STEMS = ("arch_matrix_map",)
STEM = STEMS[0]

#: poster width in inches; the height is whatever the content needs
W = 46.0
#: the PNG is a zoomable raster, not a 150-megapixel one: `style.save` writes at
#: 200 dpi, which on a 46 x 90 in canvas is 8.3 GB of pixels before compression.
#: `_save` therefore calls `style.check` -- the convention check that is the
#: point of `style.save` -- and writes the files itself.
DPI_PNG = 140
DPI_PREVIEW = 26
#: "the breakdown is the model's": tolerance for every assertion in `steps`
ATOL = 1e-5

GENO_ARROW = st.N["ink2"]        # a model step on the genotype side
DRUG_ARROW = st.DRUG             # a model step that uses the drug
CHECK_ARROW = st.N["muted"]      # a check, not a model step
CHECK_LS = (0, (2, 2))


# ============================================================ the step-level trace
_MEMO: dict = {}
#: the laid-out poster size in inches, recorded by `draw` for `facts`
_SIZE: dict = {}


def steps(tr):
    """Every intermediate the stage-level trace does not keep, as numpy.

    Memoised per `Trace`. Each entry is either a tensor of the real pass or a
    decomposition recomputed from the model's own layers and asserted equal to
    one, so the poster cannot show a step the model does not take.
    """
    key = id(tr)
    if key not in _MEMO:
        _MEMO[key] = _steps(tr)
    return _MEMO[key]


def _steps(tr):
    net, g, tower = tr.net, tr.net.geno, tr.net.drug_tower
    L, Tn = tr.valid.shape
    d, D = net.d_model, len(tr.drugs)
    a = mm.Audit(atol=ATOL)
    e: dict = {}
    rows = [(li, s) for li, s, _ in tr.token_rows]
    pick = lambda A: np.stack([A[li, s] for li, s in rows])           # noqa: E731

    # ---- the structure this poster draws, asserted before anything is drawn --
    assert net.arm == "A3", f"the map follows arm A3, this is {net.arm}"
    assert g.film_scale is None and g.film_shift is None, \
        "a per-locus FiLM adapter is present; the token build has an extra step"
    assert g.summ_norm is None, \
        "a keyed summary norm is present; z is not the [NULL] row of stage 1"
    assert g.null_token == "projected", \
        "the [NULL] token is a pure codebook; it has no projected-channel addend"
    assert g.prox_mode != "single" and not list(g.dist_drugs), \
        "the genotype token carries a distance channel; stage 1 would be per drug"
    assert tr.x.shape[-1] == g.c_base == len(tr.channels), \
        "the token is wider than the drug-independent base layout"
    assert tr.z.shape == (1, L, d), \
        f"z is {tr.z.shape}; the map draws one drug-independent stage-1 pass"
    assert int(tr.drug_tok_mask.sum()) == sum(len(r) for r in tr.gene_names)
    a["token_width_is_base_layout"] = f"{tr.x.shape[-1]} channels, no drug index"
    a["stage1_runs_once_per_isolate"] = f"z {tuple(tr.z.shape)} for all {D} drugs"

    got: dict = {}
    keep = lambda k: (lambda _m, _i, o: got.__setitem__(k, mm.dense(o).detach()))  # noqa: E731
    hooks = [g.encoders[0].layers[k].register_forward_hook(keep(f"enc{k}"))
             for k in range(len(g.encoders[0].layers))]
    hooks += [g.fusion.layers[k].register_forward_hook(keep(f"fus{k}"))
              for k in range(len(g.fusion.layers))]

    with torch.no_grad():
        # ---- the genotype token: five addends, their sum, the LayerNorm ------
        x = torch.as_tensor(tr.x).unsqueeze(0)                   # (1, L, T, C)
        coord = torch.as_tensor(tr.coord).unsqueeze(0)           # (1, L, T)
        valid = torch.as_tensor(tr.valid).unsqueeze(0)
        n_occ = torch.as_tensor(tr.n_occ).to(x.dtype).unsqueeze(0)
        li = torch.arange(L)
        sin = _sinusoid(coord, g.pos_dims)                       # (1, L, T, pos)
        stats = torch.stack([torch.log1p(n_occ), n_occ / g.kept], -1)   # (1, L, 2)
        add = {"tok_proj": g.tok_proj(x), "pos_proj": g.pos_proj(sin),
               "locus_emb": g.locus_emb(li).view(1, L, 1, d).expand(1, L, Tn, d),
               "null_emb": torch.zeros(1, L, Tn, d), "null_proj": torch.zeros(1, L, Tn, d)}
        add["null_emb"][:, :, 0] = g.null_emb(li).unsqueeze(0)
        add["null_proj"][:, :, 0] = g.null_proj(stats)
        for k, v in add.items():
            a.close(v[0], tr.addends[k], f"addend {k}")
        summed = sum(add.values())
        a.close(g.tok_norm(summed)[0] * valid[0].unsqueeze(-1).to(summed.dtype),
               tr.tok_emb, "LayerNorm(sum of the five addends)")
        e["sin"] = pick(mm.to_np(sin[0]))
        e.update({k: pick(mm.to_np(v[0])) for k, v in add.items()})
        e["summed"] = pick(mm.to_np(summed[0]))
        e["tok_emb"] = pick(tr.tok_emb)

        # ---- stage 1, layer by layer ----------------------------------------
        g.encode_loci(**tr.xb)
        enc = [got[f"enc{k}"].reshape(L, Tn, d)
               for k in range(len(g.encoders[0].layers))]
        a.close(enc[-1], tr.stage1_tokens, "last within-locus layer")
        a.close(enc[-1][:, 0], tr.z[0], "z is the [NULL] row of stage 1")
        e.update({f"enc{k}": pick(mm.to_np(v)) for k, v in enumerate(enc)})
        e["z"] = tr.z[0]
        e["z_novariant"] = tr.z_novariant[0]
        e["dz"] = tr.z[0] - tr.z_novariant[0]

        # ---- the gene token: three addends, their sum, the LayerNorm --------
        cat_sum = sum(emb(net.cat[..., k]) for k, emb in enumerate(tower.cat_emb))
        cont = tower.cont_proj(net.cont)
        ctx_in = torch.cat([tower.class_emb(net.ctx_cat), net.ctx_cont], -1)
        ctx = tower.ctx_proj(ctx_in)
        ctx_tok = ctx.unsqueeze(1).expand_as(cont)
        drug_sum = cat_sum + cont + ctx_tok
        a.close(tower.norm_in(drug_sum), tr.drug_tokens_in,
               "LayerNorm(sum of the three gene-token addends)")
        m = torch.as_tensor(tr.drug_tok_mask)
        w = m.unsqueeze(-1).to(torch.float32)
        out = torch.as_tensor(tr.drug_tokens_out)
        pooled_d = (out * w).sum(1) / w.sum(1).clamp_min(1.0)
        a.close(tower.out(pooled_d), tr.u_d, "Linear(mean over a drug's genes)")
        flat = lambda A: mm.to_np(A)[tr.drug_tok_mask]                      # noqa: E731
        e.update(cat_sum=flat(cat_sum), cont=flat(cont), ctx_tok=flat(ctx_tok),
                 drug_sum=flat(drug_sum), drug_in=flat(tr.drug_tokens_in),
                 drug_out=flat(tr.drug_tokens_out), pooled_d=mm.to_np(pooled_d),
                 u=tr.u_d, gamma=tr.gamma, beta=tr.beta, q=tr.q,
                 ctx_in=mm.to_np(ctx_in), ctx_vec=mm.to_np(ctx))
        un = tr.u_d / np.linalg.norm(tr.u_d, axis=1, keepdims=True)
        e["cos"] = un @ un.T

        # ---- FiLM as multiply then add, for every drug ----------------------
        z = torch.as_tensor(tr.z)
        gam, bet = torch.as_tensor(tr.gamma), torch.as_tensor(tr.beta)
        scaled = [z[0] * (1.0 + gam[k].view(1, -1)) for k in range(D)]
        for k in range(D):
            a.close(scaled[k] + bet[k].view(1, -1), tr.z_prime[k],
                   "z x (1 + gamma) + beta" if k == 0 else f"z' for drug {k}")
        e["scaled"] = mm.to_np(scaled[tr.j])
        e["zf"] = tr.z_prime[tr.j]
        e["d1"] = tr.z_prime[tr.j] - tr.z[0]
        e["d2"] = tr.z_prime[tr.j2] - tr.z[0]

        # ---- stage 2 layer by layer, then the readout step by step ----------
        for k in range(D):
            g.fuse(torch.as_tensor(tr.z_prime[k]).unsqueeze(0))
            a.close(got[f"fus{len(g.fusion.layers) - 1}"][0], tr.fused[k],
                   "last across-locus layer" if k == 0 else f"fused, drug {k}")
            if k == tr.j:
                e.update({f"fus{i}": mm.to_np(got[f"fus{i}"][0])
                          for i in range(len(g.fusion.layers))})
        pooled, normed, pre, hidden = [], [], [], []
        for k in range(D):
            fu = torch.as_tensor(tr.fused[k]).unsqueeze(0)
            p, at = g.pool_attn(torch.as_tensor(tr.q[k]).view(1, 1, -1), fu, fu,
                                need_weights=True)
            pn = g.norm(p)
            pr = g.fc1(pn)
            h = F.relu(pr)
            a.close(at[0, 0], tr.attn[k],
                   "readout attention weights" if k == 0 else f"attention, drug {k}")
            a.close(g.fc_out(h).reshape(()), tr.logits[k],
                   "logit from the hidden layer" if k == 0 else f"logit, drug {k}", atol=1e-4)
            pooled.append(mm.to_np(p[0, 0])), normed.append(mm.to_np(pn[0, 0]))
            pre.append(mm.to_np(pr[0, 0])), hidden.append(mm.to_np(h[0, 0]))
        e.update(pooled=np.stack(pooled), normed=np.stack(normed),
                 pre=np.stack(pre), hidden=np.stack(hidden),
                 attn=tr.attn, p_s=tr.p_s, logits=tr.logits)

    for h in hooks:
        h.remove()
    a["p_s_vs_saved_max_abs"] = float(np.abs(tr.p_s - tr.p_s_saved).max())
    e["audit"] = a
    return e


# ------------------------------------------------------------------- the inventory
def _inventory(tr, e):
    """Every matrix the poster draws: key -> (title, shape).

    `draw` asserts it placed exactly these panels, so the inventory `facts`
    reports and the artwork cannot fall out of step.
    """
    nT, nG = len(tr.token_rows), int(tr.drug_tok_mask.sum())
    L, D, d = len(tr.loci), len(tr.drugs), tr.net.d_model
    one = st.dlab(tr.drugs[tr.j])
    two = st.dlab(tr.drugs[tr.j2])
    inv = {
        "tok": ("genotype tokens x channels", (nT, tr.x.shape[-1])),
        "sin": ("sinusoids of the codon position", e["sin"].shape),
        "tok_proj": ("content term", (nT, d)),
        "pos_proj": ("position term", (nT, d)),
        "locus_emb": ("locus term", (nT, d)),
        "null_emb": ("[NULL] locus term", (nT, d)),
        "null_proj": ("occupancy term", (nT, d)),
        "summed": ("the five terms added", (nT, d)),
        "tok_emb": ("tokens entering the within-locus transformer", (nT, d)),
        "enc0": ("after within-locus layer 1", (nT, d)),
        "enc1": ("after within-locus layer 2", (nT, d)),
        "z": ("z, one vector per locus", (L, d)),
        "z_novariant": ("z at the H37Rv base: no changed position", (L, d)),
        "dz": ("z minus z at the H37Rv base", (L, d)),
        "gt": ("gene tokens x annotation fields",
               (nG, len(tr.repr_.cat_names) + len(tr.repr_.cont_names))),
        "ctx": ("drug context: class and chemistry", (D, 1 + tr.repr_.ctx_cont.shape[1])),
        "ctx_in": ("class vector beside the chemistry numbers", e["ctx_in"].shape),
        "ctx_vec": ("context vector, one row per drug", (D, tr.net.drug_tower.d_tower)),
        "cat_sum": ("categorical term", (nG, tr.net.drug_tower.d_tower)),
        "cont": ("continuous term", (nG, tr.net.drug_tower.d_tower)),
        "ctx_tok": ("context term", (nG, tr.net.drug_tower.d_tower)),
        "drug_sum": ("the three terms added", (nG, tr.net.drug_tower.d_tower)),
        "drug_in": ("gene tokens entering the drug transformer",
                    (nG, tr.net.drug_tower.d_tower)),
        "drug_out": ("after the drug transformer layer", (nG, tr.net.drug_tower.d_tower)),
        "pooled_d": ("one row per drug", (D, tr.net.drug_tower.d_tower)),
        "u": ("u_d, the drug vector", (D, d)),
        "cos": ("cosine between drug vectors", (D, D)),
        "gamma": ("gamma_d, the FiLM scale minus one", (D, d)),
        "beta": ("beta_d, the FiLM shift", (D, d)),
        "q": ("q_d, the readout query", (D, d)),
        "scaled": (f"z x (1 + gamma) for {one}", (L, d)),
        "zf": (f"z' for {one}", (L, d)),
        "d1": (f"z' minus z for {one}", (L, d)),
        "d2": (f"z' minus z for {two}, from its own pass", (L, d)),
        "fus0": ("after across-locus layer 1", (L, d)),
        "fus1": ("fused loci, after across-locus layer 2", (L, d)),
        "attn": ("readout attention", (D, L)),
        "pooled": ("the evidence read for each drug", (D, d)),
        "normed": ("the evidence after LayerNorm", (D, d)),
        "pre": ("hidden layer before ReLU", (D, e["hidden"].shape[1])),
        "hidden": ("hidden layer", (D, e["hidden"].shape[1])),
        "logit": ("logit", (D, 1)),
        "p_out": ("P(susceptible) beside the phenotype", (D, 2)),
    }
    return {k: (t, tuple(int(v) for v in s)) for k, (t, s) in inv.items()}


# ---------------------------------------------------------------- small helpers
def _field_shade(repr_):
    """Gene tokens x fields as shades: a categorical cell by which value it
    holds, so two genes with the same annotation share a colour; a continuous
    cell by magnitude; an unknown annotation NaN, drawn grey."""
    cat = np.concatenate([repr_.cat[i][repr_.mask[i]] for i in range(len(repr_.mask))])
    cont = np.concatenate([repr_.cont[i][repr_.mask[i]] for i in range(len(repr_.mask))])
    nc = cat.shape[1]
    shade = np.zeros((len(cat), nc + cont.shape[1]))
    for c in range(nc):
        vocab = dict(enumerate(repr_.vocab[repr_.cat_names[c]]))
        _, inv = np.unique(cat[:, c], return_inverse=True)
        shade[:, c] = 0.12 + 0.5 * inv / max(inv.max(), 1)
        shade[[r for r in range(len(cat)) if not vocab.get(int(cat[r, c]), "")],
              c] = np.nan
    shade[:, nc:] = cont
    return shade, cat, cont, st.SEQ_DRUG.with_extremes(bad=st.N["grid"])


# ====================================================================== the map
def _draw_map(tr):
    e = steps(tr)
    inv = _inventory(tr, e)
    net, g, repr_ = tr.net, tr.net.geno, tr.repr_
    j, j2, d = tr.j, tr.j2, net.d_model
    D, nL = len(tr.drugs), len(tr.loci)
    loci = list(tr.loci)
    drug, drug2 = st.dlab(tr.drugs[j]), st.dlab(tr.drugs[j2])
    dlabs = [st.dlab(x) for x in tr.drugs]
    trow = [f"{loci[li]}  [NULL]" if s == 0 else lab for li, s, lab in tr.token_rows]
    tkey = [li for li, _, _ in tr.token_rows]
    nT = len(trow)
    grow = [f"{st.dlab(dr)}  {gn}" for dr, names in zip(tr.drugs, tr.gene_names)
            for gn in names]
    gkey = [dr for dr, names in zip(tr.drugs, tr.gene_names) for _ in names]
    nG = len(grow)
    DG, DD, SD = st.DIV_GENO, st.DIV_DRUG, st.SEQ_DRUG
    ttl = lambda k: f"{inv[k][0]} ({inv[k][1][0]} x {inv[k][1][1]})"    # noqa: E731

    # lanes, row pitches and the gap that holds a title, an arrow and its label
    XG, WL = 3.0, 18.0                      # genotype lane
    XD = 26.6                               # drug lane
    XJ, WJ, XC = 16.0, 12.4, 2.8            # joined chain, and the checks column
    hT, hG, hL, hD = nT * 0.125, nG * 0.135, nL * 0.145, D * 0.15
    GAP = 1.75

    c = mm.Canvas(W, mm.Theme(N=st.N))
    A = c.arrow

    def P(key, x, top, w, h, M, *a, **kw):
        """`Canvas.panel`, with the drawn matrix checked against the inventory."""
        got = tuple(int(v) for v in np.asarray(M, float).shape)
        assert got == inv[key][1], f"{key}: drawing {got}, inventory {inv[key][1]}"
        return c.panel(key, x, top, w, h, M, *a, **kw)

    # ---- headline ------------------------------------------------------------
    n_params = T.param_blocks(net)[1]
    c.text(0.6, -1.05, f"DrugFusion {net.arm} ({T.RUN}), isolate {tr.isolate}: "
           f"every matrix of one forward pass", fontsize=24, va="center")
    c.text(0.6, -1.75, f"{tr.x.shape[-1]} channels per genotype token  |  {nL} loci  |  "
           f"{D} drugs  |  width {d}  |  {st.fmt_params(n_params)} parameters  |  "
           f"trained weights, test isolate  |  each arrow is one operation  |  "
           f"the joined path is drawn for {drug.lower()}",
           fontsize=11.5, va="center", color=st.N["ink2"])
    c.legend(((GENO_ARROW, "a model step on the genotype side", "-"),
              (DRUG_ARROW, "a model step that uses the drug", "-"),
              (CHECK_ARROW, "a check, not a model step", CHECK_LS)))

    yTOP = -2.6

    # =================== genotype lane ========================================
    y = yTOP
    c.section(1, XG - 1.6, y - 0.45, "Genotype input", "once per isolate")
    y -= 1.75
    h_in = nT * 0.175
    cols = [n.split(":", 1)[1].lower() if ":" in n else n for n in tr.channels]
    M = np.stack([tr.x[li, s] for li, s, _ in tr.token_rows])
    ax = P("tok", XG, y, WL, h_in, M, DG, -1.5, 1.5, ttl("tok"), rows=trow,
           cols=cols, grid=True, fs=6.6, rot=90, dims=False, title_dy=0.36,
           foot=0.95)
    mm.separators(ax, tkey, color=st.N["ink2"])
    tx = ax.get_xaxis_transform()
    for key, lo, hi in tr.groups:
        ax.plot([lo - 0.35, hi - 0.65], [1.006, 1.006], transform=tx,
                color=st.N["ink2"], lw=1.0, clip_on=False)
        ax.text((lo + hi - 1) / 2, 1.012, st.GROUP_LABEL[key].replace("\n", " "),
                transform=tx, ha="center", va="bottom", fontsize=7.4,
                color=st.N["ink"])
        if lo:
            ax.axvline(lo - 0.5, color=st.N["ink2"], lw=0.8)
    ax.set_ylabel("one [NULL] summary per locus, then one token per changed "
                  "position", fontsize=7.4, color=st.N["ink2"])
    y -= h_in + 1.35

    # ---- the token build -----------------------------------------------------
    c.section(2, XG - 1.6, y - 0.45, "Genotype token", "once per isolate")
    y -= 1.5
    wa, pitch = 3.0, 3.95
    xa = [XG + k * pitch for k in range(5)]
    ya = y - 5.6                                              # addend top edges
    La = mm.lim(e["tok_proj"], e["pos_proj"], e["locus_emb"], e["null_emb"],
              e["null_proj"])
    for k, key in enumerate(("tok_proj", "pos_proj", "locus_emb", "null_emb",
                             "null_proj")):
        ax = P(key, xa[k], ya, wa, hT, e[key], DG, -La, La, ttl(key),
               rows=trow if k == 0 else None, fs=6.0)
        mm.separators(ax, tkey)
        if k:
            ax.set_ylabel(f"the same {nT} tokens", fontsize=6.4,
                          color=st.N["ink2"])
    A([(xa[0] + wa / 2, y - 0.1), c.top("tok_proj")],
      f"Linear {tr.x.shape[-1]} to {d} on each token's channel row", wrap=24)
    c.rail([(xa[0] + wa / 2, c.bottom("tok", 0.5)[1]), (xa[0] + wa / 2, y - 0.1)])

    # the position term: a codon position -> sinusoids -> Linear
    c.pill("pos", xa[1] + 0.35, y - 0.25, 2.3, 0.85, "each token's codon position")
    sax = P("sin", xa[1] + 0.35, y - 2.55, 2.3, 1.2, e["sin"], DG, -1, 1,
            ttl("sin"), extend="neither", foot=0.62,
            xlabel=f"sinusoid (1 to {e['sin'].shape[1]})")
    sax.set_ylabel(f"the same {nT} tokens", fontsize=6.4, color=st.N["ink2"])
    A([c.bottom("pos", pad=0.05), c.top("sin", pad=0.45)],
      f"sines and cosines of the position at {e['sin'].shape[1] // 2} wavelengths",
      wrap=20, at=(xa[1] + 1.66, y - 1.55), dx=0, ha="left")
    A([c.bottom("sin"), c.top("pos_proj")],
      f"Linear {e['sin'].shape[1]} to {d}", wrap=16, ha="right", dx=-0.16)

    # the two locus codebooks and the occupancy term
    c.pill("lid", xa[2], y - 0.25, 3.0, 0.85, "which locus the token belongs to")
    c.pill("occ", xa[4], y - 0.25, 3.0, 1.45,
           "two numbers per locus: its changed columns, and that count over "
           "the columns kept")
    # each label on the outer side of its own line, so neither sits between them
    A([c.bottom("lid", 0.5, pad=0.05), c.top("locus_emb", 0.5)],
      "look up the locus's learned vector for every token row", wrap=13,
      at=(xa[2] + 1.34, y - 2.0), dx=0, ha="right")
    A([c.bottom("lid", 0.95, pad=0.05), (xa[2] + 2.85, y - 3.3),
       (xa[3] + 1.5, y - 3.3), c.top("null_emb", 0.5)],
      "look up the locus's second learned vector for its [NULL] row",
      wrap=24, at=(xa[2] + 3.05, y - 2.35), dx=0, dy=0)
    A([c.bottom("occ", 0.5, pad=0.05), c.top("null_proj", 0.5)],
      f"Linear 2 to {d} on the two numbers, for the [NULL] row", wrap=20,
      at=(xa[4] + 1.66, y - 2.9), dx=0)

    # sum, then the LayerNorm
    y = ya - hT - GAP - 0.5
    xm = XG + 3.0
    Le = mm.lim(e["summed"], e["tok_emb"], e["enc0"], e["enc1"])
    ax = P("summed", xm, y, 12.0, hT, e["summed"], DG, -Le, Le, ttl("summed"),
           rows=trow)
    mm.separators(ax, tkey)
    c.fan_in(("tok_proj", "pos_proj", "locus_emb", "null_emb", "null_proj"),
             "summed", "add the five matrices", wrap=40)
    for key, src, op in (("tok_emb", "summed",
                          f"LayerNorm over the {d} dimensions"),
                         ("enc0", "tok_emb",
                          "transformer layer 1: tokens attend within their own locus"),
                         ("enc1", "enc0",
                          "transformer layer 2: tokens attend within their own locus")):
        y -= hT + GAP
        ax = P(key, xm, y, 12.0, hT, e[key], DG, -Le, Le, ttl(key), rows=trow)
        mm.separators(ax, tkey)
        A([c.bottom(src), c.top(key)], op, wrap=52)
    y -= hT + GAP + 0.8

    # ---- stage 1's output ----------------------------------------------------
    c.section(3, XG - 1.6, y + 1.45, "Stage 1 output",
              f"once per isolate; one z for all {D} drugs")
    Lz = mm.lim(e["z"], e["z_novariant"], e["dz"])
    wz, zpitch = 5.0, 7.2
    for k, key in enumerate(("z", "z_novariant", "dz")):
        P(key, XG + k * zpitch, y, wz, hL, e[key], DG, -Lz, Lz, ttl(key),
          rows=loci, fs=6.6)
    xz = XG + 3.9                       # under both the last layer and z
    A([(xz, c.bottom("enc1")[1]), (xz, c.top("z")[1])],
      "keep the [NULL] row of each locus", wrap=24)
    # the two checks sit in the same row, so their links run across the gaps
    ymid = y - hL * 0.5
    for k, op in ((0, "stage 1 rerun at the H37Rv base"), (1, "subtract from z")):
        x0 = XG + k * zpitch + wz + 0.62
        A([(x0, ymid), (x0 + 0.83, ymid)], op, color=CHECK_ARROW, ls=CHECK_LS,
          wrap=14, at=(x0 + 0.42, ymid + 0.42), dx=0, ha="center")
    g_bottom = y - hL - 1.1

    # =================== drug lane ============================================
    y = yTOP
    c.section(4, XD - 1.6, y - 0.45, "Drug input",
              "once per drug; no isolate involved")
    y -= 1.75
    shade, cat, cont, shade_cmap = _field_shade(repr_)
    nc, nk = len(repr_.cat_names), len(repr_.cont_names)
    wt, h_tok = 11.4, nG * 0.26
    ax = P("gt", XD, y, wt, h_tok, shade, shade_cmap, 0, 1.25, ttl("gt"),
           rows=grow, cols=[st.FIELD_LABEL.get(n, n) for n in
                            list(repr_.cat_names) + list(repr_.cont_names)],
           grid=True, fs=6.8, cbar=False, rot=0, foot=0.75)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    for r in range(nG):
        for k in range(nc):
            v = dict(enumerate(repr_.vocab[repr_.cat_names[k]])).get(int(cat[r, k]), "")
            ax.text(k, r, textwrap.fill(v or "unknown", 22), ha="center",
                    va="center", fontsize=5.4, color=st.N["ink"], linespacing=1.05)
        for k in range(nk):
            ax.text(nc + k, r, f"{cont[r, k]:.3g}", ha="center", va="center",
                    fontsize=6.0, color=st.N["ink"])
    mm.separators(ax, gkey, color=st.N["ink2"])
    ax.axvline(nc - 0.5, color=st.N["ink2"], lw=1.0)

    chem = np.asarray(repr_.ctx_cont, float)
    chem_names = [n.split(":", 1)[1] for n in repr_.field_names
                  if n.startswith("chem:")]
    Mc = np.concatenate([np.full((D, 1), np.nan), chem], 1)
    Lq = mm.lim(chem, q=100)
    hc = D * 0.36
    ax = P("ctx", XD + 12.6, y, 5.3, hc, Mc, DD.with_extremes(bad=st.N["grid"]),
           -Lq, Lq, ttl("ctx"), rows=dlabs, cols=["class"] + chem_names,
           grid=True, fs=6.8, extend="neither", foot=0.5)
    plt.setp(ax.get_xticklabels(), rotation=0)
    for r in range(D):
        ax.text(0, r, textwrap.fill(ft.CLASSES[int(repr_.ctx_cat[r])], 16),
                ha="center", va="center", fontsize=4.8, color=st.N["ink"],
                linespacing=1.05)
        for k in range(chem.shape[1]):
            ax.text(1 + k, r, f"{chem[r, k]:+.2f}", ha="center", va="center",
                    fontsize=6.0, color=st.N["ink"])
    y -= h_tok + 1.35

    # ---- the drug tower ------------------------------------------------------
    c.section(5, XD - 1.6, y - 0.45, "Drug tower", "once per drug")
    y -= 1.5
    xb = [XD + k * pitch for k in range(3)]
    yb3 = y - 4.3
    Lc = mm.lim(e["cat_sum"], e["cont"], e["ctx_tok"], e["drug_sum"])
    for k, key in enumerate(("cat_sum", "cont", "ctx_tok")):
        ax = P(key, xb[k], yb3, wa, hG, e[key], DD, -Lc, Lc, ttl(key),
               rows=grow if k == 0 else None, fs=6.0)
        mm.separators(ax, gkey)
        if k:
            ax.set_ylabel(f"the same {nG} gene tokens", fontsize=6.4,
                          color=st.N["ink2"])
    # each arrow leaves the middle of a bracket under the columns it reads
    ygt = c.bottom("gt")[1]
    ye = c.top("cat_sum")[1] + 0.55
    wcol = wt / (nc + nk)
    for lo, hi, dst, op in (
            (0, nc, "cat_sum", f"add the learned vectors of each token's {nc} "
                               f"categorical values"),
            (nc, nc + nk, "cont", f"Linear {nk} to {e['cont'].shape[1]} on the "
                                  f"{nk} continuous fields")):
        x0, x1 = XD + lo * wcol + 0.12, XD + hi * wcol - 0.12
        xs, xd = (x0 + x1) / 2, c.top(dst)[0]
        c.rail([(x0, ygt + 0.1), (x0, ygt), (x1, ygt), (x1, ygt + 0.1)],
               color=DRUG_ARROW)
        A([(xs, ygt), (xs, ye), (xd, ye), c.top(dst)], op, wrap=24,
          color=DRUG_ARROW, at=(xs + 0.18, (ygt + ye) / 2), dx=0)

    # drug context -> class vector beside chemistry -> Linear -> repeat per token
    xcx, wcx = XD + 12.6, 5.3
    dT = tr.net.drug_tower.d_tower
    yc = c.box("ctx")[1] - hc - GAP - 0.2
    Lci = mm.lim(e["ctx_in"])
    P("ctx_in", xcx, yc, wcx, hD, e["ctx_in"], DD, -Lci, Lci, ttl("ctx_in"),
      rows=dlabs, fs=6.8,
      xlabel=f"{dT} class-vector dimensions, then the {chem.shape[1]} chemistry "
             f"numbers")
    A([c.bottom("ctx"), c.top("ctx_in")],
      "replace each drug's class by its learned vector", wrap=26, color=DRUG_ARROW)
    yc -= hD + GAP
    Lcv = mm.lim(e["ctx_vec"])
    P("ctx_vec", xcx, yc, wcx, hD, e["ctx_vec"], DD, -Lcv, Lcv, ttl("ctx_vec"),
      rows=dlabs, fs=6.8)
    A([c.bottom("ctx_in"), c.top("ctx_vec")],
      f"Linear {e['ctx_in'].shape[1]} to {dT}", wrap=20, color=DRUG_ARROW)
    cb_, ct_ = c.bottom("ctx_vec"), c.top("ctx_tok")
    yx = ye + 0.3                   # its own height: not in line with the others
    assert cb_[1] > yx, "the context vector panel runs below the elbow of its arrow"
    A([cb_, (cb_[0], yx), (ct_[0], yx), ct_],
      "repeat each drug's row on each of its gene tokens", wrap=24,
      color=DRUG_ARROW, at=(ct_[0] + 0.3, yx + 0.42), dx=0)

    y = yb3 - hG - GAP - 0.5
    xm = XD + 3.0
    Lt = mm.lim(e["drug_in"], e["drug_out"], e["pooled_d"], e["u"])
    ax = P("drug_sum", xm, y, 11.0, hG, e["drug_sum"], DD, -Lc, Lc,
           ttl("drug_sum"), rows=grow)
    mm.separators(ax, gkey)
    c.fan_in(("cat_sum", "cont", "ctx_tok"), "drug_sum", "add the three matrices",
             wrap=40, color=DRUG_ARROW)
    for key, src, op, Lk in (
            ("drug_in", "drug_sum",
             f"LayerNorm over the {e['drug_in'].shape[1]} dimensions", Lt),
            ("drug_out", "drug_in",
             "transformer layer: each drug's gene tokens attend to each other",
             Lt)):
        y -= hG + GAP
        ax = P(key, xm, y, 11.0, hG, e[key], DD, -Lk, Lk, ttl(key), rows=grow)
        mm.separators(ax, gkey)
        A([c.bottom(src), c.top(key)], op, wrap=46, color=DRUG_ARROW)
    y -= hG + GAP
    P("pooled_d", XD, y, 11.2, hD, e["pooled_d"], DD, -Lt, Lt, ttl("pooled_d"),
      rows=dlabs, fs=6.8)
    xpd = XD + 6.5                      # under both the layer and the pooled rows
    A([(xpd, c.bottom("drug_out")[1]), (xpd, c.top("pooled_d")[1])],
      "average each drug's gene-token rows", color=DRUG_ARROW, wrap=34)
    y -= hD + GAP
    P("u", XD, y, 11.2, hD, e["u"], DD, -Lt, Lt, ttl("u"), rows=dlabs, fs=6.8)
    A([c.bottom("pooled_d"), c.top("u")],
      f"Linear {e['pooled_d'].shape[1]} to {d}", color=DRUG_ARROW, wrap=18)
    # centred on u_d (y runs downward, so the taller panel starts HIGHER), which
    # also keeps it clear of the rail that carries u_d to the three Linear layers
    cs = 3.6
    y_cos = y + (cs - hD) / 2
    ax = P("cos", XD + 14.0, y_cos, cs, cs, e["cos"], DD, -1, 1,
           ttl("cos"), rows=dlabs, cols=dlabs, grid=True, fs=5.6,
           extend="neither", foot=0.2, title_dy=1.05)
    # the drug names go ABOVE this panel: below them they would sit in the rail
    # that carries u_d to the three Linear layers under it
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
    for r in range(D):
        for k in range(D):
            ax.text(k, r, f"{e['cos'][r, k]:.2f}", ha="center", va="center",
                    fontsize=4.6, color=st.N["ink"])
    A([c.right("u", pad=0.75), c.left("cos", pad=0.95)],
      "cosine of every pair of rows", color=CHECK_ARROW, ls=CHECK_LS, wrap=12,
      at=(XD + 12.5, c.right("u")[1] + 0.5), dx=0, ha="center")
    y -= hD + GAP + 0.9

    # ---- what u_d generates: the FiLM terms and the query --------------------
    # The three panels are staggered to the right so that each one's line down
    # into the joined path runs clear of the panels below it.
    c.section(6, XD - 1.6, y + 1.45, "From the drug vector", "once per drug")
    XR = XD + 16.4
    ub = c.bottom("u", 0.5)
    c.rail([(ub[0], ub[1]), (ub[0], y + 1.15), (XR, y + 1.15)], color=DRUG_ARROW)
    Lg = mm.lim(e["gamma"], q=100)
    Lb = mm.lim(e["beta"], q=100)
    Lqq = mm.lim(e["q"])
    rail_bottom = y + 1.15
    exit_x, wq = {}, 10.4
    for k, (key, lo, hi, op) in enumerate((
            ("gamma", -Lg, Lg,
             f"Linear {d} to {2 * d} on u_d: outputs 1 to {d}"),
            ("beta", -Lb, Lb, f"the same Linear: outputs {d + 1} to {2 * d}"),
            ("q", -Lqq, Lqq, f"Linear {d} to {d} on u_d"))):
        xk = XD + 2.2 * k
        ax = P(key, xk, y, wq, hD, e[key], DD, lo, hi, ttl(key), rows=dlabs,
               fs=6.8, extend="neither")
        ax.add_patch(Rectangle((-0.5, j - 0.5), d, 1, fill=False,
                               ec=st.N["ink"], lw=1.1))
        yc = c.right(key, 0.3)[1]
        c.rail([(XR, rail_bottom), (XR, yc)], color=DRUG_ARROW)
        rail_bottom = yc
        A([(XR, yc), c.right(key, 0.3, pad=0.75)], op, color=DRUG_ARROW, wrap=24,
          at=(XR + 0.3, yc + 0.1), dx=0)
        exit_x[key] = xk + (0.9, 1.1, 1.4)[k]       # clear of the rows below
        y -= hD + GAP
    d_bottom = y + GAP - 1.1

    # =================== the joined path ======================================
    yj = min(g_bottom, d_bottom) - 1.2
    c.band(0.4, yTOP + 0.35, 23.2, g_bottom, name="genotype")
    c.band(23.8, yTOP + 0.35, W - 0.4, d_bottom, name="drug")
    y = yj - 0.9
    c.section(7, XC, y, "The join",
              f"once per (isolate, drug); drawn for {drug.lower()}")
    y -= 1.9
    y_elbow = yj - 1.95
    Lj = mm.lim(e["z"], e["scaled"], e["zf"])
    P("scaled", XJ, y, WJ, hL, e["scaled"], DD, -Lj, Lj, ttl("scaled"), rows=loci,
      fs=6.6)
    zb = c.bottom("z", 0.9)
    A([zb, (zb[0], y_elbow), (XJ + WJ * 0.25, y_elbow),
       (XJ + WJ * 0.25, c.top("scaled", 0.25)[1])],
      f"the {nL} locus rows of z", at=(zb[0] + 4.6, y_elbow + 0.4), dx=0,
      wrap=30)
    gb = (exit_x["gamma"], c.bottom("gamma", 0.1)[1])
    A([gb, (gb[0], y_elbow), (XJ + WJ * 0.75, y_elbow),
       (XJ + WJ * 0.75, c.top("scaled", 0.75)[1])],
      f"multiply every locus row, column by column, by {drug.lower()}'s row of "
      f"1 + gamma", color=DRUG_ARROW, wrap=30, ha="right",
      at=(gb[0] - 0.25, y_elbow + 0.62), dx=0)
    y -= hL + GAP
    P("zf", XJ, y, WJ, hL, e["zf"], DD, -Lj, Lj, ttl("zf"), rows=loci, fs=6.6)
    A([c.bottom("scaled"), c.top("zf")],
      f"add {drug.lower()}'s row of beta to every locus row", wrap=40,
      color=DRUG_ARROW)
    bb = (exit_x["beta"], c.bottom("beta", 0.1)[1])
    yb2 = y - hL * 0.3
    A([bb, (bb[0], yb2), c.right("zf", 0.3, pad=0.75)],
      f"{drug.lower()}'s row of beta",
      color=DRUG_ARROW, wrap=24,
      at=(bb[0] + 0.25, yb2 + 0.62), dx=0)
    # the two differences: isoniazid's next to z', rifampicin's beside it. Only
    # isoniazid's is a subtraction from the z' drawn here, so only it is linked.
    Ld = mm.lim(e["d1"], e["d2"])
    for key, xk in (("d2", XC), ("d1", XC + 5.8)):
        P(key, xk, y, 4.8, hL, e[key], DD, -Ld, Ld, ttl(key), rows=loci, fs=6.6)
    p0_, p1_ = c.left("zf", 0.3, pad=0.75), c.right("d1", 0.3, pad=0.75)
    A([p0_, p1_], "subtract z", color=CHECK_ARROW, ls=CHECK_LS, wrap=16,
      at=((p0_[0] + p1_[0]) / 2, p0_[1] + 0.42), dx=0, ha="center")
    y -= hL + GAP

    # ---- stage 2 and the readout --------------------------------------------
    c.section(8, XC, y + 0.75, "Stage 2 and the readout",
              "once per (isolate, drug)")
    Lf = mm.lim(e["fus0"], e["fus1"])
    for key, src, op in (
            ("fus0", "zf", f"transformer layer 1: every locus attends to all "
                           f"{nL} loci"),
            ("fus1", "fus0", f"transformer layer 2: every locus attends to all "
                             f"{nL} loci")):
        P(key, XJ, y, WJ, hL, e[key], DD, -Lf, Lf, ttl(key), rows=loci, fs=6.6)
        A([c.bottom(src), c.top(key)], op, wrap=46, color=DRUG_ARROW)
        y -= hL + GAP

    ha_ = D * 0.34
    ax = P("attn", XJ, y, WJ, ha_, e["attn"], SD, 0, 1, ttl("attn"), rows=dlabs,
           cols=loci, grid=True, fs=7.2, extend="neither", foot=1.25)
    plt.setp(ax.get_xticklabels(), rotation=0)
    for r, dn in enumerate(tr.drugs):
        for k in range(nL):
            ax.text(k, r, f"{e['attn'][r, k]:.2f}", ha="center", va="center",
                    fontsize=6.2,
                    color=st.N["surface"] if e["attn"][r, k] > 0.6 else st.N["ink"])
        for lo in tr.targets[dn]:
            ax.add_patch(Rectangle((loci.index(lo) - 0.5, r - 0.5), 1, 1,
                                   fill=False, ec=st.N["ink"], lw=1.2, zorder=5))
    ax.plot([], [], marker="s", ms=8, mfc="none", mec=st.N["ink"], mew=1.2,
            ls="none", label="the drug's target loci")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.20), frameon=False,
              fontsize=7.5)
    ax.set_xlabel("locus attended to (key)", fontsize=7.2, color=st.N["ink2"])
    ax.set_ylabel("drug asked about (query)", fontsize=7.2, color=st.N["ink2"])
    A([c.bottom("fus1"), c.top("attn")],
      f"attention weights: the drug's query against each of the {nL} fused "
      f"locus rows", wrap=46, color=DRUG_ARROW)
    qb = (exit_x["q"], c.bottom("q", 0.1)[1])
    yq = y - ha_ * 0.3
    A([qb, (qb[0], yq), c.right("attn", 0.3, pad=0.75)],
      "each drug's row of q_d, the query", color=DRUG_ARROW,
      wrap=22, at=(qb[0] + 0.25, yq + 0.62), dx=0)
    y -= ha_ + GAP + 1.0

    Lp = mm.lim(e["pooled"])
    P("pooled", XJ, y, WJ, hD, e["pooled"], DD, -Lp, Lp, ttl("pooled"), rows=dlabs,
      fs=6.8)
    A([c.bottom("attn", 0.5), c.top("pooled")],
      "attention output: the fused locus rows averaged with those weights",
      wrap=46, color=DRUG_ARROW)
    y -= hD + GAP
    nH = e["hidden"].shape[1]
    Ln = mm.lim(e["normed"])
    P("normed", XJ, y, WJ, hD, e["normed"], DD, -Ln, Ln, ttl("normed"), rows=dlabs,
      fs=6.8)
    A([c.bottom("pooled"), c.top("normed")], f"LayerNorm over the {d} dimensions",
      wrap=46, color=DRUG_ARROW)
    y -= hD + GAP
    Lh = mm.lim(e["pre"], e["hidden"])
    P("pre", XJ, y, WJ, hD, e["pre"], DD, -Lh, Lh, ttl("pre"), rows=dlabs, fs=6.8,
      xlabel=f"hidden unit (1 to {nH})")
    A([c.bottom("normed"), c.top("pre")], f"Linear {d} to {nH}", wrap=46,
      color=DRUG_ARROW)
    y -= hD + GAP
    P("hidden", XJ, y, WJ, hD, e["hidden"], SD, 0, Lh, ttl("hidden"), rows=dlabs,
      fs=6.8, extend="max", xlabel=f"hidden unit (1 to {nH})")
    A([c.bottom("pre"), c.top("hidden")], "ReLU",
      wrap=46, color=DRUG_ARROW)
    y -= hD + GAP

    # the logit, then the probability beside it: one arrow each, both straight
    ho = D * 0.3
    xl, wl = XJ + 3.6, 1.8
    Ll = mm.lim(e["logits"], q=100)
    ax = P("logit", xl, y, wl, ho, e["logits"].reshape(D, 1), DD, -Ll, Ll,
           ttl("logit"), rows=dlabs, cols=["logit"], grid=True, fs=7.5, cbar=False,
           foot=0.3)
    mm.annotate(ax, e["logits"].reshape(D, 1), fmt="{:+.2f}", fs=7.5,
                color=st.N["ink"])
    xc = xl + wl / 2
    A([(xc, c.bottom("hidden")[1]), c.top("logit")], f"Linear {nH} to 1", wrap=20,
      color=DRUG_ARROW)
    xp, wp = xl + wl + 3.1, 3.6
    Mo = np.column_stack([e["p_s"], np.full(D, np.nan)])
    ax = P("p_out", xp, y, wp, ho, Mo, SD.with_extremes(bad=st.N["surface"]), 0, 1.6,
           ttl("p_out"), rows=dlabs, cols=["P(susceptible)", "phenotype"],
           grid=True, fs=7.5, cbar=False, foot=0.3)
    for r in range(D):
        ax.text(0, r, f"{e['p_s'][r]:.3f}", ha="center", va="center", fontsize=7.5,
                color=st.N["ink"])
        ax.text(1, r, {0.0: "R", 1.0: "S"}.get(float(tr.y[r]), "no label"),
                ha="center", va="center", fontsize=7.0, color=st.N["ink"])
    ym = y - ho / 2
    A([(xl + wl + 0.2, ym), (xp - 1.25, ym)], "sigmoid", color=DRUG_ARROW, wrap=12,
      at=((xl + wl + 0.2 + xp - 1.25) / 2, ym + 0.32), dx=0, ha="center")

    c.band(0.4, yj, W - 0.4, y - ho - 0.8, name="join")
    assert set(c.boxes) == set(inv), \
        f"panels drawn {sorted(set(c.boxes) ^ set(inv))} are not the inventory"
    fig = c.finish()
    _SIZE[STEM] = tuple(round(float(v), 2) for v in fig.get_size_inches())
    return fig


# ======================================================================== facts
def facts(tr=None):
    """Every number the prose around this poster may print, all read from `tr`."""
    tr = T.load() if tr is None else tr
    e = steps(tr)
    inv = _inventory(tr, e)
    blocks, total = T.param_blocks(tr.net)
    return {
        "stem": STEM, "run": T.RUN, "isolate": tr.isolate, "arm": tr.net.arm,
        "drug_repr": tr.net.repr_name, "ckpt": str(tr.ckpt),
        "n_params": total, "param_blocks": blocks,
        "token_width": int(tr.x.shape[-1]), "d_model": int(tr.net.d_model),
        "n_loci": len(tr.loci), "n_drugs": len(tr.drugs),
        "n_tokens_drawn": len(tr.token_rows),
        "n_gene_tokens_drawn": int(tr.drug_tok_mask.sum()),
        "example_drug": tr.drugs[tr.j], "second_drug": tr.drugs[tr.j2],
        "n_panels": len(inv),
        "panels": {k: {"title": t, "shape": list(s)} for k, (t, s) in inv.items()},
        # the height is whatever the content needs, so it is known only once the
        # poster has been laid out
        "width_in": W, "size_in": _SIZE.get(STEM),
        "dpi": DPI_PNG, "dpi_preview": DPI_PREVIEW,
        "files": [str(st.OUT / f"{STEM}.png"), str(st.OUT / f"{STEM}.pdf"),
                  str(st.OUT / f"{STEM}_preview.png")],
        "sections": [
            (1, "Genotype input", "once per isolate"),
            (2, "Genotype token", "once per isolate"),
            (3, "Stage 1 output", "once per isolate"),
            (4, "Drug input", "once per drug"),
            (5, "Drug tower", "once per drug"),
            (6, "From the drug vector", "once per drug"),
            (7, "The join", "once per (isolate, drug)"),
            (8, "Stage 2 and the readout", "once per (isolate, drug)"),
        ],
        "lean_model_in_this_map": [
            "no per-locus FiLM adapter: the five addends are summed under one "
            "LayerNorm, with no learned per-locus scale and shift between them",
            "no keyed summary norm: z IS the [NULL] row of the last within-locus "
            "layer, so the map has no normalisation step after stage 1",
            f"no binding-site distance channels: the token is "
            f"{int(tr.x.shape[-1])} channels wide and carries nothing indexed by "
            f"the drug set, so stage 1 is drawn once per isolate and its z "
            f"serves all {len(tr.drugs)} drugs",
        ],
        "assertions": dict(e["audit"]),
        "trace_audit": dict(tr.audit),
    }


# ========================================================================= draw
def draw(stem, tr=None):
    """The figure, returned and neither saved nor closed."""
    if stem not in STEMS:
        raise KeyError(f"{stem!r} is not one of {STEMS}")
    return _draw_map(T.load() if tr is None else tr)


def _save(fig, stem, outdir=st.OUT):
    """`style.check` (the convention check), then PNG, PDF and a preview.

    `style.save` is not used only because it fixes the PNG at 200 dpi, which on
    a poster this size is a 150-megapixel raster. The check it exists for is
    passed to the shared writer and is never weakened.
    """
    return mm.save_poster(fig, stem, outdir, dpi=DPI_PNG, dpi_preview=DPI_PREVIEW,
                          check=st.check)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The DrugFusion matrix-map poster.")
    ap.add_argument("--out", default=str(st.OUT),
                    help="directory to write into (default: the figures folder)")
    args = ap.parse_args(argv)
    tr = T.load()
    f = facts(tr)
    print(f"DrugFusion {f['arm']} ({f['run']}), isolate {f['isolate']}: "
          f"{f['n_panels']} matrices, {st.fmt_params(f['n_params'])} parameters")
    print(f"  token width {f['token_width']}  d_model {f['d_model']}  "
          f"{f['n_tokens_drawn']} genotype tokens  "
          f"{f['n_gene_tokens_drawn']} gene tokens")
    for n, name, rate in f["sections"]:
        print(f"  {n}  {name:<26s} {rate}")
    print("  panels:")
    for k, p in f["panels"].items():
        print(f"    {k:<12s} {str(tuple(p['shape'])):>12s}  {p['title']}")
    print("  what the lean model changed here:")
    for line in f["lean_model_in_this_map"]:
        print(f"    - {line}")
    print("  assertions, max |delta| against the real pass:")
    for k, v in f["assertions"].items():
        print(f"    {k:<46s} {v if isinstance(v, str) else f'{v:.2e}'}")
    fig = draw(STEM, tr)
    _save(fig, STEM, Path(args.out))
    plt.close(fig)
    print("[ok] arch_matrix_map written")


if __name__ == "__main__":
    main()
