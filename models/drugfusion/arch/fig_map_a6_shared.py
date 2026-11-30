"""Matrix map of DrugFusion arm A6 with a drug-agnostic shared read blended in
(autoresearch NOTES idea 5), drawn against the existing A3 map
(`outputs/results/figures/drugfusion/arch_matrix_map.*`).

    python -m models.drugfusion.arch.fig_map_a6_shared --out outputs/results/figures/drugfusion

SHAPES ONLY. The shared read is not built yet, so there is no checkpoint and no
held-out isolate: the weights are seeded random and the isolate is seeded
dummy data. Every shape is the real one for the autoresearch incumbent (A6,
`--fusion-layers 0`, GenomeFusion whole-genome tower): d_model 128, 4 heads,
8 latents, 1 latent layer, head hidden 256, 17 drugs (11 trained + 6 held out),
and an isolate with ~707 active loci plus the reference slot.

What the stand-in module is. `A6SharedRead` holds exactly the layers
`DrugFusionNet._latent_read` uses (film, q_proj, lat_slots, the tower's
pool_attn, lat_mix, and the tower's norm/fc1/fc_out head) and runs them in the
same order, plus the two parameters the trial adds:

    shared_slots (n_latents, d)  queries that do not depend on the drug
    mix_w        scalar          alpha = sigmoid(mix_w)

The shared read uses the SAME pool_attn, lat_mix and head as the per-drug read,
on the UN-FiLMed locus vectors z (FiLM is drug-conditioned, so a drug-
independent read cannot use the FiLM'd keys), and the blend is on the logit:

    logit_d = (1 - alpha) * per_drug_logit_d + alpha * shared_logit

Those two choices (weights shared with the per-drug read; blend on logits, not
on the pooled vector) are this file's reading of "one flag, a learned mixing
weight"; change `A6SharedRead.forward` if the trial is built differently.

Colours: copper = genotype side, pink = a step that uses the drug as in the A3
map, plum = an A6 step (not in the A3 map), moss = added by this trial.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import matrix_map as mm
from models.drugfusion.arch import style as st

# ============================================================== [1] CONFIG
STEM = "arch_matrix_map_a6_shared"
#: --single: the forward pass of ONE (isolate, drug) pair, u has one row
SINGLE = False
RUN = "seeded random weights"
SAMPLE = "dummy isolate"
WIDTH = 46.0
ATOL = 1e-5
D, NHEAD, M_LAT, HIDDEN, FF = 128, 4, 8, 256, 256
N_ACTIVE = 707                       # active loci of one isolate; slot 0 = reference
TRAINED = ['AMIKACIN', 'CAPREOMYCIN', 'ETHAMBUTOL', 'ETHIONAMIDE', 'ISONIAZID',
           'KANAMYCIN', 'LEVOFLOXACIN', 'MOXIFLOXACIN', 'PYRAZINAMIDE', 'RIFAMPICIN',
           'STREPTOMYCIN']
HELD_OUT = ['OFLOXACIN', 'RIFABUTIN', 'PROTHIONAMIDE', 'PARA-AMINOSALICYLIC_ACID',
            'CYCLOSERINE', 'AMOXICILLIN']
DRUGS = TRAINED + HELD_OUT
SHOWN = "PROTHIONAMIDE"              # the drug whose per-drug read is drawn
ALPHA0 = 0.6                         # dummy value of the learned mixing weight

HUE_G = "#b26235"                    # copper: genotype side
HUE_D = "#c57fa6"                    # dusty pink: drug side, as in the A3 map
HUE_A6 = "#784d96"                   # plum: A6 steps absent from the A3 map
HUE_NEW = "#4f7638"                  # moss: added by the shared-read trial


class A6SharedRead(nn.Module):
    """A6's latent read (layers and order as in `DrugFusionNet._latent_read`)
    plus the shared, drug-independent read and the learned blend."""

    def __init__(self, d=D, nhead=NHEAD, m=M_LAT, hidden=HIDDEN, ff=FF):
        super().__init__()
        self.film = nn.Linear(d, 2 * d)
        self.q_proj = nn.Linear(d, d)
        self.lat_slots = nn.Parameter(torch.randn(m, d) * 0.3)
        self.pool_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.lat_mix = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, nhead, ff, dropout=0.0, batch_first=True,
                                       norm_first=True), 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc_out = nn.Linear(hidden, 1)
        # ---- added by the trial
        self.shared_slots = nn.Parameter(torch.randn(m, d) * 0.3)
        self.mix_w = nn.Parameter(torch.tensor(float(np.log(ALPHA0 / (1 - ALPHA0)))))
        self.m = m

    def attend(self, keys, q):
        return self.pool_attn(q, keys, keys, need_weights=False)[0]

    def score(self, pooled):
        return self.fc_out(F.relu(self.fc1(self.norm(pooled)))).squeeze(-1)

    def per_drug(self, z, u):
        B, L, d = z.shape
        n_q, m = u.shape[0], self.m
        gamma, beta = self.film(u).chunk(2, dim=-1)
        keys = (z.unsqueeze(1) * (1.0 + gamma.view(1, n_q, 1, d))
                + beta.view(1, n_q, 1, d)).reshape(B * n_q, L, d)
        q = self.q_proj(u).unsqueeze(1) + self.lat_slots.unsqueeze(0)
        q = q.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_q, m, d)
        lat = self.lat_mix(self.attend(keys, q))
        return self.score(lat.mean(1)).view(B, n_q)

    def shared(self, z):
        q = self.shared_slots.unsqueeze(0).expand(z.shape[0], -1, -1)
        lat = self.lat_mix(self.attend(z, q))
        return self.score(lat.mean(1))                               # (B,)

    def forward(self, z, u):
        alpha = torch.sigmoid(self.mix_w)
        return (1 - alpha) * self.per_drug(z, u) + alpha * self.shared(z).unsqueeze(1)


# ============================================================== [2] trace
def _dummy_inputs(g):
    """z (1, 1 + N_ACTIVE, d): the tower's locus vectors; u (17, d): drug vectors.
    Seeded and structured only so the heatmaps are not uniform noise."""
    L = 1 + N_ACTIVE
    base = torch.randn(L, 8, generator=g) @ torch.randn(8, D, generator=g) * 0.35
    z = base + 0.25 * torch.randn(L, D, generator=g)
    z[0] = 0.8 * torch.randn(D, generator=g)                         # reference slot
    hot = torch.randperm(L - 1, generator=g)[:25] + 1                # a few busy loci
    z[hot] += 1.2 * torch.randn(25, D, generator=g)
    cls = torch.randn(6, D, generator=g)
    which = [0, 0, 1, 2, 3, 0, 4, 4, 5, 1, 0, 4, 1, 2, 3, 3, 3]
    u = torch.stack([cls[k] for k in which]) * 0.6 + 0.4 * torch.randn(len(DRUGS), D,
                                                                     generator=g)
    return z.unsqueeze(0), u


def trace():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    net = A6SharedRead().eval()
    with torch.no_grad():                # dummy only: random q/k give a flat softmax
        net.pool_attn.in_proj_weight[:2 * D] *= 6.0
    z, u = _dummy_inputs(g)
    hooks = {"film": net.film, "q_proj": net.q_proj, "lat_mix": net.lat_mix,
             "norm": net.norm, "fc1": net.fc1, "fc_out": net.fc_out}
    with mm.Capture(hooks) as cap, torch.no_grad():
        y = net(z, u)
    return {"net": net, "z": z, "u": u, "y": y, "cap": cap,
            "slots": ["reference"] + [f"locus slot {k}" for k in range(1, z.shape[1])]}


# ============================================================== [3] steps
def steps(tr):
    net, a = tr["net"], mm.Audit(atol=ATOL)
    z, u = tr["z"], tr["u"]
    j = DRUGS.index(SHOWN)
    e = {}
    if SINGLE:
        with torch.no_grad():
            y1 = net(z, u[j:j + 1])
        a.close(y1[0, 0], tr["y"][0, j],
                f"{SHOWN} alone == its row of the {len(DRUGS)}-drug pass")
        u, tr["y"], j = u[j:j + 1], y1, 0
    with torch.no_grad():
        gamma, beta = net.film(u).chunk(2, dim=-1)
        qp = net.q_proj(u)
        # the shown drug's per-drug read, one operation at a time
        scaled = z[0] * (1 + gamma[j])
        keys = scaled + beta[j]
        q_j = qp[j:j + 1] + net.lat_slots
        pooled_j, attn_j = net.pool_attn(q_j[None], keys[None], keys[None],
                                         need_weights=True)
        mixed_j = net.lat_mix(pooled_j)[0]
        # every drug's read, to get the per-drug rows after the mean
        n_q = u.shape[0]
        K = (z.unsqueeze(1) * (1 + gamma.view(1, n_q, 1, D))
             + beta.view(1, n_q, 1, D)).reshape(n_q, -1, D)
        Q = (qp.unsqueeze(1) + net.lat_slots.unsqueeze(0))
        lat_all = net.lat_mix(net.attend(K, Q))                       # (17, m, d)
        a.close(lat_all[j], mixed_j, f"{SHOWN}: batched read == step-by-step read")
        mean_d = lat_all.mean(1)
        normed_d = net.norm(mean_d)
        hid_d = F.relu(net.fc1(normed_d))
        logit_d = net.fc_out(hid_d).squeeze(-1)
        a.close(logit_d, net.per_drug(z, u)[0], "per-drug logits == A6 _latent_read")
        # the shared read
        sq = net.shared_slots
        pooled_s, attn_s = net.pool_attn(sq[None], z, z, need_weights=True)
        mixed_s = net.lat_mix(pooled_s)[0]
        mean_s = mixed_s.mean(0, keepdim=True)
        normed_s = net.norm(mean_s)
        hid_s = F.relu(net.fc1(normed_s))
        logit_s = net.fc_out(hid_s).squeeze(-1)
        a.close(logit_s, net.shared(z), "shared logit == shared()")
        alpha = torch.sigmoid(net.mix_w)
        part_d = (1 - alpha) * logit_d
        part_s = (alpha * logit_s).expand(n_q)
        blended = part_d + part_s
        a.close(blended, tr["y"][0], "traced logits == model(z, u)")
    e.update(z=z[0], u=u, gamma=gamma, beta=beta, qp=qp, qp_j=qp[j:j + 1],
             lat_slots=net.lat_slots, scaled=scaled, keys=keys, q_j=q_j,
             attn_j=attn_j[0], pooled_j=pooled_j[0], mixed_j=mixed_j, mean_d=mean_d,
             normed_d=normed_d, hid_d=hid_d, logit_d=logit_d[:, None],
             sq=sq, attn_s=attn_s[0], pooled_s=pooled_s[0], mixed_s=mixed_s,
             mean_s=mean_s, normed_s=normed_s, hid_s=hid_s, logit_s=logit_s[:, None],
             part_d=part_d[:, None], part_s=part_s[:, None], blended=blended[:, None],
             p=torch.sigmoid(blended)[:, None])
    e = {k: mm.to_np(v) for k, v in e.items()}
    e["alpha"] = float(alpha)
    e["audit"] = a
    return e


# ============================================================== [4] draw
LAB_A3 = "a step that uses the drug, as in the A3 map"
LAB_A6 = "an A6 step, not in the A3 map"
LAB_NEW = "added by this trial: shared read and blend"
XL, XR, WR = 4.0, 25.5, 13.0           # left / right column panel edges, read width
WV = 3.0                               # width of a one-column value panel


def build(tr, e):
    L = e["z"].shape[0]
    names = [SHOWN] if SINGLE else DRUGS
    grp = None if SINGLE else ["trained"] * len(TRAINED) + ["held out"] * len(HELD_OUT)
    lat = [f"latent {k + 1}" for k in range(M_LAT)]
    slot_x = f"locus slot (0 = reference, 1 to {L - 1} active loci)"
    m = mm.Map(WIDTH, f"DrugFusion A6 + shared read, {SAMPLE}, {RUN}: every matrix of one "
               + ("(isolate, drug) " if SINGLE else "") + "forward pass",
               f"GenomeFusion tower  |  {L} locus slots  |  "
               + (f"one drug ({SHOWN}, held out)" if SINGLE else
                  f"{len(DRUGS)} drugs ({len(TRAINED)} trained, {len(HELD_OUT)} held out)")
               + f"  |  width {D}  |  {M_LAT} latents  |  each arrow is one operation")
    c = m.canvas

    def rel(lane, xabs):
        return xabs - lane.x

    def fr(key, xabs):
        x, _t, w, _h, _f = c.box(key)
        return (xabs - x) / w

    def sync(*lanes):
        y = min(ln.y for ln in lanes)
        for ln in lanes:
            ln.y = y

    def side(src, xsrc, dst, text, color, pad=0.9, label_left=False):
        """down from `src` at x, then left into the right edge of `dst`"""
        p0 = c.bottom(src, fr(src, xsrc))
        p1 = c.right(dst, 0.5, pad=pad)
        at = (p0[0] - 0.15, p1[1] + 1.1) if label_left else (p0[0] + 0.2, p1[1] + 0.55)
        c.arrow([p0, (p0[0], p1[1]), p1], text, color=color, wrap=14,
                at=at, dx=0, ha="right" if label_left else "left")
        m.ops.append((src, dst, text))

    def straight(src, dst, text, xabs, color, wrap=30):
        c.connect(src, dst, text, src_frac=fr(src, xabs), dst_frac=fr(dst, xabs),
                  color=color, wrap=wrap)
        m.ops.append((src, dst, text))

    # ---- band 1: inputs -------------------------------------------------------
    GL = m.lane("inputs: genotype", x=0.6, width=22.2, hue=HUE_G, arrow=HUE_D,
                arrow_label=LAB_A3)
    GL.section("Locus vectors", rate="once per isolate; GenomeFusion tower output")
    GR = m.lane("inputs: drug", x=23.2, width=22.2, hue=HUE_D, arrow=HUE_D,
                arrow_label=LAB_A3)
    GR.section("Drug vector" if SINGLE else "Drug vectors",
               rate="once per drug; drug tower output")
    GL.matrix("z", e["z"], "z, locus vectors", x=rel(GL, XL), w=WR, h=3.0,
              ylabel=f"locus slot (0 = reference, 1 to {L - 1})")
    GR.matrix("u", e["u"], "u, drug vector" if SINGLE else "u, drug vectors",
              rows=names, groups=grp, x=rel(GR, XR), w=19.3)
    Lf = mm.lim(e["gamma"], e["beta"])
    y0, ys = GR.y, []
    for i, (key, M, title, op, lim) in enumerate([
            ("gamma", e["gamma"], "gamma, FiLM scale minus 1",
             f"film: Linear {D} to {2 * D}, outputs 1 to {D}", Lf),
            ("beta", e["beta"], "beta, FiLM shift", f"film: outputs {D + 1} to {2 * D}", Lf),
            ("qp", e["qp"], "q_proj(u)", f"q_proj: Linear {D} to {D}", None)]):
        GR.y = y0
        xa = XR + i * 6.8
        GR.matrix(key, M, title, rows=names if i == 0 else None, groups=grp, lim=lim,
                  x=rel(GR, xa), w=5.6, src="u", op=op, wrap=20,
                  src_frac=fr("u", xa + 1.0), dst_frac=1.0 / 5.6)
        ys.append(GR.y)
    GR.y = min(ys)

    # ---- band 2: queries and keys ---------------------------------------------
    QL = m.lane("shared queries", x=0.6, width=22.2, hue=HUE_NEW, arrow=HUE_NEW,
                below=[GL, GR], arrow_label=LAB_NEW)
    QL.section("Shared query slots", rate="learned; no input")
    QR = m.lane("per-drug keys and queries", x=23.2, width=22.2, hue=HUE_D, arrow=HUE_A6,
                below=[GL, GR], arrow_label=LAB_A6)
    QR.section(f"Keys and queries, {SHOWN}", rate="once per (isolate, drug)")
    sync(QL, QR)
    QL.matrix("sq", e["sq"], "shared_slots", rows=lat, x=rel(QL, 9.0), w=8.0)
    y0 = QR.y
    Lk = mm.lim(e["scaled"], e["keys"], e["z"])
    QR.matrix("scaled", e["scaled"], "z x (1 + gamma)", x=rel(QR, XR), w=8.0, h=2.2,
              lim=Lk)
    straight("gamma", "scaled", f"{SHOWN}'s 1 + gamma, column by column", XR + 1.0,
             HUE_D, wrap=24)
    pz = c.right("z", 0.5, pad=0.95)
    ps = c.left("scaled", 0.5, pad=0.1)
    c.arrow([pz, (21.9, pz[1]), (21.9, ps[1]), ps], "every row of z", color=HUE_D,
            at=(pz[0] + 0.1, pz[1] + 0.35), dx=0)
    m.ops.append(("z", "scaled", "every row of z"))
    QR.matrix("keys", e["keys"], "FiLM'd keys", x=rel(QR, XR), w=8.0, h=2.2, lim=Lk,
              src="scaled", op=f"add {SHOWN}'s row of beta", color=HUE_D)
    side("beta", XR + 6.8 + 2.8, "keys", "row of beta", HUE_D, pad=0.95,
         label_left=True)
    yk = QR.y
    QR.y = y0
    QR.matrix("lat_slots", e["lat_slots"], "lat_slots", rows=lat, x=rel(QR, 37.0),
              w=3.6)
    QR.fan_in("q_j", e["q_j"], "latent queries", ["qp", "lat_slots"],
              op=f"add {SHOWN}'s q_proj row to each of the 8 slots", rows=lat,
              x=rel(QR, 37.0), w=7.8)
    QR.y = min(QR.y, yk)

    # ---- band 3: the two reads, row for row -----------------------------------
    SL = m.lane("shared read", x=0.6, width=22.2, hue=HUE_NEW, arrow=HUE_NEW,
                below=[QL, QR], arrow_label=LAB_NEW)
    SL.section("Shared read", rate="once per isolate")
    SR = m.lane("per-drug read", x=23.2, width=22.2, hue=HUE_D, arrow=HUE_A6,
                below=[QL, QR], arrow_label=LAB_A6)
    SR.section(f"Per-drug read, {SHOWN}", rate="once per (isolate, drug)")
    sync(SL, SR)
    SL.matrix("attn_s", e["attn_s"], "attention, shared slots over z", rows=lat,
              kind="positive", dims=False, xlabel=slot_x, x=rel(SL, XL), w=WR,
              src="z", src_frac=fr("z", XL + 1.2), dst_frac=1.2 / WR, wrap=24,
              op="pool_attn: each shared slot against every row of z (4 heads averaged)")
    straight("sq", "attn_s", "queries", 13.0, HUE_NEW)
    SR.matrix("attn_j", e["attn_j"], "attention, latents over the keys", rows=lat,
              kind="positive", dims=False, xlabel=slot_x, x=rel(SR, XR), w=WR,
              src="keys", src_frac=0.5, dst_frac=4.0 / WR, wrap=24,
              op="pool_attn: each latent against every FiLM'd key (4 heads averaged)")
    side("q_j", 37.0 + 3.9, "attn_j", "queries", HUE_A6)
    sync(SL, SR)
    steps_ = [
        ("pooled", "pooled latents", lat, {}, {},
         "pool_attn: weighted sum of the value rows, out projection", None),
        ("mixed", "latents after lat_mix", lat, {}, {},
         "lat_mix: self-attention over the 8 latents", None),
        ("mean", "mean latent", None, {}, {}, "average the 8 latent rows", None),
        ("normed", "after LayerNorm", None, {}, {}, "norm: LayerNorm", HUE_D),
        ("hid", "hidden layer", None, dict(kind="positive", dims=False,
                                           xlabel=f"hidden unit (1 to {HIDDEN})"), {},
         f"fc1: Linear {D} to {HIDDEN}, then ReLU", HUE_D),
        ("logit", "logit", None, dict(cols=["logit"], w=WV, values="{:+.2f}",
                                      cbar=False), {},
         f"fc_out: Linear {HIDDEN} to 1", HUE_D)]
    Lr = {"pooled": mm.lim(e["pooled_s"], e["pooled_j"], e["mixed_s"], e["mixed_j"])}
    Lr["mixed"] = Lr["pooled"]
    for k, title, rows, kw, _, op, col in steps_:
        kw = {"w": WR, **kw}
        lim = Lr.get(k)
        rs = rows or ["shared"]
        rd = rows or names
        ks = "mean_s" if k == "mean" else f"{k}_s"
        kd = "mean_d" if k == "mean" else ("logit_d" if k == "logit" else f"{k}_d"
                                           if k in ("normed", "hid") else f"{k}_j")
        SL.matrix(ks, e[ks], "shared " + title if k == "logit" else title, rows=rs,
                  lim=lim, x=rel(SL, XL), op=op + (" (same weights as the per-drug read)"
                                                    if k in ("mixed", "normed") else ""),
                  wrap=34, **kw)
        SR.matrix(kd, e[kd], "per-drug " + title if k == "logit" else title, rows=rd,
                  groups=grp if rows is None else None, lim=lim, x=rel(SR, XR), op=op,
                  color=col, wrap=34, **kw)
        sync(SL, SR)

    # ---- band 4: the blend ----------------------------------------------------
    B = m.lane("blend", x=0.6, width=44.8, hue=HUE_NEW, arrow=HUE_NEW,
               below=[SL, SR], arrow_label=LAB_NEW)
    B.section("Blend", rate="once per (isolate, drug)")
    B.pill("alpha", f"alpha = sigmoid(mix_w), one learned scalar: {e['alpha']:.2f}",
           x=rel(B, 11.0), w=9.0)
    B.space(1.3)
    Lb = mm.lim(e["part_d"], e["part_s"], e["blended"])
    y0 = B.y
    B.matrix("part_s", e["part_s"], "alpha x shared logit", rows=names, groups=grp,
             cols=["logit"], x=rel(B, XL), w=WV, values="{:+.2f}", cbar=False, lim=Lb)
    ya, B.y = B.y, y0
    B.matrix("part_d", e["part_d"], "(1 - alpha) x per-drug logit", rows=names,
             groups=grp, cols=["logit"], x=rel(B, XR), w=WV, values="{:+.2f}",
             cbar=False, lim=Lb)
    B.y = min(ya, B.y)
    straight("logit_s", "part_s", "multiply by alpha" if SINGLE else
             "multiply by alpha, the same for every drug", XL + 0.4, HUE_NEW, wrap=18)
    straight("logit_d", "part_d", "multiply by 1 - alpha", XR + WV - 0.4, HUE_NEW,
             wrap=18)
    for frac_, (dst, xd) in ((0.3, ("part_s", XL + WV - 0.4)),
                             (0.7, ("part_d", XR + 0.4))):
        p0 = c.bottom("alpha", frac_, pad=0.05)
        p1 = c.top(dst, fr(dst, xd))
        yh = p1[1] + 0.5
        c.arrow([p0, (p0[0], yh), (p1[0], yh), p1], None, color=HUE_NEW)
    B.fan_in("blended", e["blended"], "blended logit", ["part_s", "part_d"],
             op="add the two", rows=names, groups=grp, cols=["logit"],
             x=rel(B, 15.5 - WV / 2), w=WV, values="{:+.2f}", cbar=False, lim=Lb)
    B.matrix("p", e["p"], "P(susceptible)", rows=names, groups=grp, cols=["P(S)"],
             x=rel(B, 15.5 - WV / 2), w=WV, kind="unit", values="{:.3f}", cbar=False,
             op="sigmoid")
    return m


# ==================================================== the same for every model
def facts(tr, e, m):
    return {"stem": STEM, "run": RUN, "sample": SAMPLE, **m.facts(),
            "assertions": dict(e["audit"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(st.OUT))
    ap.add_argument("--single", action="store_true",
                    help=f"one (isolate, drug) pair: {SHOWN} only")
    a = ap.parse_args(argv)
    global SINGLE, STEM
    if a.single:
        SINGLE, STEM = True, STEM + "_single"
    mm.apply_style()
    tr = trace()
    e = steps(tr)
    m = build(tr, e)
    fig = m.finish()
    f = facts(tr, e, m)
    print(f"{f['stem']}: {f['n_panels']} matrices, {len(f['steps'])} model steps")
    for n, title, rate in f["sections"]:
        print(f"  {n}  {title:<34s} {rate}")
    for k, p in f["panels"].items():
        print(f"    {k:<10s} {str(tuple(p['shape'])):>12s}  {p['title']}")
    print("  assertions, max |delta|:")
    e["audit"].report()
    mm.save_poster(fig, STEM, a.out, check=st.check)
    plt.close(fig)


if __name__ == "__main__":
    main()
