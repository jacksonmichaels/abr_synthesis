"""GenomeFusion's forward pass as its real matrices: one held-out isolate, the
trained weights, one operation per arrow.

    sbatch --job-name=map_gf --mem=16G -t 00:30:00 job.sbatch \
        python -m common.matrix_map.render models.genomefusion.arch.fig_map

Default run: the `19r` locus set (the 19 loci plus every locus carrying a WHO
Table-22 regulatory region for one of them, 44 loci). The same isolate is drawn
through LocusFusion by `models/locusfusion/arch/fig_map.py`. `--drug`, `--run`,
`--results` and `--isolate` redraw it for another checkpoint or sample.

Labels are the repo's R=0 / S=1, so `P_S_<drug>` really is P(susceptible). A
prediction CSV written before 2026-11-22 is the complement and is flipped on
the way in (`models.genomefusion.data.to_repo_convention`).

Loads the whole token store (0.8 GB), so it is a job, not a login-node command.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import matrix_map as mm
from common import paper_style as ps
from models.genomefusion.data import (LABEL_CONVENTION, BatchBuilder, TokenStore,
                                      predictions_convention, to_repo_convention)
from models.genomefusion.layout import (CONSEQUENCES, RESIDUE_SYMBOLS, channel_names)
from models.genomefusion.network import GF_DEFAULTS, GenomeFusionNet, _sinusoid
from models.genomefusion.partition import load_or_build

# ============================================================== [1] CONFIG
ROOT = Path(__file__).resolve().parents[3]
RUN = "gf19r_L2"
RESULTS = ROOT / "experiments" / "confound_mask" / "results"
DRUG = "KANAMYCIN"
#: a lineage-2 TEST isolate, kanamycin-resistant, called resistant by this run
#: and by LocusFusion v5_fixed_match_L2; arch/pick_sample.py lists alternatives
ISOLATE = "SAMEA2297088"
OUT = ROOT / "outputs" / "results" / "figures" / "genomefusion"
WIDTH = 34.0
ATOL = 1e-4
GENO = ps.MODEL["locusfusion"]           # the token stream
IDENT = ps.MODALITY["dna"]               # locus identity and the drug query
STAT_NAMES = ["log1p(token count)", "tokens / locus length", "net frame offset / 3",
              "out-of-frame fraction"]


def locus_label(L):
    name = L.gene or L.name
    return f"{name} [reg. {'/'.join(L.regulates)}]" if L.regulates else name


def token_label(T, g, L):
    """One token's row label, decoded from the store's own fields."""
    res, ref, cons = int(T["residue"][g]), int(T["ref_residue"][g]), int(T["consequence"][g])
    span = int(T["span"][g])
    if int(T["codon"][g]) >= 0 and res >= 0:
        r0 = RESIDUE_SYMBOLS[ref] if ref >= 0 else "?"
        lab = f"codon {int(T['codon'][g]) + 1} {r0} to {RESIDUE_SYMBOLS[res]}"
    else:
        lab = f"genome position {int(T['pos'][g]) + 1}"
    if cons >= 0:
        lab += f", {CONSEQUENCES[cons]}"
    if span > 1:
        lab += f", {span} bp"
    return lab


def build_model(ck, partition):
    """The checkpoint's model, with locus features and the regulated-locus edge
    rebuilt exactly as `train.main` builds them."""
    cfg, sd, args = ck["config"], ck["state_dict"], ck["args"]
    loci = np.asarray(ck["loci"], np.int64)
    feats = partition.feature_matrix(
        with_regulated=not args.get("no_regulated_features", False))[loci]
    reg_full = partition.regulated_index()
    remap = np.full(len(partition.loci), -1, np.int64)
    remap[loci] = np.arange(len(loci))
    reg_lid = np.where(reg_full[loci] >= 0, remap[reg_full[loci].clip(0)], -1)
    net = GenomeFusionNet(feats, cfg["drugs"], c_tok=cfg["c_tok"], regulated_lid=reg_lid,
                          **{k: cfg[k] for k in GF_DEFAULTS if k in cfg})
    assert torch.equal(sd["regulated_lid"], net.regulated_lid), \
        "the rebuilt regulated-locus edge is not the checkpoint's"
    assert torch.allclose(sd["locus_feat"], net.locus_feat, atol=1e-6), \
        "the rebuilt locus features are not the checkpoint's"
    net.load_state_dict(sd)
    net.eval()
    return net, loci


# ============================================================== [2] trace
def trace(run=RUN, drug=DRUG, isolate=ISOLATE, results=RESULTS):
    """The checkpoint as training saved it, one test isolate built by the
    model's own batch builder, the hooked pass, and the saved prediction."""
    import pandas as pd
    torch.set_num_threads(min(2, torch.get_num_threads()))
    ckpt = ROOT / "outputs" / "model_weights_gf" / run / drug / "best.pt"
    pred = Path(results) / run / f"{drug}_test_predictions.csv"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    args = ck["args"]
    partition = load_or_build(args["partition_cache"])
    net, loci = build_model(ck, partition)
    assert net.drugs == [drug], f"{ckpt} is a model of {net.drugs}, not {drug}"
    store = TokenStore(args["tokens"])
    bb = BatchBuilder(store, partition, loci=loci, device="cpu")
    row = store.index[isolate]
    b = bb.build([row])
    assert b["P"] > 0 and b["tok_pair"].numel() > 0, f"{isolate} has no token in this locus set"

    hooks = {"pool": net.pool_attn, "norm": net.norm, "fc1": net.fc1, "out": net.fc_out}
    hooks.update({f"fus{k}": l for k, l in enumerate(net.fusion.layers)})
    with mm.Capture(hooks) as cap, torch.no_grad():
        y = net(b)                                       # (1, 1) logit

    # this isolate's rows of the store, in the order the batch holds them
    g_tok = bb.tok_rows[bb.tok_off[row]:bb.tok_off[row + 1]]
    pair_locus = [partition.loci[int(loci[int(l)])] for l in b["pair_lid"]]
    tok_pair = mm.to_np(b["tok_pair"]).astype(int)
    tok_lab = [token_label(store.tok, int(g), pair_locus[p]) for g, p in zip(g_tok, tok_pair)]

    df = pd.read_csv(pred, dtype={"New_ID": str}).set_index("New_ID")
    conv = predictions_convention(pred)
    df = to_repo_convention(df, [drug], conv)
    if conv != LABEL_CONVENTION:
        print(f"[fig_map] {pred} is on the pre-2026-11-22 convention ({conv}); "
              f"y and P_S flipped onto {LABEL_CONVENTION}", flush=True)
    assert isolate in df.index, f"{isolate} is not a test isolate of {pred}"
    return {"net": net, "ck": ck, "cap": cap, "b": b, "y": y, "run": run, "drug": drug,
            "isolate": isolate, "ckpt": ckpt, "pred": pred, "partition": partition,
            "n_loci": len(loci), "locus_set": args.get("locus_set"),
            "pair_names": [locus_label(L) for L in pair_locus], "tok_lab": tok_lab,
            "tok_pair": tok_pair,
            "p_saved": float(df.loc[isolate, f"P_S_{drug}"]),
            "label": float(df.loc[isolate, f"y_{drug}"])}


# ============================================================== [3] steps
def steps(tr):
    """Every single operation as its own matrix. The packed, bucketed stage 1
    is unrolled per (isolate, locus) pair with the model's own layers and
    asserted against `net.encode_pairs`."""
    net, cap, b, a = tr["net"], tr["cap"], tr["b"], mm.Audit(atol=ATOL)
    P, d = b["P"], net.d_model
    tp = tr["tok_pair"]
    e = {}
    with torch.no_grad():
        lid = b["pair_lid"]
        feat = net.locus_feat[lid]                                           # (P, F)
        idterm = net.feat_proj(feat)
        resid = net.residual_scale * net.locus_residual(lid)                 # eval: no dropout
        tgt = net.regulated_lid[lid]
        edge = net.reg_gate * torch.where((tgt >= 0).unsqueeze(-1),
                                          net.locus_residual(tgt.clamp_min(0)),
                                          torch.zeros_like(idterm))
        lvec = idterm + resid + edge
        a.close(lvec, net.locus_vectors(lid), "three identity terms == net.locus_vectors")
        scale, shift = net.film(lid)                                         # 1 + gamma, beta

        x = b["tok_feat"].to(torch.float32)
        sin = _sinusoid(b["tok_coord"], net.pos_dims)
        content, pos = net.tok_proj(x), net.pos_proj(sin)
        nstat = net.null_proj(b["pair_stats"])

        # display rows: for each active locus its [NULL] row, then its tokens
        order = [(p, -1) for p in range(P)] + [(int(p), k) for k, p in enumerate(tp)]
        order.sort(key=lambda r: (r[0], r[1]))
        rp = torch.as_tensor([r[0] for r in order])
        rk = torch.as_tensor([r[1] for r in order])
        isnull = (rk < 0).unsqueeze(-1)
        kk = rk.clamp_min(0)
        zero = torch.zeros(len(order), d)
        T = {"content": torch.where(isnull, zero, content[kk]),
             "pos": torch.where(isnull, zero, pos[kk]),
             "locus": lvec[rp],
             "nemb": torch.where(isnull, net.null_emb.expand(len(order), d), zero),
             "nstat": torch.where(isnull, nstat[rp], zero)}
        total = sum(T.values())
        scaled = total * scale[rp]
        shifted = scaled + shift[rp]
        h0 = net.tok_norm(shifted)
        enc = [torch.zeros_like(h0) for _ in net.encoder.layers]
        for p in range(P):
            sel = torch.nonzero(rp == p, as_tuple=True)[0]
            h = h0[sel][None]
            for k, layer in enumerate(net.encoder.layers):
                h = layer(h)
                enc[k][sel] = h[0]
        nullrow = torch.nonzero(rk < 0, as_tuple=True)[0]
        zraw = enc[-1][nullrow] if enc else h0[nullrow]                      # (P, d)
        a.close(zraw, net.encode_pairs(b), "stage 1 unrolled per locus == net.encode_pairs")
        zin = torch.cat([net.reference[None], zraw], 0)                      # (1 + P, d)
        z = net.summ_norm(zin)
        zmod, pad = net.encode_loci(b)
        a.close(z, zmod[0], "LayerNorm(reference + locus rows) == net.encode_loci")
        fus = [cap[f"fus{k}"][0] for k in range(len(net.fusion.layers))]
        fused = fus[-1][None] if fus else zmod
        q = net.drug_queries[None]
        pooled, attn = net.pool_attn(q, fused, fused, key_padding_mask=pad,
                                     need_weights=True, average_attn_weights=False)
        a.close(pooled, cap["pool"], "per-head attention pass == hooked pool_attn")
        hidden = F.relu(cap["fc1"])
        a.close(net.fc_out(F.relu(net.fc1(net.norm(pooled)))).squeeze(-1), tr["y"],
                "traced logit == model(sample)")
        p_r = torch.sigmoid(tr["y"])
        a.close(p_r.reshape(1), np.array([tr["p_saved"]], np.float32),
                "sigmoid(logit) == the run's saved test prediction")

    names = tr["pair_names"]
    rows = [f"{names[p]} [NULL]" if k < 0 else f"{names[p]} {tr['tok_lab'][k]}"
            for p, k in order]
    e.update(rows=rows, groups=[p for p, _ in order],
             x_rows=[f"{names[int(p)]} {l}" for p, l in zip(tp, tr["tok_lab"])],
             x_groups=list(tp), x=mm.to_np(x), stats=mm.to_np(b["pair_stats"]),
             feat=mm.to_np(feat), idterm=mm.to_np(idterm), resid=mm.to_np(resid),
             edge=mm.to_np(edge), lvec=mm.to_np(lvec),
             gamma=mm.to_np(scale - 1.0), beta=mm.to_np(shift),
             **{k: mm.to_np(v) for k, v in T.items()},
             total=mm.to_np(total), scaled=mm.to_np(scaled), shifted=mm.to_np(shifted),
             h0=mm.to_np(h0), enc=[mm.to_np(v) for v in enc], zraw=mm.to_np(zraw),
             zin=mm.to_np(zin), z=mm.to_np(z), fus=[mm.to_np(v) for v in fus],
             q=mm.to_np(q[0]), attn=mm.to_np(attn[0, :, 0]), pooled=mm.to_np(pooled[0]),
             normed=mm.to_np(cap["norm"][0]), hidden=mm.to_np(hidden[0]),
             logit=mm.to_np(tr["y"]).reshape(1, 1), p=mm.to_np(p_r).reshape(1, 1),
             reg_gate=float(net.reg_gate))
    zn = e["fus"][-1] if e["fus"] else e["z"]
    for key, M in (("cos_z", e["z"]), ("cos_f", zn)):
        u = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        e[key] = u @ u.T
    e["audit"] = a
    return e


# ============================================================== [4] draw
def _lim(*arrays):
    return max(float(mm.lim(*arrays)), 1e-6)


def _beside(lane, main, side):
    """Place `side` level with `main` instead of under it."""
    y0 = lane.y
    main()
    y1, last = lane.y, lane.last
    lane.y = y0
    side()
    lane.y, lane.last = min(lane.y, y1), last


def build(tr, e):
    net, drug = tr["net"], tr["drug"]
    names, tok, grp = tr["pair_names"], e["rows"], e["groups"]
    slots = ["[reference]"] + names
    P, N, d, C = len(names), e["x"].shape[0], net.d_model, e["x"].shape[1]
    pheno = "susceptible" if tr["label"] == 1 else "resistant"
    m = mm.Map(WIDTH, f"GenomeFusion ({tr['run']}, {drug}), isolate {tr['isolate']}: "
                      f"every matrix of one forward pass",
               f"locus set {tr['locus_set']} ({tr['n_loci']} loci)  |  {P} active loci  |  "
               f"{N} tokens  |  {C} channels  |  width {d}  |  phenotype {pheno}  |  "
               f"P(susceptible) {float(e['p'][0, 0]):.3f}  |  fold {tr['ck'].get('fold')} "
               f"checkpoint, held-out lineage-2 test isolate")
    LW, SW, RH = 3.7, 13.0, 0.13
    A = m.lane("genomefusion", x=0.6, width=WIDTH - 1.2, hue=GENO, label_w=LW,
               arrow_label="a model step")
    XS = LW + SW + 4.6                    # left edge of a side panel, lane-relative
    ident, ident_seq = mm.diverging(IDENT), mm.sequential(IDENT)
    w5 = (A.inner_w - 0.95 * 4) / 5       # the width `row` gives each of five panels
    w3 = (A.inner_w - 0.95 * 2) / 3
    fnames = tr["partition"].feature_names
    fnames = fnames if len(fnames) == e["feat"].shape[1] else \
        tr["partition"].own_feature_names

    # ---- 1 ------------------------------------------------------------------
    A.section("Locus identity", rate="once per active locus")
    A.matrix("feat", e["feat"], "active loci x locus features", rows=names, cols=fnames,
             lim=1.0, w=SW, rot=90, cmap=ident, src=None)
    Li = _lim(e["idterm"], e["resid"], e["edge"])
    nf = e["feat"].shape[1]
    A.row([dict(key="idterm", M=e["idterm"], title="feature term", src="feat",
                op=f"two-layer MLP {nf} to {d} on each locus's feature row"),
           dict(key="resid", M=e["resid"], title="residual term", pill="the locus",
                op=f"{net.residual_scale:g} x one learned vector per locus"),
           dict(key="edge", M=e["edge"], title="regulated-gene term",
                pill="the gene the locus regulates",
                op=f"a learned gate ({e['reg_gate']:+.3f}) x that gene's learned vector")],
          rows=names, lim=Li, cmap=ident, row_h=0.15)
    A.fan_in("lvec", e["lvec"], "locus identity vectors", ["idterm", "resid", "edge"],
             op="add the three matrices", rows=names, w=SW, lim=Li, cmap=ident)

    # ---- 2 ------------------------------------------------------------------
    A.section("Token input", rate="once per isolate")
    _beside(A,
            lambda: A.matrix("x", e["x"], "tokens x channels", rows=e["x_rows"],
                             cols=channel_names(), groups=e["x_groups"], lim=1.0, w=SW,
                             row_h=RH, rot=90, src=None),
            lambda: A.matrix("stats", e["stats"], "[NULL] numbers per active locus",
                             rows=names, cols=STAT_NAMES, values="{:.3f}",
                             lim=_lim(e["stats"]), x=LW + 4 * (w5 + 0.95), w=w5,
                             row_h=0.17, rot=90, src=None, cmap=ident))

    # ---- 3 ------------------------------------------------------------------
    A.section("Token build", rate="once per isolate")
    Lt = _lim(e["content"], e["pos"], e["locus"], e["nemb"], e["nstat"])
    A.row([dict(key="content", M=e["content"], title="content term", src="x",
                op=f"Linear {C} to {d} on each token's channel row"),
           dict(key="pos", M=e["pos"], title="position term",
                pill=f"base pairs from the locus start, as {net.pos_dims} sinusoids",
                op=f"Linear {net.pos_dims} to {d}"),
           dict(key="locus", M=e["locus"], title="locus term", cmap=ident,
                pill="the identity vector of the row's locus (section 1)",
                op="copy that vector onto the row"),
           dict(key="nemb", M=e["nemb"], title="[NULL] term", cmap=ident,
                pill="[NULL] rows", op="one learned vector, shared by every locus"),
           dict(key="nstat", M=e["nstat"], title="[NULL] count term", src="stats",
                cmap=ident, op=f"Linear {e['stats'].shape[1]} to {d}, onto the [NULL] row")],
          rows=tok, lim=Lt, row_h=RH, groups=grp)
    A.fan_in("total", e["total"], "the five terms added",
             ["content", "pos", "locus", "nemb", "nstat"], op="add the five matrices",
             rows=tok, groups=grp, w=SW, row_h=RH)
    Lf = _lim(e["gamma"], e["beta"])
    last = "total"
    for key, M, par, ptitle, half, title, op, feed in (
            ("scaled", e["scaled"], e["gamma"], "FiLM scale minus 1", f"outputs 1 to {d}",
             "rows x FiLM scale", "multiply each row by its locus's scale row",
             "the scale row of the row's locus"),
            ("shifted", e["shifted"], e["beta"], "FiLM shift",
             f"outputs {d + 1} to {2 * d}", "rows + FiLM shift",
             "add its locus's shift row", "the shift row of the row's locus")):
        A.pill(f"{key}:id", "the locus feature rows (section 1)", x=XS + 3.0, w=3.0)
        A.matrix(f"{key}:par", par, ptitle, rows=names, x=XS, w=9.0, row_h=0.13, lim=Lf,
                 cmap=ident, src=f"{key}:id", op=f"Linear {nf} to {2 * d}: {half}")
        A.matrix(key, M, title, rows=tok, groups=grp, w=SW, row_h=RH, src=last, op=op)
        m.feed(f"{key}:par", key, feed, into="right")
        last = key
    Lr = _lim(e["h0"], *e["enc"])
    A.matrix("h0", e["h0"], "rows entering the within-locus encoder", rows=tok,
             groups=grp, w=SW, row_h=RH, lim=Lr, src=last,
             op=f"LayerNorm over the {d} dimensions")

    # ---- 4 ------------------------------------------------------------------
    A.section("Within-locus encoder",
              rate=f"once per active locus ({P} runs, shared weights)")
    for k, M in enumerate(e["enc"]):
        A.matrix(f"enc{k}", M, f"after within-locus layer {k + 1}", rows=tok, groups=grp,
                 w=SW, row_h=RH, lim=Lr,
                 op=f"transformer layer {k + 1}: each row attends to the rows of its "
                    f"own locus, then a feed-forward step")

    # ---- 5 ------------------------------------------------------------------
    A.section("Locus vectors", rate="once per isolate")
    A.matrix("zraw", e["zraw"], "the [NULL] row of each active locus", rows=names, w=SW,
             lim=Lr, op="take each locus's [NULL] row")
    A.matrix("zin", e["zin"], "reference row and locus rows", rows=slots, w=SW, lim=Lr,
             op="prepend the learned reference row")
    Lz = _lim(e["z"], *e["fus"])
    A.matrix("z", e["z"], "z, the locus vectors", rows=slots, w=SW, lim=Lz,
             op=f"LayerNorm over the {d} dimensions")
    A.check("cos_z", e["cos_z"], "cosine between rows of z", of="z",
            op="cosine of every pair of rows", kind="cosine", rows=slots, cols=slots)

    # ---- 6 ------------------------------------------------------------------
    A.section("Across-locus encoder", rate="once per isolate")
    last = "z"
    for k, M in enumerate(e["fus"]):
        A.matrix(f"fus{k}", M, f"after across-locus layer {k + 1}", rows=slots, w=SW,
                 lim=Lz, src=last,
                 op=f"transformer layer {k + 1}: every row attends to every row, "
                    f"then a feed-forward step")
        last = f"fus{k}"
    if e["fus"]:
        A.check("cos_f", e["cos_f"], "cosine between fused rows", of=last,
                op="cosine of every pair of rows", kind="cosine", rows=slots, cols=slots)

    # ---- 7 ------------------------------------------------------------------
    A.section("Readout", rate=f"once per drug (this model has one, {drug})")
    H = e["attn"].shape[0]
    A.pill("q:id", "the drug", x=XS + 3.0, w=3.0)
    A.matrix("q", e["q"], "the drug query", rows=[drug], x=XS, w=9.0, h=0.3,
             cmap=ident, src="q:id", op="one learned vector per drug")
    A.matrix("attn", e["attn"], "readout attention over the reference and the loci",
             rows=[f"head {k + 1}" for k in range(H)], cols=slots, kind="unit",
             values="{:.2f}", w=SW, row_h=0.3, rot=90, src=last,
             op=f"dot product of the projected query with each projected row, "
                f"softmax over the rows ({H} heads)")
    m.feed("q", "attn", "the query row", into="right")
    A.matrix("pooled", e["pooled"], "pooled vector", rows=[drug], w=SW, h=0.3,
             lim=_lim(e["pooled"]),
             op="each head's attention-weighted sum of the rows, through the "
                "attention's output projection")
    A.matrix("normed", e["normed"], "normalised pooled vector", rows=[drug], w=SW,
             h=0.3, op=f"LayerNorm over the {d} dimensions")
    nh = e["hidden"].shape[1]
    A.matrix("hidden", e["hidden"], "hidden layer", rows=[drug], kind="positive", w=SW,
             h=0.3, xlabel=f"hidden unit (1 to {nh})", op=f"Linear {d} to {nh}, then ReLU")
    A.matrix("logit", e["logit"], "logit", rows=[drug], cols=["logit"], w=1.6, h=0.3,
             values="{:+.2f}", cbar=False, op=f"Linear {nh} to 1")
    A.matrix("p", e["p"], "probability", rows=[drug], cols=["P(susceptible)"], w=1.6,
             h=0.3, kind="unit", values="{:.3f}", cbar=False, op="sigmoid")
    return m


# ==================================================== the same for every model
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--results", default=str(RESULTS),
                    help="folder holding <run>/<DRUG>_test_predictions.csv")
    ap.add_argument("--drug", default=DRUG)
    ap.add_argument("--isolate", default=ISOLATE)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    mm.apply_style()
    tr = trace(a.run, a.drug.upper(), a.isolate, a.results)
    e = steps(tr)
    m = build(tr, e)
    fig = m.finish()
    f = m.facts()
    stem = f"gf_matrix_map_{a.run}_{a.drug.upper()}"
    print(f"{stem}: isolate {a.isolate}, checkpoint {tr['ckpt']}")
    print(f"  {f['n_panels']} matrices; logit {float(e['logit'][0, 0]):+.4f}, "
          f"P(R) {float(e['p'][0, 0]):.4f}, saved {tr['p_saved']:.4f}, "
          f"label {'S' if tr['label'] == 1 else 'R'}")
    for k, p in f["panels"].items():
        print(f"    {k:<12s} {str(tuple(p['shape'])):>10s}  {p['title']}")
    print("  rows:")
    for r in e["rows"]:
        print(f"    {r}")
    print("  assertions, max |delta| against the real pass:")
    e["audit"].report()
    mm.save_poster(fig, stem, a.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
