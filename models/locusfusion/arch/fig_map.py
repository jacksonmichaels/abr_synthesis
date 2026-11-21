"""LocusFusion's forward pass as its real matrices: one held-out isolate, the
trained weights, one operation per arrow.

    sbatch --job-name=map_lf --mem=16G -t 00:30:00 job.sbatch \
        python -m common.matrix_map.render models.locusfusion.arch.fig_map

The run is the single-drug specialist that reads every drug's promoter windows
and proximity channels (`--input-drugs all`), the 19-locus counterpart of
GenomeFusion's `19r` locus set; `models/genomefusion/arch/fig_map.py` draws the
same isolate through that model. `--drug`, `--run` and `--isolate` redraw it for
another checkpoint or sample.

Reads one row of the 1.1 GB token cache through a memory map, so it is a job,
not a login-node command.
"""
import argparse
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import matrix_map as mm
from common import paper_style as ps
from common import paths
from models.locusfusion.layout import (CONSEQUENCES, RESIDUE_SYMBOLS, SLOTS,
                                       channel_names)
from models.locusfusion.network import LF_DEFAULTS, LocusFusionNet, _sinusoid

# ============================================================== [1] CONFIG
ROOT = Path(__file__).resolve().parents[3]
RUN = "v5_fixed_match_L2"
DRUG = "KANAMYCIN"
#: a lineage-2 TEST isolate, kanamycin-resistant, called resistant by this run
#: and by GenomeFusion gf19r_L2; models/genomefusion/arch/pick_sample.py lists alternatives
ISOLATE = "SAMEA2297088"
OUT = ROOT / "outputs" / "results" / "figures" / "locusfusion"
WIDTH = 34.0
ATOL = 1e-4
GENO = ps.MODEL["locusfusion"]           # the token stream
IDENT = ps.MODALITY["dna"]               # per-locus and per-drug learned vectors


def _paths(run, drug):
    return (ROOT / "outputs" / "model_weights_lf" / run / drug / "best.pt",
            ROOT / "outputs" / "results" / "locusfusion" / run
            / f"{drug}_test_predictions.csv")


def _meta(cache):
    with zipfile.ZipFile(cache) as z:
        return json.loads(str(np.lib.format.read_array(z.open("meta.npy"))))


def _find_cache(ck):
    """The token cache this checkpoint was trained on: the tokenizer's own key
    first, then any cache whose stored config is the checkpoint's."""
    from models.locusfusion import tokenizer as tk
    a = ck["args"]
    drugs = [d.upper() for d in (a.get("input_drugs") or a["drugs"])]
    key = tk.cache_key(drugs=drugs, loci=list(tk.LOCI_19),
                       regulatory=tk.regulatory_for(drugs, tk.LOCI_19),
                       V=tk.MAX_VARIANTS, drop=True, res=True,
                       geno=str(a["genotype_dir"]), reg=str(a["regulatory_dir"]),
                       pheno=str(paths.REAL_PHENOTYPE_CSV), version=1)
    tag = drugs[0] if len(drugs) == 1 else f"multidrug{len(drugs)}"
    cdir = Path(a["token_cache"])
    p = cdir / f"tokens_{tag}_nosyn_res_{key}.npz"
    if p.exists():
        return p
    want = json.dumps(ck["token_config"], sort_keys=True, default=str)
    for p in sorted(cdir.glob(f"tokens_{tag}_nosyn_res_*.npz")):
        if json.dumps(_meta(p)["config"], sort_keys=True, default=str) == want:
            return p
    raise FileNotFoundError(f"no token cache in {cdir} matches the checkpoint")


def _token_rows(x, valid, coord, loci, locus_kind):
    """[(locus index, slot, label)] for every occupied slot, [NULL] first."""
    res0, nres = SLOTS["residue"][0], len(RESIDUE_SYMBOLS)
    cons0, ncons = SLOTS["consequence"][0], len(CONSEQUENCES)
    reg0, reg1 = SLOTS["regulatory"]
    rows = []
    for li, locus in enumerate(loci):
        rows.append((li, 0, f"{locus} [NULL]"))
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
            rows.append((li, 1 + int(s), f"{locus} {lab}"))
    return rows


# ============================================================== [2] trace
def trace(run=RUN, drug=DRUG, isolate=ISOLATE):
    """The checkpoint as training saved it, one test isolate, every module's
    output by hook, and the two closing assertions."""
    import pandas as pd
    torch.set_num_threads(min(2, torch.get_num_threads()))
    ckpt, pred = _paths(run, drug)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, sd = ck["config"], ck["state_dict"]
    net = LocusFusionNet(cfg["loci"], np.asarray(ck["kept"]), cfg["drugs"],
                         prox=sd["prox"].numpy(), dist_drugs=cfg["dist_drugs"],
                         max_variants=cfg["max_variants"], c_base=cfg["c_base"],
                         out_bias=cfg.get("out_bias"),
                         **{k: cfg[k] for k in LF_DEFAULTS if k in cfg})
    net.load_state_dict(sd)
    net.eval()
    assert net.drugs == [drug], f"{ckpt} is a model of {net.drugs}, not {drug}"
    assert net.null_token == "projected" and net.locus_encoder != "per_locus", \
        "this map draws the projected [NULL] token and one shared stage-1 encoder"

    cache = _find_cache(ck)
    meta = _meta(cache)
    assert list(meta["loci"]) == list(net.loci), "cache loci are not the model's"
    assert np.array_equal(np.asarray(mm.memmap_npz(cache, "kept")),
                          np.asarray(ck["kept"])), "cache `kept` is not the checkpoint's"
    i = meta["isolate_ids"].index(isolate)
    xb = {k: torch.as_tensor(mm.npz_row(cache, k, i))
          for k in ("feat", "coord", "valid", "site_pos", "n_occ")}
    xb["coord"] = xb["coord"].float()                    # as train.Data does
    y_cache = float(np.asarray(mm.memmap_npz(cache, "Y")[i])[meta["drugs"].index(drug)])

    hooks = {"tok_proj": net.tok_proj, "pos_proj": net.pos_proj,
             "null_proj": net.null_proj, "locus_emb": net.locus_emb,
             "null_emb": net.null_emb, "tok_norm": net.tok_norm,
             "pool": net.pool_attn, "norm": net.norm, "fc1": net.fc1, "out": net.fc_out}
    hooks.update({f"enc{k}": l for k, l in enumerate(net.encoders[0].layers)})
    hooks.update({f"fus{k}": l for k, l in enumerate(net.fusion.layers)})
    if net.summ_norm is not None:
        hooks["summ"] = net.summ_norm
    with mm.Capture(hooks) as cap, torch.no_grad():
        y = net(**xb)                                    # (1, 1) logit

    df = pd.read_csv(pred, dtype={"New_ID": str}).set_index("New_ID")
    assert isolate in df.index, f"{isolate} is not a test isolate of {pred}"
    p_saved, y_saved = float(df.loc[isolate, f"P_S_{drug}"]), float(df.loc[isolate, f"y_{drug}"])
    assert y_saved == y_cache, f"CSV label {y_saved} is not the cache's {y_cache}"
    return {"net": net, "ck": ck, "cap": cap, "xb": xb, "y": y, "meta": meta,
            "run": run, "drug": drug, "isolate": isolate, "ckpt": ckpt, "pred": pred,
            "cache": cache, "p_saved": p_saved, "label": y_saved}


# ============================================================== [3] steps
def steps(tr):
    """Every single operation as its own matrix, each decomposition asserted
    against the hooked value of the real pass."""
    net, cap, xb, a = tr["net"], tr["cap"], tr["xb"], mm.Audit(atol=ATOL)
    L, d = len(net.loci), net.fc1.in_features
    e = {}
    with torch.no_grad():
        x, coord, valid = net.tokens(xb["feat"], xb["coord"], xb["valid"], xb["site_pos"])
        li = torch.arange(L)
        n_occ = xb["n_occ"].to(x.dtype)
        stats = torch.stack([torch.log1p(n_occ), n_occ / net.kept], -1)       # (1, L, 2)
        sin = _sinusoid(coord, net.pos_dims)
        content, pos = net.tok_proj(x), net.pos_proj(sin)
        a.close(content, cap["tok_proj"], "content term == hooked tok_proj")
        a.close(pos, cap["pos_proj"], "position term == hooked pos_proj")
        a.close(net.null_proj(stats), cap["null_proj"], "[NULL] count term == hooked null_proj")
        locus = cap["locus_emb"].view(1, L, 1, d).expand_as(content)
        nemb, nstat = torch.zeros_like(content), torch.zeros_like(content)
        nemb[:, :, 0] = cap["null_emb"].view(1, L, d)
        nstat[:, :, 0] = cap["null_proj"]
        total = content + pos + locus + nemb + nstat
        if net.film_scale is not None:
            scaled = total * (1.0 + net.film_scale.view(1, L, 1, d))
            shifted = scaled + net.film_shift.view(1, L, 1, d)
        else:
            scaled = shifted = total
        a.close(net.tok_norm(shifted), cap["tok_norm"],
                "LayerNorm((sum of five terms) x (1 + scale) + shift) == hooked tok_norm")
        h0 = cap["tok_norm"] * valid.unsqueeze(-1)
        enc = [cap[f"enc{k}"].reshape(1, L, -1, d) for k in range(len(net.encoders[0].layers))]
        zraw = enc[-1][0, :, 0]                                              # (L, d)
        if net.summ_norm is not None:
            sn = net.summ_norm
            zstd = (zraw - sn.running_mean[li]) / torch.sqrt(sn.running_var[li] + sn.eps)
            z = zstd * sn.weight[li] + sn.bias[li]
            a.close(z, cap["summ"][0], "standardise, then per-locus weight and bias == hooked summ_norm")
        else:
            zstd = z = zraw
        a.close(net.encode_loci(**xb), z[None], "locus vectors == net.encode_loci")
        fus = [cap[f"fus{k}"][0] for k in range(len(net.fusion.layers))]
        fused = fus[-1][None] if fus else z[None]
        q = net.drug_queries[None]                                           # (1, 1, d)
        pooled, attn = net.pool_attn(q, fused, fused, need_weights=True,
                                     average_attn_weights=False)
        a.close(pooled, cap["pool"], "per-head attention pass == hooked pool_attn")
        hidden = F.relu(cap["fc1"])
        a.close(net.fc_out(F.relu(net.fc1(net.norm(pooled)))).squeeze(-1), tr["y"],
                "traced logit == model(sample)")
        p = torch.sigmoid(tr["y"])
        a.close(p.reshape(1), np.array([tr["p_saved"]], np.float32),
                "sigmoid(logit) == the run's saved test prediction")

    xn, vn, cn = mm.to_np(x[0]), mm.to_np(valid[0]), mm.to_np(coord[0])
    rows = _token_rows(xn, vn, cn, net.loci, tr["meta"]["locus_kind"])
    ri, si = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    tok = lambda t: mm.to_np(t.reshape(L, -1, t.shape[-1]))[ri, si]          # noqa: E731
    e.update(rows=[r[2] for r in rows], groups=list(ri),
             x=tok(x), stats=mm.to_np(stats[0]), content=tok(content), pos=tok(pos),
             locus=tok(locus), nemb=tok(nemb), nstat=tok(nstat), total=tok(total),
             scaled=tok(scaled), shifted=tok(shifted), h0=tok(h0),
             enc=[tok(v) for v in enc], zraw=mm.to_np(zraw), zstd=mm.to_np(zstd),
             z=mm.to_np(z), fus=[mm.to_np(v) for v in fus], q=mm.to_np(q[0]),
             attn=mm.to_np(attn[0, :, 0]), pooled=mm.to_np(pooled[0]),
             normed=mm.to_np(cap["norm"][0]), hidden=mm.to_np(hidden[0]),
             logit=mm.to_np(tr["y"]).reshape(1, 1), p=mm.to_np(p).reshape(1, 1),
             film=None if net.film_scale is None else
             (mm.to_np(net.film_scale), mm.to_np(net.film_shift)))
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
    net = tr["net"]
    loci, drug, tok, grp = list(net.loci), tr["drug"], e["rows"], e["groups"]
    d, C, L = e["h0"].shape[1], e["x"].shape[1], len(net.loci)
    chan = channel_names(net.dist_drugs, net.prox_mode)
    n_var = len(tok) - L
    pheno = "resistant" if tr["label"] == 0 else "susceptible"
    m = mm.Map(WIDTH, f"LocusFusion ({tr['run']}, {drug}), isolate {tr['isolate']}: "
                      f"every matrix of one forward pass",
               f"{L} loci  |  {n_var} variant tokens  |  {C} channels  |  width {d}  |  "
               f"phenotype {pheno}  |  P(susceptible) {float(e['p'][0, 0]):.3f}  |  "
               f"fold {tr['ck'].get('fold')} checkpoint, held-out lineage-2 test isolate")
    LW, SW, RH = 2.9, 13.0, 0.13
    A = m.lane("locusfusion", x=0.6, width=WIDTH - 1.2, hue=GENO, label_w=LW,
               arrow_label="a model step")
    XS = LW + SW + 3.2                    # left edge of a side panel, lane-relative
    ident = mm.diverging(IDENT)
    w5 = (A.inner_w - 0.95 * 4) / 5       # the width `row` gives each of five panels

    # ---- 1 ------------------------------------------------------------------
    A.section("Token input", rate="once per isolate")
    _beside(A,
            lambda: A.matrix("x", e["x"], "tokens x channels", rows=tok, cols=chan,
                             groups=grp, lim=1.0, w=SW, row_h=RH, rot=90, src=None),
            lambda: A.matrix("stats", e["stats"], "[NULL] counts per locus", rows=loci,
                             cols=["log1p(changed columns)", "occupied fraction"],
                             values="{:.3f}", kind="positive", x=LW + 4 * (w5 + 0.95),
                             w=w5, row_h=0.15, src=None, cmap=mm.sequential(IDENT)))

    # ---- 2 ------------------------------------------------------------------
    A.section("Token build", rate="once per isolate")
    Lt = _lim(e["content"], e["pos"], e["locus"], e["nemb"], e["nstat"])
    A.row([dict(key="content", M=e["content"], title="content term", src="x",
                op=f"Linear {C} to {d} on each token's channel row"),
           dict(key="pos", M=e["pos"], title="position term",
                pill=f"codons from the start codon, as {net.pos_dims} sinusoids",
                op=f"Linear {net.pos_dims} to {d}"),
           dict(key="locus", M=e["locus"], title="locus term", cmap=ident,
                pill="the token's locus", op="one learned vector per locus"),
           dict(key="nemb", M=e["nemb"], title="[NULL] term", cmap=ident,
                pill="the locus, on its [NULL] row",
                op="a second learned vector per locus"),
           dict(key="nstat", M=e["nstat"], title="[NULL] count term", src="stats",
                cmap=ident, op=f"Linear 2 to {d}, onto the [NULL] row")],
          rows=tok, lim=Lt, row_h=RH, groups=grp)
    A.fan_in("total", e["total"], "the five terms added",
             ["content", "pos", "locus", "nemb", "nstat"], op="add the five matrices",
             rows=tok, groups=grp, w=SW, row_h=RH)
    last = "total"
    if e["film"] is not None:
        Lf = _lim(*e["film"])
        for key, M, par, title, op, feed in (
                ("scaled", e["scaled"], e["film"][0], "tokens x (1 + scale)",
                 "multiply each token row by 1 + its locus's scale row",
                 "the scale row of the token's locus"),
                ("shifted", e["shifted"], e["film"][1], "tokens + shift",
                 "add its locus's shift row", "the shift row of the token's locus")):
            A.pill(f"{key}:id", "the token's locus", x=XS + 3.0, w=3.0)
            A.matrix(f"{key}:par", par, f"locus adapter {key[:5]}", rows=loci, x=XS,
                     w=9.0, row_h=0.1, lim=Lf, cmap=ident, src=f"{key}:id",
                     op="one learned vector per locus")
            A.matrix(key, M, title, rows=tok, groups=grp, w=SW, row_h=RH, src=last, op=op)
            m.feed(f"{key}:par", key, feed, into="right")
            last = key
    Lr = _lim(e["h0"], *e["enc"])
    A.matrix("h0", e["h0"], "tokens entering the within-locus encoder", rows=tok,
             groups=grp, w=SW, row_h=RH, lim=Lr, src=last,
             op=f"LayerNorm over the {d} dimensions")

    # ---- 3 ------------------------------------------------------------------
    A.section("Within-locus encoder", rate=f"once per locus ({L} runs, shared weights)")
    for k, M in enumerate(e["enc"]):
        A.matrix(f"enc{k}", M, f"after within-locus layer {k + 1}", rows=tok, groups=grp,
                 w=SW, row_h=RH, lim=Lr,
                 op=f"transformer layer {k + 1}: each token attends to the tokens of "
                    f"its own locus, then a feed-forward step")

    # ---- 4 ------------------------------------------------------------------
    A.section("Locus vectors", rate="once per isolate")
    A.matrix("zraw", e["zraw"], "the [NULL] row of each locus", rows=loci, w=SW,
             lim=Lr, op="take each locus's [NULL] row")
    Lz = _lim(e["zstd"], e["z"], *e["fus"])
    last = "zraw"
    if net.summ_norm is not None:
        A.matrix("zstd", e["zstd"], "standardised locus rows", rows=loci, w=SW, lim=Lz,
                 op="standardise each row with its locus's running mean and variance")
        A.matrix("z", e["z"], "z, the locus vectors", rows=loci, w=SW, lim=Lz,
                 op="scale and shift each row with its locus's learned weight and bias")
        last = "z"
        A.check("cos_z", e["cos_z"], "cosine between locus rows of z", of="z",
                op="cosine of every pair of rows", kind="cosine", rows=loci, cols=loci)

    # ---- 5 ------------------------------------------------------------------
    A.section("Across-locus encoder", rate="once per isolate")
    for k, M in enumerate(e["fus"]):
        A.matrix(f"fus{k}", M, f"after across-locus layer {k + 1}", rows=loci, w=SW,
                 lim=Lz, src=last,
                 op=f"transformer layer {k + 1}: every locus attends to every locus, "
                    f"then a feed-forward step")
        last = f"fus{k}"
    if e["fus"]:
        A.check("cos_f", e["cos_f"], "cosine between fused locus rows", of=last,
                op="cosine of every pair of rows", kind="cosine", rows=loci, cols=loci)

    # ---- 6 ------------------------------------------------------------------
    A.section("Readout", rate=f"once per drug (this model has one, {drug})")
    H = e["attn"].shape[0]
    A.pill("q:id", "the drug", x=XS + 3.0, w=3.0)
    A.matrix("q", e["q"], "the drug query", rows=[drug], x=XS, w=9.0, h=0.3,
             cmap=ident, src="q:id", op="one learned vector per drug")
    A.matrix("attn", e["attn"], "readout attention over the loci",
             rows=[f"head {k + 1}" for k in range(H)], cols=loci, kind="unit",
             values="{:.2f}", w=SW, row_h=0.3, src=last,
             op=f"dot product of the projected query with each projected locus row, "
                f"softmax over the loci ({H} heads)")
    m.feed("q", "attn", "the query row", into="right")
    Lp = _lim(e["pooled"])
    A.matrix("pooled", e["pooled"], "pooled vector", rows=[drug], w=SW, h=0.3, lim=Lp,
             op="each head's attention-weighted sum of the locus rows, through the "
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
    ap.add_argument("--drug", default=DRUG)
    ap.add_argument("--isolate", default=ISOLATE)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    mm.apply_style()
    tr = trace(a.run, a.drug.upper(), a.isolate)
    e = steps(tr)
    m = build(tr, e)
    fig = m.finish()
    f = m.facts()
    stem = f"lf_matrix_map_{a.run}_{a.drug.upper()}"
    print(f"{stem}: isolate {a.isolate}, checkpoint {tr['ckpt']}, cache {tr['cache'].name}")
    print(f"  {f['n_panels']} matrices; logit {float(e['logit'][0, 0]):+.4f}, "
          f"P(S) {float(e['p'][0, 0]):.4f}, saved {tr['p_saved']:.4f}, "
          f"label {'R' if tr['label'] == 0 else 'S'}")
    for k, p in f["panels"].items():
        print(f"    {k:<12s} {str(tuple(p['shape'])):>10s}  {p['title']}")
    print("  token rows:")
    for r in e["rows"]:
        print(f"    {r}")
    print("  assertions, max |delta| against the real pass:")
    e["audit"].report()
    mm.save_poster(fig, stem, a.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
