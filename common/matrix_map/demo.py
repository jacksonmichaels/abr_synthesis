"""A complete matrix map of a toy model: the library's self-test and the
template for a real one.

    python -m common.matrix_map.demo --out /some/scratch/dir      # seconds, CPU

This is NOT a figure of anything. The toy has seeded random weights and a
seeded random input, which a real map must never have (trained checkpoint, real
held-out sample). It exists so that every piece of the pipeline -- capture,
audit, flow layout, save, crops -- runs end to end in seconds, and so that a new
model's `fig_map.py` can start as a copy of this file with the four marked
blocks replaced:

    [1] CONFIG   which run, which checkpoint, which sample
    [2] trace    load them, run the model once, capture every tensor
    [3] steps    break modules into single operations, each asserted
    [4] draw     declare lanes, sections, matrices and the operation of each

`main`, `facts` and the save are the same for every model.
"""
import argparse
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import matrix_map as mm

# ============================================================== [1] CONFIG
#: a real map names the run, its checkpoint, its saved predictions and one
#: held-out sample here, and reads everything else from them
STEM = "demo_matrix_map"
RUN = "toy (seeded random weights)"
SAMPLE = "seeded random input"
WIDTH = 46.0
ATOL = 1e-5
HUE_A, HUE_B = "#b26235", "#c57fa6"      # one hue per side of the model


class Toy(nn.Module):
    """Tokens -> transformer -> one vector; conditions FiLM it; one logit each."""

    def __init__(self, C=10, T=12, d=32, Fc=6):
        super().__init__()
        self.tok_proj = nn.Linear(C, d)
        self.pos_emb = nn.Embedding(T, d)
        self.norm_in = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.cond_proj = nn.Linear(Fc, d)
        self.film = nn.Linear(d, 2 * d)
        self.fc1 = nn.Linear(d, 16)
        self.out = nn.Linear(16, 1)

    def forward(self, x, cond):                       # x (B, T, C), cond (K, Fc)
        pos = torch.arange(x.shape[1])
        h = self.norm_in(self.tok_proj(x) + self.pos_emb(pos))
        z = self.encoder(h).mean(1)                   # (B, d)
        g, b = self.film(self.cond_proj(cond)).chunk(2, -1)
        zf = z[:, None] * (1 + g) + b                 # (B, K, d)
        return self.out(F.relu(self.fc1(zf))).squeeze(-1)


# ============================================================== [2] trace
def trace():
    """The model, one sample, and every tensor a module hands on, by hook.

    A real `trace` loads the checkpoint exactly as training saved it, reads one
    held-out sample (`mm.npz_row` reads it without loading the cache), and ends
    with two assertions: the traced output equals `model(sample)`, and it
    reproduces the run's own saved prediction for that sample.
    """
    torch.manual_seed(0)
    net = Toy().eval()
    x = torch.randn(1, 12, 10).round(decimals=1)
    cond = torch.randn(4, 6).round(decimals=1)
    hooks = {"norm_in": net.norm_in, "enc0": net.encoder.layers[0],
             "enc1": net.encoder.layers[1], "u": net.cond_proj, "film": net.film,
             "fc1": net.fc1, "logit": net.out}
    with mm.Capture(hooks) as cap, torch.no_grad():
        y = net(x, cond)
    return {"net": net, "x": x, "cond": cond, "y": y, "cap": cap,
            "tokens": [f"token {k + 1}" for k in range(12)],
            "channels": [f"channel {k + 1}" for k in range(10)],
            "conds": [f"condition {chr(65 + k)}" for k in range(4)],
            "fields": [f"field {k + 1}" for k in range(6)]}


# ============================================================== [3] steps
def steps(tr):
    """Every single operation as its own matrix, each one asserted.

    A hook gives a module's output. Where a module does more than one thing,
    recompute the parts from the module's OWN layers and assert they reproduce
    the hooked value; never re-implement the model from memory.
    """
    net, cap, a = tr["net"], tr["cap"], mm.Audit(atol=ATOL)
    e = {}
    with torch.no_grad():
        content = net.tok_proj(tr["x"])[0]
        pos = net.pos_emb(torch.arange(12))
        a.close(net.norm_in(content + pos), cap["norm_in"][0],
                "LayerNorm(content + position)")
        z = cap["enc1"][0].mean(0, keepdim=True)
        g, b = cap["film"].chunk(2, -1)
        scaled = z * (1 + g)
        zf = scaled + b
        hidden = F.relu(net.fc1(zf))
        a.close(net.fc1(zf), cap["fc1"][0], "z x (1 + gamma) + beta, through fc1")
        a.close(net.out(hidden).squeeze(-1), tr["y"][0], "traced logits == model(x)")
        hn = F.normalize(cap["enc1"][0], dim=-1)
    e.update(x=tr["x"][0], content=content, pos=pos, summed=content + pos,
             h0=cap["norm_in"][0], enc0=cap["enc0"][0], enc1=cap["enc1"][0],
             cos=hn @ hn.T, z=z, cond=tr["cond"], u=cap["u"], gamma=1 + g, beta=b,
             scaled=scaled, zf=zf, hidden=hidden, logit=tr["y"][0][:, None],
             p=torch.sigmoid(tr["y"][0])[:, None])
    e = {k: mm.to_np(v) for k, v in e.items()}
    e["audit"] = a
    return e


# ============================================================== [4] draw
def build(tr, e):
    """The map, declared in forward order. Returns the `Map` (not yet finished)."""
    tok, cond = tr["tokens"], tr["conds"]
    d = e["h0"].shape[1]
    m = mm.Map(WIDTH, f"Toy model ({RUN}), {SAMPLE}: every matrix of one forward pass",
               f"{len(tok)} tokens  |  {len(cond)} conditions  |  width {d}  |  "
               f"each arrow is one operation")

    # ---- lane A: the token stream, once per sample ---------------------------
    A = m.lane("tokens", x=0.6, width=22.2, hue=HUE_A,
               arrow_label="a model step on the token side")
    A.section("Token input", rate="once per sample")
    A.matrix("x", e["x"], "tokens x channels", rows=tok, cols=tr["channels"],
             values="{:.1f}", row_h=0.2)
    A.section("Token build", rate="once per sample")
    A.row([dict(key="content", M=e["content"], title="content term",
                op=f"Linear {e['x'].shape[1]} to {d} on each token's channel row"),
           dict(key="pos", M=e["pos"], title="position term",
                pill="each token's position in the sequence",
                op="one learned vector per position")],
          src="x", rows=tok)
    A.fan_in("summed", e["summed"], "the two terms added", ["content", "pos"],
             op="add the two matrices", rows=tok)
    Lr = mm.lim(e["h0"], e["enc0"], e["enc1"])      # one scale for the stream
    A.matrix("h0", e["h0"], "tokens entering the transformer", rows=tok, lim=Lr,
             op=f"LayerNorm over the {d} dimensions")
    A.section("Encoder", rate="once per sample")
    A.matrix("enc0", e["enc0"], "after layer 1", rows=tok, lim=Lr, src="h0",
             op="transformer layer 1: every token attends to every token, then a "
                "feed-forward step")
    A.matrix("enc1", e["enc1"], "after layer 2", rows=tok, lim=Lr, w=11.0,
             op="transformer layer 2: the same again")
    A.check("cos", e["cos"], "cosine between token rows", of="enc1",
            op="cosine of every pair of rows", kind="cosine", rows=tok, cols=tok)
    A.matrix("z", e["z"], "z, the sample vector", rows=["sample"], lim=Lr, w=11.0,
             src="enc1", op="average the token rows", h=0.3)

    # ---- lane B: the condition stream, once per condition --------------------
    B = m.lane("conditions", x=23.2, width=22.2, hue=HUE_B, arrow=HUE_B,
               arrow_label="a model step that uses the condition")
    B.section("Condition input", rate="once per condition; no sample involved")
    B.matrix("cond", e["cond"], "conditions x fields", rows=cond, cols=tr["fields"],
             values="{:+.1f}", row_h=0.3, w=8.0)
    B.section("Condition tower", rate="once per condition")
    B.matrix("u", e["u"], "u, the condition vector", rows=cond,
             op=f"Linear {e['cond'].shape[1]} to {d}")
    B.row([dict(key="gamma", M=e["gamma"] - 1.0, title="gamma, the FiLM scale minus 1",
                op=f"Linear {d} to {2 * d}: outputs 1 to {d}"),
           dict(key="beta", M=e["beta"], title="beta, the FiLM shift",
                op=f"the same Linear: outputs {d + 1} to {2 * d}")],
          src="u", rows=cond, row_h=0.3)

    # ---- lane J: after the join, once per (sample, condition) pair -----------
    J = m.lane("join", x=0.6, width=44.8, hue=HUE_B, arrow=HUE_B, below=[A, B],
               arrow_label="a model step that uses the condition")
    J.section("The join", rate="once per (sample, condition) pair")
    J.space(1.3)                                    # room for the two feeds
    Lj = mm.lim(e["scaled"], e["zf"])
    J.matrix("scaled", e["scaled"], "z x (1 + gamma)", rows=cond, lim=Lj, x=9.0,
             w=20.0, row_h=0.3)
    m.feed("z", "scaled", "the sample's row of z, the same for every condition",
           dst_frac=0.25)
    m.feed("gamma", "scaled", "multiply z, column by column, by each condition's "
           "row of 1 + gamma", dst_frac=0.75, color=HUE_B)
    J.matrix("zf", e["zf"], "z', the conditioned vector", rows=cond, lim=Lj, x=9.0,
             w=20.0, row_h=0.3, op="add each condition's row of beta")
    m.feed("beta", "zf", "each condition's row of beta", into="right", color=HUE_B)
    J.section("Readout", rate="once per (sample, condition) pair")
    J.matrix("hidden", e["hidden"], "hidden layer", rows=cond, kind="positive",
             x=9.0, w=20.0, row_h=0.3, src="zf",
             xlabel=f"hidden unit (1 to {e['hidden'].shape[1]})",
             op=f"Linear {d} to {e['hidden'].shape[1]}, then ReLU")
    J.matrix("logit", e["logit"], "logit", rows=cond, cols=["logit"], x=9.0, w=1.6,
             row_h=0.3, values="{:+.2f}", cbar=False,
             op=f"Linear {e['hidden'].shape[1]} to 1")
    J.matrix("p", e["p"], "probability", rows=cond, cols=["P"], x=9.0, w=1.6,
             row_h=0.3, kind="unit", values="{:.3f}", cbar=False, op="sigmoid")
    return m


# ==================================================== the same for every model
def facts(tr, e, m):
    """Every number the prose around the map may print."""
    return {"stem": STEM, "run": RUN, "sample": SAMPLE, **m.facts(),
            "assertions": dict(e["audit"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "matrix_map_demo"))
    a = ap.parse_args(argv)
    mm.apply_style()
    tr = trace()
    e = steps(tr)
    m = build(tr, e)
    fig = m.finish()
    f = facts(tr, e, m)
    print(f"{f['stem']}: {f['n_panels']} matrices, {len(f['steps'])} model steps, "
          f"{len(f['checks'])} checks")
    for n, title, rate in f["sections"]:
        print(f"  {n}  {title:<22s} {rate}")
    for k, p in f["panels"].items():
        print(f"    {k:<10s} {str(tuple(p['shape'])):>10s}  {p['title']}")
    print("  assertions, max |delta| against the real pass:")
    e["audit"].report()
    mm.save_poster(fig, STEM, a.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
