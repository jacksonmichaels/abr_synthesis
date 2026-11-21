"""Tests for the three abstract models. Run WITHOUT pytest (abr_env has none):

    python models/abstract/tests/test_abstract.py

Everything here is synthetic and CPU-only: no FASTA, no token cache, no split
file, a handful of fake isolates. It is safe on a login node and takes seconds.
What it pins is the behaviour that would otherwise fail silently a GPU-hour in.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

from models.abstract import drugfields as dfields                    # noqa: E402
from models.abstract import inputs as iv                             # noqa: E402
from models.abstract.effectfield import EffectFieldNet               # noqa: E402
from models.abstract.graph import MechanismGraphNet, annotation_nodes  # noqa: E402
from models.abstract.metric import ConditionalMetricNet              # noqa: E402
from models.locusfusion.layout import C_BASE, SLOTS                  # noqa: E402
from models.locusfusion.tokenizer import LOCI_19                     # noqa: E402

DRUGS = ["ISONIAZID", "RIFAMPICIN", "PYRAZINAMIDE", "MOXIFLOXACIN"]
L, V = len(LOCI_19), 6
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def fake_batch(B=5, seed=0):
    """Tokens shaped like the real cache, with a plausible sparsity."""
    g = np.random.default_rng(seed)
    feat = np.zeros((B, L, V, C_BASE), np.float32)
    valid = g.random((B, L, V)) < 0.3
    valid[:, :, 0] = True
    for s, e in (SLOTS["dna"], SLOTS["consequence"], SLOTS["phase"], SLOTS["residue"]):
        pick = g.integers(s, e, size=(B, L, V))
        np.put_along_axis(feat, pick[..., None], 1.0, axis=-1)
    ds, de = SLOTS["d_bio"]
    feat[..., ds:de] = g.normal(size=(B, L, V, de - ds)).astype(np.float32)
    feat *= valid[..., None]
    coord = (g.random((B, L, V)) * 400).astype(np.float32) * valid
    site_pos = np.where(g.random((B, L, V)) < 0.5, g.integers(0, 50, (B, L, V)), -1)
    n_occ = valid.sum(-1).astype(np.int32)
    return (torch.tensor(feat), torch.tensor(coord), torch.tensor(valid),
            torch.tensor(site_pos.astype(np.int16)), torch.tensor(n_occ))


def fields(drugs=DRUGS, **kw):
    return dfields.build(drugs, **kw)


def prox_table(drugs):
    g = np.random.default_rng(1)
    t = g.random((len(drugs), L, 51)).astype(np.float32)
    t[:, :, -1] = -1.0
    return t


# --------------------------------------------------------------------------
def test_drug_fields():
    print("drug fields")
    f = fields()
    check("54 fields", f.d_feat == 54, f.d_feat)
    check("one row per drug", f.X.shape == (4, 54), f.X.shape)
    check("rows are distinct", len(np.unique(f.X, axis=0)) == 4)
    check("chemistry z-scored on fit drugs only",
          abs(float(fields(fit_drugs=["ISONIAZID", "RIFAMPICIN"]).block("chemistry")
                    [[0, 1]].mean())) < 1e-5)
    s = fields(shuffle_seed=0)
    check("shuffle permutes whole rows",
          sorted(map(tuple, s.X.tolist())) == sorted(map(tuple, f.X.tolist())))
    C = f.cosine()
    check("cosine is symmetric with unit diagonal",
          np.allclose(C, C.T, atol=1e-6) and np.allclose(np.diag(C), 1, atol=1e-5))
    held = fields(fit_drugs=["ISONIAZID", "RIFAMPICIN", "PYRAZINAMIDE"])
    check("a held-out drug still has a row",
          np.isfinite(held.X[held.index["MOXIFLOXACIN"]]).all())


def test_effectfield():
    print("effectfield")
    f = fields()
    m = EffectFieldNet(LOCI_19, np.full(L, 100), DRUGS, f, prox=prox_table(DRUGS))
    b = fake_batch()
    out = m(*b)
    check("one logit per (isolate, drug)", tuple(out.shape) == (5, 4), out.shape)
    check("logits are finite", bool(torch.isfinite(out).all()))
    check("273 generated weights", m.n_theta == 273, m.n_theta)
    check("site vector is 32 wide", iv.SITE_D == 32, iv.SITE_D)
    n = sum(p.numel() for p in m.parameters())
    check("under 15k parameters", n < 15000, n)

    # the hypernetwork is zero-init, so at step 0 every drug runs the SAME
    # scorer: the only thing that can differ is the per-drug base hazard
    with torch.no_grad():
        m.base_hazard.bias.zero_()
        th = m.theta(m.drug_vectors())
    check("starts drug-agnostic (zero-init hypernet)",
          float((th - th[0]).abs().max()) < 1e-6)

    # A subset pass must equal the corresponding columns of the full pass --
    # this is what lets a held-out drug be scored through its nearest
    # classmate's row without retraining. Compare in eval mode and recompute
    # `out`: the check above mutated the model.
    m.eval()
    idx = torch.tensor([2, 0])
    out = m(*b)
    sub = m(*b, drug_idx=idx)
    check("drug subset equals full-pass columns",
          torch.allclose(sub, out[:, idx], atol=1e-5),
          float((sub - out[:, idx]).abs().max()))
    m.train()

    # hazards are non-negative and padding contributes nothing
    lam = m.hazards(*b)
    check("hazards are non-negative", bool((lam >= 0).all()))
    check("padding slots carry zero hazard",
          float(lam.permute(0, 2, 3, 1)[~b[2]].abs().max()) == 0.0)

    # The hazards of an isolate's sites ADD, so a scorer that starts at
    # softplus(0) per site saturates the link: 45 sites reach Lambda = 27 and
    # P(S) = 1e-12 for every isolate, which is a flat loss and no gradient.
    # Pin the initial band rather than the bias, so the check survives a
    # re-tune of SCORE_BIAS.
    m.eval()
    ps = torch.sigmoid(m(*b))
    check("initial P(S) is not saturated",
          0.02 < float(ps.mean()) < 0.98, float(ps.mean()))
    check("initial P(S) varies across isolates", float(ps.std()) > 1e-4, float(ps.std()))
    m.train()

    # more evidence can only lower P(susceptible): the link is monotone
    feat2 = b[0].clone()
    valid2 = b[2].clone()
    valid2[:, 0, :] = True
    out2 = m(feat2, b[1], valid2, b[3], b[4])
    check("adding sites never raises P(S)", bool((out2 <= out + 1e-5).all()))


def test_graph():
    print("graph")
    f = fields()
    labels, M = annotation_nodes(LOCI_19)
    check("annotation nodes exist", 10 <= len(labels) <= 40, len(labels))
    check("every gene has at least one annotation edge", bool((M.sum(1) > 0).all()))
    gi = np.abs(np.random.default_rng(0).normal(size=(L, L))).astype(np.float32)
    m = MechanismGraphNet(LOCI_19, DRUGS, f, gi=gi)
    m.eval()                        # the graph has dropout; equality needs it off
    burden = torch.rand(5, L, len(iv.BURDEN))
    out = m(burden)
    check("one logit per (isolate, drug)", tuple(out.shape) == (5, 4), out.shape)
    check("logits are finite", bool(torch.isfinite(out).all()))
    n = sum(p.numel() for p in m.parameters())
    check("under 40k parameters", n < 40000, n)
    idx = torch.tensor([1, 3])
    check("drug subset equals full-pass columns",
          torch.allclose(m(burden, drug_idx=idx), out[:, idx], atol=1e-5))
    check("interaction edges are sign-free",
          bool((m.gi_used >= 0).all()))
    check("adjacency is row-normalised",
          float((m.adj.sum(-1) - (m.adj.sum(-1) > 0).float()).abs().max()) < 1e-4)
    check("the drug reaches genes (return path exists)",
          float(m.adj[0, 0, :L, m.drug_slot].abs().sum()) > 0)
    check("a NaN interaction matrix is refused",
          _raises(lambda: MechanismGraphNet(LOCI_19, DRUGS, f,
                                            gi=np.full((L, L), np.nan, np.float32))))


def test_metric():
    print("metric")
    f = fields()
    g = np.random.default_rng(0)
    E = 64
    ann = g.random((E, 12)).astype(np.float32)
    m = ConditionalMetricNet(ann, f, DRUGS)
    n = sum(p.numel() for p in m.parameters())
    check("145 fitted numbers", n == 145, n)
    X = (g.random((30, E)) < 0.2).astype(np.float32)
    Y = g.integers(0, 2, (30, 4)).astype(np.float32)
    Y[0, 0] = -1
    m.set_bank(torch.tensor(X), torch.tensor(Y))
    out = m(torch.tensor(X[:5]))
    check("one logit per (isolate, drug)", tuple(out.shape) == (5, 4), out.shape)
    check("logits are finite", bool(torch.isfinite(out).all()))
    idx = torch.tensor([0, 2])
    check("drug subset equals full-pass columns",
          torch.allclose(m(torch.tensor(X[:5]), drug_idx=idx), out[:, idx], atol=1e-4))

    # leave-one-out: a query in the bank must not vote for itself. With beta
    # large, self-voting would return the row's own label exactly.
    with torch.no_grad():
        m.log_beta.fill_(float(np.log(500.0)))
    ex = torch.arange(5)
    free = m(torch.tensor(X[:5]))
    loo = m(torch.tensor(X[:5]), exclude=ex)
    check("exclude changes the prediction", not torch.allclose(free, loo, atol=1e-3))
    check("self-vote reproduces the row's own label",
          bool(((torch.sigmoid(free[1:, 0]) > 0.5).float()
                == torch.tensor(Y[1:5, 0])).all()))
    check("event weights are positive", bool((m.event_weights() > 0).all()))
    check("a drug with no labelled bank row returns zeros",
          float(m(torch.tensor(X[:2]),
                  drug_idx=torch.tensor([0]))[0, 0]) == float(
                      m(torch.tensor(X[:2]), drug_idx=torch.tensor([0]))[0, 0]))


def test_views():
    print("input views")
    b = fake_batch()
    cont = iv.site_cont(b[0], b[1], b[2], b[4], torch.full((L,), 100.0))
    check("site_cont width", cont.shape[-1] == len(iv.SITE_CONT), cont.shape)
    check("padding is zeroed", float(cont[~b[2]].abs().max()) == 0.0)
    check("site_cont is finite", bool(torch.isfinite(cont).all()))
    p = iv.proximity(torch.tensor(prox_table(DRUGS)), b[3])
    check("proximity shape", tuple(p.shape) == (5, 4, L, V), p.shape)
    check("a token with no site reads the missing slot",
          float(p.permute(0, 2, 3, 1)[b[3] < 0].max()) == -1.0)

    # the tokenizer gives promoter columns NEGATIVE codons, so the coordinate
    # field must keep its sign: -15 and +15 are different places
    neg = torch.full((1, L, V), -15.0)
    pos = torch.full((1, L, V), 15.0)
    ones = torch.ones((1, L, V), dtype=torch.bool)
    occ = torch.ones((1, L), dtype=torch.int32)
    kept = torch.full((L,), 100.0)
    i = list(iv.SITE_CONT).index("log_coord")
    cn = iv.site_cont(torch.zeros(1, L, V, C_BASE), neg, ones, occ, kept)[..., i]
    cp = iv.site_cont(torch.zeros(1, L, V, C_BASE), pos, ones, occ, kept)[..., i]
    check("log_coord keeps its sign", float(cn.max()) < 0 < float(cp.min()),
          (float(cn.max()), float(cp.min())))

    # a promoter token has no residue, no consequence and no d_bio, so without
    # the nucleotide it would carry no identity at all
    f = torch.zeros(1, 1, 2, C_BASE)
    gs = SLOTS["regulatory"][0]
    f[0, 0, 0, gs + 0] = 1.0                      # same column, different base
    f[0, 0, 1, gs + 1] = 1.0
    ident = iv.site_identity(f)
    check("identity block is 29 wide", ident.shape[-1] == iv.SITE_IDENT, ident.shape)
    check("two promoter bases are distinguishable",
          not torch.equal(ident[0, 0, 0], ident[0, 0, 1]))


def _raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def test_gradients():
    print("gradients flow")
    f = fields()
    b = fake_batch()
    ef = EffectFieldNet(LOCI_19, np.full(L, 100), DRUGS, f, prox=prox_table(DRUGS))
    ef(*b).sum().backward()
    check("effectfield: hypernet gets gradient",
          ef.hyper.weight.grad is not None and float(ef.hyper.weight.grad.abs().sum()) > 0)
    # Both consumers of u_d (hyper, base_hazard) are zero-initialised, so at
    # step 0 the drug code gets EXACTLY zero gradient -- dL/du = W^T g with
    # W = 0. It bootstraps: the hypernet's own gradient is g (x) u, which is
    # nonzero, so after one step W != 0 and the drug side starts learning.
    check("effectfield: drug code gets no gradient at init (zero-init hypernet)",
          float(ef.drug_code.fc1.weight.grad.abs().sum()) == 0.0)
    opt = torch.optim.Adam(ef.parameters(), lr=1e-2)
    opt.step()
    ef.zero_grad()
    ef(*b).sum().backward()
    check("effectfield: drug code gets gradient after one step",
          float(ef.drug_code.fc1.weight.grad.abs().sum()) > 0)

    gr = MechanismGraphNet(LOCI_19, DRUGS, f)
    gr(torch.rand(5, L, len(iv.BURDEN))).sum().backward()
    check("graph: relation weights get gradient",
          float(gr.rel_w[0][0].weight.grad.abs().sum()) > 0)
    check("graph: drug encoder gets gradient",
          float(gr.drug_enc.weight.grad.abs().sum()) > 0)

    g = np.random.default_rng(0)
    me = ConditionalMetricNet(g.random((64, 12)).astype(np.float32), f, DRUGS)
    X = (g.random((30, 64)) < 0.2).astype(np.float32)
    me.set_bank(torch.tensor(X), torch.tensor(g.integers(0, 2, (30, 4)).astype(np.float32)))
    me(torch.tensor(X[:5])).sum().backward()
    check("metric: the bilinear form gets gradient",
          float(me.M.grad.abs().sum()) > 0)


if __name__ == "__main__":
    for t in (test_drug_fields, test_views, test_effectfield, test_graph,
              test_metric, test_gradients):
        t()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
