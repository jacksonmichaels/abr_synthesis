"""
DrugFusion unit tests. CPU-only and seconds long, so they are safe on a login
node:

    python -m pytest models/drugfusion/tests/test_drugfusion.py -q

They cover the three things that would silently invalidate a run: the feature
builder (held-out safety, the no-leak scaler, the shuffle control), the network
(a drug subset must score exactly as the full pass, and the frozen tower must
stay frozen), and a short training loop on synthetic tokens.
"""
import contextlib
import copy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

try:
    import pytest
except ModuleNotFoundError:
    # abr_env has no pytest, so the file also runs as a plain script:
    #   python models/drugfusion/tests/test_drugfusion.py
    # This shim covers only the two pytest features used below.
    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, t, v, tb):
            if t is None:
                raise AssertionError(f"{self.exc.__name__} not raised")
            return issubclass(t, self.exc)

    def _parametrize(names, values):
        def deco(fn):
            fn._params = (names, values)
            return fn
        return deco

    pytest = types.SimpleNamespace(raises=_Raises,
                                   mark=types.SimpleNamespace(parametrize=_parametrize))

from common import bigtb as tb                                           # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402
from models.drugfusion import representations as reps                    # noqa: E402
from models.drugfusion.network import ARMS, DrugFusionNet                # noqa: E402

from modalities.loader import LOCI_19                                    # noqa: E402

LOCI = [f"g{i}" for i in range(19)]
#: the A5 locus prior is built from REAL gene names (EC numbers, categories);
#: the network's own locus list is synthetic, and only its length matters here.
REAL_LOCI = list(LOCI_19)
KEPT = np.full(19, 100, np.int32)


def _batch(B=6, L=19, V=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    return dict(feat=torch.rand(B, L, V, 49, generator=g),
                coord=torch.rand(B, L, V, generator=g) * 100,
                valid=torch.rand(B, L, V, generator=g) > 0.4,
                site_pos=torch.randint(-1, 50, (B, L, V), generator=g),
                n_occ=torch.randint(0, 80, (B, L), generator=g))


@contextlib.contextmanager
def extra_drugs_enabled():
    """The 17-drug table, put back afterwards.

    `ft.enable_extra_drugs()` mutates module globals and has no inverse. Tests
    run in name order and every later one reads `ft.DRUGS` at call time, so
    leaving it on silently reshapes the drug axis for the rest of the file --
    which is what six tests of this file were failing on.
    """
    names = ("DRUGS", "CLASSES", "TARGET_LOCI", "DRUG_CLASS", "ACTIVATOR", "CHEM")
    keep = {k: copy.deepcopy(getattr(ft, k)) for k in names}
    try:
        yield ft.enable_extra_drugs()
    finally:
        for k, v in keep.items():
            cur = getattr(ft, k)
            if isinstance(cur, dict):
                cur.clear()
                cur.update(v)
            else:
                setattr(ft, k, v)


def _net(arm, drugs=None, repr_name=None, **kw):
    drugs = drugs or ft.DRUGS
    name = repr_name or ("onehot" if arm == "A0" else "vector")
    feats = reps.build(name, drugs)
    prox = np.random.RandomState(0).rand(len(drugs), 19, 51).astype(np.float32)
    if arm == "A5" and "target_mask" not in kw:
        # A5 cannot be built without its prior, and every arm-parametrised test
        # below runs over ARMS. Build it from the REAL gene names: the network's
        # own locus list here is synthetic and only its length matters.
        from models.drugfusion.target_mask import mask_bias
        kw["target_mask"] = mask_bias(list(drugs), REAL_LOCI)[0]
    torch.manual_seed(0)
    return DrugFusionNet(LOCI, KEPT, drugs, feats, arm=arm,
                         prox=prox, dist_drugs=drugs, **kw), feats


# ---- features --------------------------------------------------------------

def test_block_widths_and_total():
    f = ft.build()
    assert f.widths() == {"class": 8, "target_loci": 19, "activator": 4, "prodrug": 1,
                          "binding_site_loci": 19, "pathway": 7, "chemistry": 6}
    assert f.d_feat == 64


def test_every_drug_vector_is_distinct_with_chemistry():
    assert len({tuple(r) for r in ft.build().U}) == len(ft.DRUGS)
    # and that it is chemistry doing it: the two fluoroquinolones collide without
    assert len({tuple(r) for r in ft.build(blocks="no_chem").U}) == len(ft.DRUGS) - 1


def test_scaler_is_fit_on_training_drugs_only():
    """The held-out drug's chemistry must not move the z-scores of the rest."""
    trained = [d for d in ft.DRUGS if d != "MOXIFLOXACIN"]
    held = ft.build(ft.DRUGS, fit_drugs=trained)
    only = ft.build(trained)
    lo, hi = held.spans["chemistry"]
    for d in trained:
        np.testing.assert_allclose(held.vector(d)[lo:hi], only.vector(d)[lo:hi], atol=1e-6)
    mu, sd = held.scaler["chemistry"]
    X = ft.raw_blocks(trained)["chemistry"]
    np.testing.assert_allclose(mu, X.mean(0), atol=1e-5)


def test_moa_set_drops_the_structure_and_chemistry_blocks():
    f = ft.build(blocks="moa")
    assert f.blocks == ("class", "target_loci", "activator", "prodrug")
    assert f.d_feat == 32 and f.scaler == {}


def test_shuffle_control_gives_every_drug_another_drugs_vector():
    base, shuf = ft.build(), ft.build(shuffle_seed=0)
    assert not np.allclose(base.U, shuf.U)
    for i in range(len(base.drugs)):              # no drug keeps its own vector
        assert not np.allclose(base.U[i], shuf.U[i])
    assert sorted(map(tuple, base.U)) == sorted(map(tuple, shuf.U))


def test_onehot_has_no_row_for_an_unknown_drug():
    f = ft.onehot(["ISONIAZID", "RIFAMPICIN"])
    assert f.d_feat == 2
    with pytest.raises(KeyError):
        f.vector("MOXIFLOXACIN")


def test_nearest_trained_classmate_is_the_stage6_comparator():
    n = ft.build().nearest()
    assert n["MOXIFLOXACIN"][0] == "LEVOFLOXACIN"
    assert n["AMIKACIN"][0] == "KANAMYCIN" and n["AMIKACIN"][1] > 0.85
    assert n["ETHIONAMIDE"][0] == "ISONIAZID"


# ---- network ---------------------------------------------------------------

@pytest.mark.parametrize("arm", ARMS)
def test_subset_scores_exactly_as_the_full_pass(arm):
    """Held-out scoring and per-drug batching both rely on this."""
    m, _ = _net(arm)
    m.eval()
    x = _batch()
    idx = torch.tensor([7, 2, 0])
    with torch.no_grad():
        full, sub = m(**x), m(**x, drug_idx=idx)
    assert sub.shape == (x["feat"].shape[0], 3)
    torch.testing.assert_close(full[:, idx], sub, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_one_logit_per_pair_and_gradients_reach_the_drug_tower(arm):
    m, _ = _net(arm)
    out = m(**_batch())
    assert out.shape == (6, len(ft.DRUGS))
    out.sum().backward()
    g = [p.grad for p in m.drug_tower.parameters() if p.grad is not None]
    assert g and any(float(x.abs().sum()) > 0 for x in g)


def test_a3_and_a4_start_as_the_unconditioned_model():
    """FiLM and the attention bias are zero-initialised, so arm A3 and arm A4
    begin at arm A2's function. A difference at step 0 means an init changed."""
    xb = _batch()
    outs = {}
    for arm in ("A2", "A3", "A4"):
        m, _ = _net(arm)
        m.eval()
        with torch.no_grad():
            outs[arm] = m(**xb)
    torch.testing.assert_close(outs["A2"], outs["A3"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(outs["A2"], outs["A4"], rtol=1e-5, atol=1e-6)


def test_a4_bias_is_sign_free_in_the_gi_feature():
    """Both signs of a genetic interaction mean 'these genes interact', so the
    bias must depend on the magnitude only."""
    drugs = ft.DRUGS
    lf = np.random.RandomState(3).randn(len(drugs), 19).astype(np.float32)
    outs = []
    for sign in (1.0, -1.0):
        m, _ = _net("A4", locus_feat=sign * lf)
        with torch.no_grad():
            m.bias_gi.fill_(1.0)
            m.bias_scale.fill_(1.0)
            u = m.drug_vectors()
            outs.append(m._attn_bias(u, None, 2))
    torch.testing.assert_close(outs[0], outs[1])


def _a4_with_a_live_bias(seed=3, scale=0.7):
    """An A4 model whose bias is nonzero in every cell, as it is after the first
    optimiser step. At init `bias_scale` is 0, so the bias is identically zero
    and the stage-2 attn_mask is all zeros — which is why an init-time forward
    pass cannot see the bug below."""
    drugs = ft.DRUGS
    lf = np.random.RandomState(seed).randn(len(drugs), 19).astype(np.float32)
    m, _ = _net("A4", locus_feat=lf)
    with torch.no_grad():
        m.bias_gi.fill_(0.5)
        m.bias_scale.fill_(scale)
    return m


def test_a4_eval_pass_is_finite_and_equals_the_reference_attention_path():
    """The additive float bias must not be read as a boolean mask.

    torch's native TransformerEncoder fast path takes a BOOLEAN disallow mask
    and coerces a float one, so every nonzero cell of an additive bias becomes
    a masked-out locus: with the bias nonzero everywhere, every key of every
    row is dropped and the softmax returns NaN. The fast path is eligible only
    in eval mode with grad disabled, which is exactly `train.predict()` — so
    this is the all-NaN validation pass of jobs 1934122 and 1974804. Grad
    enabled keeps the reference path (the layer's parameters require grad), so
    the two must agree.
    """
    m = _a4_with_a_live_bias()
    m.eval()
    x = _batch()
    with torch.no_grad():                       # predict(): fast path eligible
        fast = m(**x)
    with torch.enable_grad():                   # reference path
        ref = m(**x).detach()
    assert torch.isfinite(fast).all(), "A4 eval logits are not finite"
    torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-6)


def test_a4_bias_changes_the_logits():
    """Guards the test above against passing because the bias is ignored."""
    x = _batch()
    m0, m1 = _a4_with_a_live_bias(scale=0.0), _a4_with_a_live_bias(scale=2.0)
    m0.eval(), m1.eval()
    with torch.no_grad():
        assert (m0(**x) - m1(**x)).abs().max() > 1e-4


def test_a4_is_finite_with_a_frozen_tower_in_training():
    """The same fast path is eligible during TRAINING when the tower is frozen:
    its layers are in eval mode and none of their parameters require grad."""
    m = _a4_with_a_live_bias()
    m.freeze_genotype_tower()
    m.train()
    out = m(**_batch())
    assert torch.isfinite(out).all(), "A4 frozen-tower training logits are not finite"


def test_frozen_tower_stays_frozen_and_in_eval_mode():
    m, _ = _net("A2")
    m.freeze_genotype_tower()
    m.train()
    assert not m.geno.training and m.drug_tower.training
    before = {k: v.clone() for k, v in m.geno.state_dict().items()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        loss = m(**_batch()).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert all(p.grad is None for p in m.geno.parameters())
    for k, v in m.geno.state_dict().items():      # including KeyedTokenNorm buffers
        torch.testing.assert_close(v, before[k])


def test_locusfusion_checkpoint_loads_into_the_tower():
    from models.locusfusion.network import LocusFusionNet
    drugs = ft.DRUGS
    prox = np.random.RandomState(0).rand(len(drugs), 19, 51).astype(np.float32)
    torch.manual_seed(0)
    lf = LocusFusionNet(LOCI, KEPT, drugs, prox=prox, dist_drugs=drugs)
    m, _ = _net("A2")
    missing, unexpected = m.load_genotype_tower(lf.state_dict())
    assert unexpected == []
    assert missing == ["drug_queries"]             # never read: the query comes from features
    for k, v in lf.state_dict().items():
        if k != "drug_queries":
            torch.testing.assert_close(m.geno.state_dict()[k], v)


def test_a_single_drug_checkpoint_is_refused_not_half_loaded():
    """A one-channel proximity table cannot fill an eleven-drug tower."""
    from models.locusfusion.network import LocusFusionNet
    prox1 = np.random.RandomState(0).rand(1, 19, 51).astype(np.float32)
    lf = LocusFusionNet(LOCI, KEPT, ["PYRAZINAMIDE"], prox=prox1,
                        dist_drugs=["PYRAZINAMIDE"])
    m, _ = _net("A2")
    missing, _ = m.load_genotype_tower(lf.state_dict())
    assert any(k.startswith("tok_proj.weight") for k in missing)


# ---- the training loop -----------------------------------------------------

class _FakeData:
    """Enough of models.locusfusion.train.Data for train_fold: synthetic tokens
    whose label depends on one locus, so AUC must rise above chance."""

    def __init__(self, drugs, n=96, seed=0):
        rng = np.random.RandomState(seed)
        x = _batch(B=n, seed=seed + 5)
        self.t = {k: v for k, v in x.items()}
        signal = x["feat"][:, 3, :, 0].sum(1).numpy()
        self.Y = np.zeros((n, len(drugs)), np.float32)
        for j in range(len(drugs)):
            self.Y[:, j] = (signal + rng.randn(n) * 0.3 >
                            np.median(signal)).astype(np.float32)
        self.Y[rng.rand(n, len(drugs)) < 0.2] = -1          # ragged phenotypes
        self.ids = [f"iso{i}" for i in range(n)]
        self.train_idx = np.arange(n - 24)
        self.test_idx = np.arange(n - 24, n)
        self.folds = [(self.train_idx[: n - 48], self.train_idx[n - 48:])]

    def batch(self, idx):
        idx = torch.as_tensor(np.asarray(idx))
        return {k: v[idx] for k, v in self.t.items()}


def test_train_fold_learns_and_held_out_column_is_masked():
    from common.training.multidrug import _alpha_matrix
    from models.drugfusion.train import parse_args, train_fold

    drugs = ["ISONIAZID", "RIFAMPICIN", "MOXIFLOXACIN"]
    data = _FakeData(drugs)
    args = parse_args(["--drugs"] + drugs + ["--arm", "A2", "--hold-out", "MOXIFLOXACIN",
                                            "--epochs", "6", "--min-epochs", "6",
                                            "--batch-size", "32", "--device", "cpu"])
    m, _ = _net("A2", drugs=drugs)
    alpha = _alpha_matrix(data.Y, data.train_idx, len(drugs))
    alpha[:, drugs.index("MOXIFLOXACIN")] = 0.0
    assert not alpha[:, 2].any()                   # the held-out drug carries no loss
    tr, va = data.folds[0]
    best_epoch, hist = train_fold(m, data, alpha, tr, va, args, 0, [0, 1])
    assert len(hist["val_auc"]) == 6
    assert hist["train_loss"][-1] < hist["train_loss"][0]


def test_class_control_falls_back_to_non_mdr_for_a_drug_with_no_classmate():
    from models.drugfusion.train import class_control_mask
    drugs = list(ft.DRUGS)
    Y = np.ones((5, len(drugs)), np.float32)
    Y[0, drugs.index("ISONIAZID")] = 0
    mask, used = class_control_mask(Y, drugs, "PYRAZINAMIDE")
    assert used == ["ISONIAZID", "RIFAMPICIN"] and not mask[0] and mask[1:].all()
    mask, used = class_control_mask(Y, drugs, "AMIKACIN")
    assert used == ["KANAMYCIN", "STREPTOMYCIN"]   # its own class, not the fallback


# ---- the gene-token representation ----------------------------------------

def test_gene_tokens_shape_and_contents():
    r = reps.build("genes")
    assert r.kind == "tokens" and r.n_tokens == 5         # max 3 target genes + chem + class
    assert r.d_feat == 61
    assert r.spans == {"type": (0, 3), "gene": (3, 47), "chem": (47, 53), "class": (53, 61)}
    # one token per BIG-TB target gene, then chemistry, then class
    assert r.token_labels[r.index["ISONIAZID"]] == ["gene:inhA", "gene:katG", "chem", "class"]
    assert r.token_labels[r.index["PYRAZINAMIDE"]] == ["gene:pncA", "chem", "class"]
    # padding is masked, and masked slots carry nothing
    m = r.mask[r.index["PYRAZINAMIDE"]]
    assert m.tolist() == [True, True, True, False, False]
    assert not r.X[r.index["PYRAZINAMIDE"]][~m].any()


def test_gene_annotation_is_hierarchical_and_covers_every_locus():
    table, names, vocab = reps.gene_annotation()
    assert set(table) == set(ft.LOCI_19)
    # every locus has at least one field set: the 6 with no EC still get a category
    for g in ft.LOCI_19:
        assert table[g].any(), g
    # the two fluoroquinolone targets share all three EC levels (5.99.1.3)
    i1 = [i for i, n in enumerate(names) if n.startswith("ec")]
    np.testing.assert_array_equal(table["gyrA"][i1], table["gyrB"][i1])
    # EC level 1 is shared more widely than level 3: that is what generalises
    ec1 = [i for i, n in enumerate(names) if n.startswith("ec1:")]
    ec3 = [i for i, n in enumerate(names) if n.startswith("ec3:")]
    assert table["katG"][ec1].argmax() == table["inhA"][ec1].argmax()   # both EC 1.x
    assert not np.array_equal(table["katG"][ec3], table["inhA"][ec3])   # different 1.x.y.z


def test_gene_token_similarity_is_permutation_invariant():
    """Cosine must not depend on which slot a gene token sits in: amikacin and
    kanamycin share rrs but at different positions."""
    r = reps.build("genes")
    n = r.nearest()
    assert n["KANAMYCIN"][0] == "AMIKACIN" and n["KANAMYCIN"][1] > 0.85
    assert n["MOXIFLOXACIN"][0] == "LEVOFLOXACIN"
    assert n["ETHIONAMIDE"][0] == "ISONIAZID"
    # the flat (slot-ordered) view is NOT a similarity space; summary is
    assert r.summary().shape == (len(r.drugs), r.d_feat)
    assert r.flat().shape == (len(r.drugs), r.n_tokens * r.d_feat)


def test_gene_tokens_carry_the_activator_flag_only_on_the_activating_gene():
    r = reps.build("genes")
    names = [n[len("gene:"):] for n in r.field_names if n.startswith("gene:")]
    col = r.spans["gene"][0] + names.index("is_activator")
    inh = r.index["ISONIAZID"]
    labels = r.token_labels[inh]
    assert r.X[inh, labels.index("gene:katG"), col] == 1.0     # katG activates INH
    assert r.X[inh, labels.index("gene:inhA"), col] == 0.0     # inhA is the target
    rif = r.index["RIFAMPICIN"]
    assert not r.X[rif, :, col].any()                          # not a prodrug


def test_gene_token_chemistry_scaler_is_fit_on_training_drugs_only():
    trained = [d for d in ft.DRUGS if d != "MOXIFLOXACIN"]
    held = reps.build("genes", ft.DRUGS, fit_drugs=trained)
    mu, sd = held.scaler["chem"]
    X = ft.raw_blocks(trained)["chemistry"]
    np.testing.assert_allclose(mu, X.mean(0), atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_on_gene_tokens(arm):
    if arm == "A0":
        return                       # A0 is the one-hot control by definition
    m, _ = _net(arm, repr_name="genes")
    m.eval()
    x = _batch()
    idx = torch.tensor([5, 1])
    with torch.no_grad():
        full, sub = m(**x), m(**x, drug_idx=idx)
    assert full.shape == (6, len(ft.DRUGS))
    torch.testing.assert_close(full[:, idx], sub, rtol=1e-5, atol=1e-6)


def test_swapping_the_representation_changes_nothing_but_the_tower():
    """The seam: same arm, different representation, same everything else."""
    a, _ = _net("A2", repr_name="vector")
    b, _ = _net("A2", repr_name="genes")
    assert a.repr_kind == "vector" and b.repr_kind == "tokens"
    skip = ("drug_tower", "U", "tok_")
    sa = {k: tuple(v.shape) for k, v in a.state_dict().items() if not k.startswith(skip)}
    sb = {k: tuple(v.shape) for k, v in b.state_dict().items() if not k.startswith(skip)}
    assert sa == sb              # same parameters, same shapes, outside the tower
    # NOT the same VALUES: the two towers draw different numbers of random
    # numbers at construction, so layers built after them get a different (and
    # equally valid) init off the same seed. A run is reproducible from its own
    # seed and representation, but a seed does not carry across representations.
    assert a.geno.c_tok == b.geno.c_tok


def test_unknown_representation_is_refused():
    with pytest.raises(ValueError):
        reps.build("smiles", ft.DRUGS)



def test_gene_block_holds_annotation_not_identity():
    """The gene token says what KIND of gene the target is. Identity is opt-in."""
    r = reps.build("genes")
    assert not any(n.startswith("gene:id:") for n in r.field_names)
    lo, hi = r.spans["gene"]
    assert hi - lo == 44
    rid = reps.build("genes_id")
    assert sum(n.startswith("gene:id:") for n in rid.field_names) == len(ft.LOCI_19)
    assert rid.spans["gene"][1] - rid.spans["gene"][0] == 44 + len(ft.LOCI_19)
    assert rid.name == "genes_id" and rid.vocab["gene_identity"] is True


def test_gene_identity_marks_the_right_gene_and_nothing_else():
    r = reps.build("genes_id")
    names = [n[len("gene:"):] for n in r.field_names if n.startswith("gene:")]
    lo = r.spans["gene"][0]
    inh, labels = r.index["ISONIAZID"], r.token_labels[r.index["ISONIAZID"]]
    row = r.X[inh, labels.index("gene:katG")]
    hot = [names[j - lo] for j in range(lo, r.spans["gene"][1])
           if row[j] and names[j - lo].startswith("id:")]
    assert hot == ["id:katG"]
    # the context fields still sit at the end of the block, after identity
    assert names[-5:] == ["is_target", "is_activator", "has_structure",
                          "prox_closest", "frac_within_8A"]
    assert row[r.spans["gene"][1] - 4] == 1.0          # is_activator: katG activates INH


def test_identity_separates_the_genes_annotation_collapses():
    """embA and embC are one token on annotation alone; identity splits them."""
    def tok(r, drug, gene):
        i = r.index[drug]
        return r.X[i, r.token_labels[i].index(f"gene:{gene}"), slice(*r.spans["gene"])]
    plain, with_id = reps.build("genes"), reps.build("genes_id")
    assert np.array_equal(tok(plain, "ETHAMBUTOL", "embA"), tok(plain, "ETHAMBUTOL", "embC"))
    assert not np.array_equal(tok(with_id, "ETHAMBUTOL", "embA"),
                              tok(with_id, "ETHAMBUTOL", "embC"))


# ---- the dense representation ---------------------------------------------

def test_dense_tokens_are_genes_only_and_fully_dense():
    r = reps.build("genes_dense")
    assert r.kind == "dense_tokens"
    assert r.mask.shape[1] == 3                     # at most 3 BIG-TB target genes
    for i, d in enumerate(r.drugs):
        n = int(r.mask[i].sum())
        assert n == len(tb.DRUG_TO_LOCI[d]), d
        assert all(l.startswith("gene:") for l in r.token_labels[i])
    # every categorical field carries a real index on every live token, and the
    # continuous block always has is_target set: nothing is a zero placeholder
    live = r.mask
    assert (r.cat[live] >= 0).all() and r.cat[live].shape[-1] == len(r.cat_names)
    assert (r.cont[live][:, 0] == 1.0).all()


def test_unknown_index_for_a_gene_with_no_ec_number():
    """The six loci with no EC get a learned UNKNOWN row, not zeros."""
    r = reps.build("genes_dense")
    f = r.cat_names.index("ec1")
    unknown = len(r.vocab["ec1"])                   # the trailing row
    i = r.index["PYRAZINAMIDE"]                     # pncA HAS an EC number
    assert r.cat[i, 0, f] != unknown
    j = r.index["KANAMYCIN"]                        # rrs has none
    assert r.cat[j, 0, f] == unknown


def test_class_and_chemistry_are_context_not_tokens():
    r = reps.build("genes_dense")
    assert r.ctx_cat.shape == (len(r.drugs),)
    assert r.ctx_cont.shape == (len(r.drugs), len(ft.CHEM_NAMES))
    # the two fluoroquinolones differ only through the chemistry context
    lv, mx = r.index["LEVOFLOXACIN"], r.index["MOXIFLOXACIN"]
    np.testing.assert_array_equal(r.cat[lv], r.cat[mx])
    assert r.ctx_cat[lv] == r.ctx_cat[mx]
    assert not np.allclose(r.ctx_cont[lv], r.ctx_cont[mx])


def test_dense_context_reaches_every_token():
    """Changing only the chemistry context must move every token's output."""
    r = reps.build("genes_dense")
    m, _ = _net("A2", repr_name="genes_dense")
    m.eval()
    with torch.no_grad():
        before = m.drug_vectors()
        m.ctx_cont.mul_(0).add_(1.0)
        after = m.drug_vectors()
    assert not torch.allclose(before, after)


def test_dense_similarity_matches_the_sparse_view():
    """The audit view is shared, so the comparator does not change with the
    tower: only the model's input encoding does."""
    a, b = reps.build("genes"), reps.build("genes_dense")
    np.testing.assert_allclose(a.cosine(), b.cosine(), atol=1e-6)
    assert b.nearest()["ETHIONAMIDE"][0] == "ISONIAZID"


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_on_dense_tokens(arm):
    if arm == "A0":
        return
    m, _ = _net(arm, repr_name="genes_dense")
    m.eval()
    x = _batch()
    idx = torch.tensor([9, 4])
    with torch.no_grad():
        full, sub = m(**x), m(**x, drug_idx=idx)
    torch.testing.assert_close(full[:, idx], sub, rtol=1e-5, atol=1e-6)




# ---- arm A5: the fixed locus prior ----------------------------------------

def _a5_net(scope="ec", floor=0.0, drugs=None):
    from models.drugfusion.target_mask import mask_bias
    drugs = drugs or ft.DRUGS
    tm, info = mask_bias(list(drugs), REAL_LOCI, scope=scope, floor=floor)
    m, f = _net("A5", drugs=drugs, repr_name="genes_dense", target_mask=tm)
    return m, f, tm, info


def test_a5_allowed_set_is_never_empty_and_contains_the_targets():
    """An empty row would make the readout softmax NaN for that drug."""
    from models.drugfusion.target_mask import allowed_matrix
    from common import bigtb as tb
    for scope in ("targets", "ec"):
        M, info = allowed_matrix(ft.DRUGS, REAL_LOCI, scope=scope)
        assert M.any(axis=1).all(), f"{scope}: a drug may read no locus"
        for i, d in enumerate(ft.DRUGS):
            for g in tb.DRUG_TO_LOCI[d]:
                if g in REAL_LOCI:
                    assert M[i, REAL_LOCI.index(g)], f"{d} cannot read its own target {g}"
        # 'ec' is a widening of 'targets', never a narrowing
        if scope == "ec":
            T, _ = allowed_matrix(ft.DRUGS, REAL_LOCI, scope="targets")
            assert (M | T == M).all()


def test_a5_logits_are_finite_and_a_subset_scores_as_the_full_pass():
    m, _, _, _ = _a5_net()
    m.eval()
    xb = _batch()
    with torch.no_grad():
        full = m(**xb)
        sub = m(**xb, drug_idx=torch.tensor([0, 3]))
    assert torch.isfinite(full).all(), "A5 produced a non-finite logit"
    torch.testing.assert_close(sub, full[:, [0, 3]], rtol=1e-5, atol=1e-6)


def test_a5_adds_no_parameters_over_a2():
    """The prior is a buffer, not something learned: A5 must cost nothing."""
    a2, _ = _net("A2", repr_name="genes_dense")
    a5, _, _, _ = _a5_net()
    assert (sum(p.numel() for p in a5.parameters())
            == sum(p.numel() for p in a2.parameters()))


def test_a5_actually_excludes_a_disallowed_locus():
    """Changing a masked-out locus must not move that drug's logit."""
    from models.drugfusion.target_mask import allowed_matrix
    M, _ = allowed_matrix(ft.DRUGS, REAL_LOCI, scope="ec")
    j = ft.DRUGS.index("RIFAMPICIN")
    blocked = [k for k in range(len(REAL_LOCI)) if not M[j, k]]
    assert blocked, "rifampicin should not be allowed every locus"
    m, _, _, _ = _a5_net()
    m.eval()
    xb = _batch()
    with torch.no_grad():
        before = m(**xb)[:, j]
        xb2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in xb.items()}
        xb2["feat"][:, blocked[0]] = torch.rand_like(xb2["feat"][:, blocked[0]])
        after = m(**xb2)[:, j]
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


def test_a5_mask_floor_softens_the_prior():
    """A positive floor is a finite penalty, not -inf, so the locus still leaks."""
    from models.drugfusion.target_mask import mask_bias
    hard, _ = mask_bias(ft.DRUGS, REAL_LOCI, scope="ec", floor=0.0)
    soft, _ = mask_bias(ft.DRUGS, REAL_LOCI, scope="ec", floor=0.05)
    assert np.isinf(hard).any() and not np.isinf(soft).any()
    with pytest.raises(ValueError):
        mask_bias(ft.DRUGS, REAL_LOCI, scope="ec", floor=1.0)


# ---- the simplified representations ----------------------------------------

def test_genes_min_drops_exactly_the_named_fields():
    full = reps.build("genes_dense")
    mini = reps.build("genes_min")
    assert set(full.cat_names) - set(mini.cat_names) == {"ec3"}
    assert (set(full.cont_names) - set(mini.cont_names)
            == {"is_activator", "has_structure", "prox_closest", "frac_within_8A"})
    assert mini.cat.shape[-1] == len(mini.cat_names)
    assert mini.cont.shape[-1] == len(mini.cont_names)
    # the audit view is deliberately NOT reduced: cosine and the figures read it
    assert full.X.shape == mini.X.shape


def test_keeping_frac_within_8A_keeps_target_genes_distinct():
    """Dropping BOTH distance fields collapses 20 distinct tokens to 12."""
    def distinct(name):
        r = reps.build(name)
        tok = np.concatenate([r.cat[r.mask].astype(np.float64),
                              r.cont[r.mask].astype(np.float64)], axis=1)
        return np.unique(tok, axis=0).shape[0]
    assert distinct("genes_min") < distinct("genes_min_frac") <= distinct("genes_dense")


def test_dropping_the_drug_encoder_removes_its_parameters():
    big, _ = _net("A3", repr_name="genes_dense")
    small, _ = _net("A3", repr_name="genes_dense", drug_encoder=0)
    nb = sum(p.numel() for p in big.drug_tower.parameters())
    ns = sum(p.numel() for p in small.drug_tower.parameters())
    assert ns < nb / 3, f"encoder removal freed only {nb - ns} parameters"
    assert small.drug_tower.encoder is None
    small.eval()
    with torch.no_grad():
        assert torch.isfinite(small(**_batch())).all()


def test_a_narrow_drug_tower_still_outputs_d_model():
    m, _ = _net("A3", repr_name="genes_min", drug_encoder=0, drug_d=32)
    assert m.drug_tower.d_tower == 32
    m.eval()
    with torch.no_grad():
        u = m.drug_vectors()
        assert u.shape[-1] == m.d_model
        assert torch.isfinite(m(**_batch())).all()


def test_drug_token_tower_survives_a_drug_with_no_genes():
    """A drug with an EMPTY gene list must not produce NaN.

    `extra_drugs.py` gives PAS, cycloserine and amoxicillin no target genes on
    purpose -- their targets lie outside the 19 loci. Every gene-token slot is
    then masked, and softmax over an all -inf row is NaN, which reaches the
    logits and kills the run at scoring time (this is what failed job 1990960
    on 2026-11-19: `ValueError: Input contains NaN` out of `roc_auc_score`).
    """
    import torch
    from models.drugfusion.network import DrugTokenTower

    torch.manual_seed(0)
    tower = DrugTokenTower(64, 128, 4).eval()
    X = torch.randn(3, 4, 64)
    types = torch.zeros(3, 4, dtype=torch.long)
    mask = torch.tensor([[True, True, False, False],
                         [True, False, False, False],
                         [False, False, False, False]])   # <- no genes at all
    with torch.no_grad():
        out = tower(X, mask, types)
        ref = tower(X[:2], mask[:2], types[:2])

    assert not torch.isnan(out).any(), "a gene-less drug still yields NaN"
    # the drugs that DO have genes must be untouched by the guard, bit for bit,
    # or every existing result moves
    assert torch.equal(out[:2], ref), "the guard perturbed the normal rows"
    # and the gene-less drug contributes nothing from this block
    assert torch.allclose(out[2], tower.out.bias, atol=1e-6)


def test_dense_drug_token_tower_survives_a_drug_with_no_genes():
    """The same guard on the tower `genes_dense` actually uses.

    `DrugTokenTower` serves kind="tokens"; the canonical runs use
    kind="dense_tokens" -> `DenseDrugTokenTower`. Both masked every key for a
    gene-less drug; fixing only the first left the live path broken (canary
    2009313 failed with the identical NaN).
    """
    import numpy as np
    import torch
    from models.drugfusion import features as ft, representations as reps
    from models.drugfusion.network import DenseDrugTokenTower
    from common import bigtb as tb

    with extra_drugs_enabled() as extra:
        drugs = list(tb.DRUG_TO_LOCI) + list(extra)
        trained = [d for d in drugs if d not in set(extra)]
        f = reps.build("genes_dense", drugs, fit_drugs=trained, shuffle_seed=None)

    cat = np.asarray(f.cat)
    mask = np.asarray(f.mask, bool)
    empty = [drugs[i] for i in range(len(drugs)) if not mask[i].any()]
    assert empty, "expected the gene-less extra drugs to be fully masked"

    torch.manual_seed(0)
    tower = DenseDrugTokenTower(
        [int(cat[..., k].max()) + 2 for k in range(cat.shape[-1])],
        np.asarray(f.cont).shape[-1], np.asarray(f.ctx_cont).shape[-1],
        int(np.asarray(f.ctx_cat).max()) + 2, 128).eval()
    with torch.no_grad():
        u = tower(torch.as_tensor(cat, dtype=torch.long),
                  torch.as_tensor(np.asarray(f.cont), dtype=torch.float32),
                  torch.as_tensor(mask),
                  torch.as_tensor(np.asarray(f.ctx_cat), dtype=torch.long),
                  torch.as_tensor(np.asarray(f.ctx_cont), dtype=torch.float32))

    assert not torch.isnan(u).any(), (
        "u_d is NaN for " + ", ".join(drugs[i] for i in range(len(drugs))
                                      if bool(torch.isnan(u[i]).any())))


def _run_standalone():
    """Run every test in this file without pytest (abr_env has none)."""
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        cases = [()]
        if hasattr(fn, "_params"):
            _, values = fn._params
            cases = [(v,) for v in values]
        for case in cases:
            label = f"{name}{case if case else ''}"
            try:
                fn(*case)
                print(f"  ok   {label}")
            except Exception as e:                      # noqa: BLE001
                fails += 1
                print(f"  FAIL {label}: {type(e).__name__}: {e}")
    print(f"\n{'FAILED' if fails else 'all tests passed'} ({fails} failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
