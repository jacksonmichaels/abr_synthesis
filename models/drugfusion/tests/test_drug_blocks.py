"""
Tests for the three gateable blocks of a dense drug vector:
`--drug-block-ablate` (permanent, train and eval), `--drug-block-dropout`
(train only) and `--train-extra`.

The blocks are `DenseDrugTokenTower.BLOCKS` = (genes, class, chem). One
mechanism serves three uses: a training-time regulariser, a permanent ablation
arm, and the scoring-time knockout `models/drugfusion/vector_probe.py` applies
to an already-trained checkpoint.

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_drug_blocks.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402
from models.drugfusion.network import (DenseDrugTokenTower,              # noqa: E402
                                       parse_drug_blocks)

BLOCKS = DenseDrugTokenTower.BLOCKS
#: float tolerance: the token mean is over a per-drug slot count
ATOL = 1e-5


def _dense(**kw):
    """A dense-token DrugFusion net on the synthetic loci, arm A3."""
    return td._net("A3", repr_name="genes_dense", **kw)[0]


def _u(net):
    net.eval()
    with torch.no_grad():
        return net.drug_vectors().numpy()


# ---- the spec parser -----------------------------------------------------------
def test_empty_and_none_mean_no_gate():
    assert parse_drug_blocks("") == () and parse_drug_blocks(None) == ()
    assert parse_drug_blocks("none") == ()


def test_names_are_canonicalised_not_echoed():
    assert parse_drug_blocks("chem,class") == ("class", "chem")
    assert parse_drug_blocks("CHEM class") == ("class", "chem")
    assert parse_drug_blocks(["genes", "chem"]) == ("genes", "chem")


def test_an_unknown_block_is_refused():
    for bad in ("identity", "class,targets", ["ec"]):
        try:
            parse_drug_blocks(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


# ---- ablation ------------------------------------------------------------------
def test_the_default_net_gates_nothing():
    net = _dense()
    assert net.drug_block_ablate == () and net.drug_block_dropout == 0.0
    assert net.drug_tower._gates(3, torch.float32, torch.device("cpu")) == (None,) * 3


def test_each_ablated_block_changes_the_drug_vectors():
    base = _u(_dense())
    for b in BLOCKS:
        torch.manual_seed(0)
        got = _u(_dense(drug_block_ablate=b))
        assert not np.allclose(base, got), f"ablating {b} changed nothing"


def test_ablating_all_three_makes_every_drug_identical():
    """The drug-blind control: u_d carries no drug information at all, so the
    model can only produce one score for every drug."""
    u = _u(_dense(drug_block_ablate="genes,class,chem"))
    assert u.shape[0] == len(ft.DRUGS)
    # ATOL, not np.allclose's default: the pass sums over a per-drug number of
    # gene-token slots, so identical tokens still differ by float noise (~4e-7)
    assert np.allclose(u, u[0], atol=ATOL), "a block survived the all-three ablation"


def test_ablating_class_keeps_the_gene_differences():
    u = _u(_dense(drug_block_ablate="class"))
    i, j = ft.DRUGS.index("ISONIAZID"), ft.DRUGS.index("RIFAMPICIN")
    assert not np.allclose(u[i], u[j]), "different targets collapsed without the class"


def test_ablation_holds_in_training_mode_too():
    # the tower's own nn.Dropout is noise on top of the gate, and it is live in
    # training; turn it off so what is compared is the gate alone
    net = _dense(drug_block_ablate="genes,class,chem", drug_dropout=0.0)
    net.train()
    u = net.drug_vectors().detach().numpy()
    assert np.allclose(u, u[0], atol=ATOL)


def test_an_ablated_block_gets_no_gradient():
    net = _dense(drug_block_ablate="class")
    net.train()
    net(**td._batch(B=4)).sum().backward()
    g = net.drug_tower.class_emb.weight.grad
    assert g is None or float(g.abs().max()) == 0.0, "the ablated class block still learns"
    assert float(net.drug_tower.cont_proj.weight.grad.abs().max()) > 0, \
        "the surviving gene block got no gradient"


# ---- dropout -------------------------------------------------------------------
def test_dropout_is_off_in_eval():
    torch.manual_seed(0)
    a = _u(_dense())
    torch.manual_seed(0)
    b = _u(_dense(drug_block_dropout=0.5))
    assert np.allclose(a, b), "dropout changed the eval pass"


def test_dropout_one_in_training_equals_the_all_three_ablation():
    torch.manual_seed(0)
    net = _dense(drug_block_dropout=1.0, drug_dropout=0.0)
    net.train()
    u = net.drug_vectors().detach().numpy()
    torch.manual_seed(0)
    ab = _dense(drug_block_ablate="genes,class,chem", drug_dropout=0.0)
    ab.train()
    v = ab.drug_vectors().detach().numpy()
    assert np.allclose(u, v, atol=1e-6), "p=1 is not the same as ablating all three"


def test_dropout_draws_per_drug_and_per_step():
    net = _dense(drug_block_dropout=0.5)
    net.train()
    torch.manual_seed(1)
    seen = {tuple(np.round(net.drug_vectors().detach().numpy()[0], 5)) for _ in range(12)}
    assert len(seen) > 1, "the same drug got the same vector at every step"


def test_the_dropped_blocks_are_not_rescaled():
    """`norm_in` follows the sum, so nothing is divided by the keep rate: the
    eval pass must be the undropped one, not a rescaled average."""
    net = _dense(drug_block_dropout=0.5)
    net.train()
    torch.manual_seed(0)
    g = net.drug_tower._gates(64, torch.float32, torch.device("cpu"))
    for t in g:
        assert set(np.unique(t.numpy())) <= {0.0, 1.0}


# ---- how a run records it ------------------------------------------------------
def test_the_config_records_both_and_round_trips():
    net = _dense(drug_block_ablate="chem,class", drug_block_dropout=0.25)
    cfg = net.config
    assert cfg["drug_block_ablate"] == "class,chem"
    assert cfg["drug_block_dropout"] == 0.25
    assert parse_drug_blocks(cfg["drug_block_ablate"]) == ("class", "chem")


def test_a_non_dense_representation_is_refused():
    for name in ("vector", "genes"):
        try:
            td._net("A3", repr_name=name, drug_block_ablate="class")
        except ValueError:
            continue
        raise AssertionError(f"{name} accepted a block gate")


def test_the_gated_model_still_scores_one_logit_per_pair():
    net = _dense(drug_block_ablate="class", drug_block_dropout=0.3)
    net.eval()
    with torch.no_grad():
        out = net(**td._batch(B=5))
    assert out.shape == (5, len(ft.DRUGS)) and torch.isfinite(out).all()


# ---- --train-extra -------------------------------------------------------------
def _args(*argv):
    """parse_args, with the 17-drug table put back afterwards (see
    `test_drugfusion.extra_drugs_enabled`): --extra-drugs mutates the feature
    module, and the tests that follow read it at call time."""
    from models.drugfusion.train import parse_args
    with td.extra_drugs_enabled():
        return parse_args(["--drugs", "all", *argv])


def test_extra_drugs_alone_holds_out_all_six():
    a = _args("--extra-drugs")
    assert len(a.drugs) == 17 and len(a.hold_out) == 6


def test_train_extra_moves_the_named_drugs_into_training():
    keep = ["PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE", "AMOXICILLIN"]
    a = _args("--extra-drugs", "--train-extra", *keep)
    assert len(a.drugs) == 17
    assert sorted(a.hold_out) == sorted(["OFLOXACIN", "PROTHIONAMIDE", "RIFABUTIN"])
    assert not set(keep) & set(a.hold_out)


def test_train_extra_needs_extra_drugs():
    for argv in (("--train-extra", "CYCLOSERINE"),
                 ("--extra-drugs", "--train-extra", "ISONIAZID")):
        try:
            _args(*argv)
        except SystemExit:
            continue
        raise AssertionError(f"{argv} was accepted")


def test_a_block_gate_needs_the_dense_representation_at_the_cli():
    try:
        _args("--drug-repr", "vector", "--drug-block-ablate", "class")
    except SystemExit:
        return
    raise AssertionError("--drug-repr vector accepted a block gate")


def _run_standalone():
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:                                           # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{fails} failed")
    return fails


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
