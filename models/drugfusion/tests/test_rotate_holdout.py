"""
Tests for two things in `models/drugfusion/train.py`:

  * `--rotate-holdout K`: each epoch K trained drugs leave the loss, cycling.
  * the result JSON's `token_width` / `channels` / `distance`, which are now
    read off the trained model (`models.locusfusion.layout.describe_input`)
    instead of recomputed as `C_BASE + len(drugs)`.

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_rotate_holdout.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
from common.training.core import masked_weighted_bce                     # noqa: E402
from common.training.multidrug import _alpha_matrix                      # noqa: E402
from models.drugfusion import representations as reps                    # noqa: E402
from models.drugfusion import train as T                                 # noqa: E402
from models.drugfusion.network import DrugFusionNet                      # noqa: E402
from models.locusfusion.layout import C_BASE, describe_input             # noqa: E402

DRUGS = ["ISONIAZID", "RIFAMPICIN", "MOXIFLOXACIN", "KANAMYCIN"]


def _args(*argv):
    return T.parse_args(["--drugs", *DRUGS, "--arm", "A3", "--device", "cpu",
                         "--batch-size", "32", *argv])


# ---- what the JSON says about the genotype token ---------------------------------
def test_a_no_distance_model_reports_the_base_layout_and_no_distance_drugs():
    feats = reps.build("genes_dense", DRUGS)
    net = DrugFusionNet(td.LOCI, td.KEPT, DRUGS, feats, arm="A3", prox=None, dist_drugs=())
    d = describe_input(net.geno)
    assert d["token_width"] == C_BASE == 49
    assert len(d["channels"]) == 49
    assert not [c for c in d["channels"] if c.startswith("site_proximity")]
    assert d["distance"]["drugs"] == [] and d["distance"]["prox_mode"] == "per_drug"


def test_a_per_drug_distance_model_reports_one_channel_per_drug():
    net, _ = td._net("A3", drugs=DRUGS, repr_name="genes_dense")
    d = describe_input(net.geno)
    assert d["token_width"] == C_BASE + len(DRUGS)
    assert d["channels"][-len(DRUGS):] == [f"site_proximity:{x}" for x in DRUGS]
    assert d["distance"]["drugs"] == DRUGS


def test_a_single_distance_model_reports_two_channels_that_name_no_drug():
    net, _ = td._net("A3", drugs=DRUGS, repr_name="genes_dense", prox_mode="single")
    d = describe_input(net.geno)
    assert d["token_width"] == C_BASE + 2
    assert d["channels"][-2:] == ["site_proximity", "site_proximity_known"]
    assert d["distance"]["prox_mode"] == "single"


def test_the_reported_width_is_the_input_projections_width():
    for kw in ({}, {"prox_mode": "single"}):
        net, _ = td._net("A3", drugs=DRUGS, repr_name="genes_dense", **kw)
        assert describe_input(net.geno)["token_width"] == net.geno.tok_proj.weight.shape[1]


# ---- the rotation schedule --------------------------------------------------------
def test_rotation_is_off_by_default():
    assert _args().rotate_holdout == 0
    assert T.rotation_cols(7, 0, [0, 1, 2]) == []


def test_rotation_covers_every_trained_drug_equally():
    cols = [0, 1, 3, 4, 6]                       # trained columns, held-out ones absent
    for k in (1, 2, 3):
        seen = [c for ep in range(len(cols)) for c in T.rotation_cols(ep, k, cols)]
        assert sorted(seen) == sorted(cols * k), (k, seen)
        for ep in range(12):
            out = T.rotation_cols(ep, k, cols)
            assert len(set(out)) == k and set(out) <= set(cols)


def test_rotation_never_touches_a_column_outside_the_trained_ones():
    cols = [0, 2]
    assert {c for ep in range(20) for c in T.rotation_cols(ep, 1, cols)} == {0, 2}


def test_rotation_must_leave_a_drug_in_the_loss():
    for bad in ("4", "-1"):                      # 4 drugs, one held out -> 3 trained
        try:
            _args("--hold-out", "KANAMYCIN", "--rotate-holdout", "3" if bad == "4" else bad)
        except SystemExit:
            continue
        raise AssertionError(f"--rotate-holdout {bad} accepted")
    assert _args("--hold-out", "KANAMYCIN", "--rotate-holdout", "2").rotate_holdout == 2


def test_a_rotated_out_drug_gets_no_gradient_through_its_own_logits():
    """Zeroing the alpha column removes that drug's logit column from the loss
    exactly: d loss / d logits[:, j] == 0, and nonzero for the others."""
    data = td._FakeData(DRUGS)
    alpha = torch.as_tensor(_alpha_matrix(data.Y, data.train_idx, len(DRUGS)))[:32].clone()
    logits = torch.randn(32, len(DRUGS), requires_grad=True)
    out = T.rotation_cols(2, 1, [0, 1, 2, 3])
    assert out == [2]
    alpha[:, out] = 0.0
    masked_weighted_bce(logits, alpha).backward()
    assert not logits.grad[:, 2].any()
    assert all(logits.grad[:, j].any() for j in (0, 1, 3))


class _Spy:
    """Records which alpha columns were live in each training batch."""

    def __init__(self):
        self.live, self.real = [], T.masked_weighted_bce

    def __call__(self, logits, a):
        self.live.append((a != 0).any(0).cpu().numpy())
        return self.real(logits, a)


def _train(k, epochs=5):
    data = td._FakeData(DRUGS)
    args = _args("--hold-out", "KANAMYCIN", "--rotate-holdout", str(k),
                 "--epochs", str(epochs), "--min-epochs", str(epochs))
    net, _ = td._net("A3", drugs=DRUGS, repr_name="genes_dense")
    alpha = _alpha_matrix(data.Y, data.train_idx, len(DRUGS))
    alpha[:, 3] = 0.0
    keep = alpha.copy()
    tr, va = data.folds[0]
    spy = _Spy()
    T.masked_weighted_bce = spy
    try:
        _, hist = T.train_fold(net, data, alpha, tr, va, args, 0, [0, 1, 2])
    finally:
        T.masked_weighted_bce = spy.real
    assert np.array_equal(alpha, keep), "the caller's alpha matrix was modified"
    per_epoch = len(spy.live) // epochs
    return net, hist, [np.all(spy.live[e * per_epoch:(e + 1) * per_epoch], axis=0)
                       for e in range(epochs)], spy.live


def test_train_fold_drops_one_trained_drug_per_epoch_in_turn():
    _, hist, _, live = _train(1)
    n_batches = len(live) // 5
    for ep in range(5):
        for row in live[ep * n_batches:(ep + 1) * n_batches]:
            assert not row[ep % 3], f"epoch {ep}: drug {ep % 3} still in the loss"
            assert not row[3], "the held-out drug entered the loss"
            assert all(row[j] for j in range(3) if j != ep % 3)
    assert len(hist["val_auc"]) == 5 and all(v == v for v in hist["val_auc"])


def test_the_default_path_is_unchanged_by_the_flag_existing():
    """K = 0 must be the old loop: same weights as a run whose args carry no
    `rotate_holdout` attribute at all (an args namespace from before the flag)."""
    def run(strip):
        data = td._FakeData(DRUGS)
        args = _args("--epochs", "3", "--min-epochs", "3")
        if strip:
            del args.rotate_holdout
        net, _ = td._net("A3", drugs=DRUGS, repr_name="genes_dense")
        alpha = _alpha_matrix(data.Y, data.train_idx, len(DRUGS))
        tr, va = data.folds[0]
        _, hist = T.train_fold(net, data, alpha, tr, va, args, 0, [0, 1, 2, 3])
        return net, hist
    (a, ha), (b, hb) = run(False), run(True)
    assert ha["train_loss"] == hb["train_loss"]
    for (k, v), (_, w) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(v, w), k


def test_rotation_changes_training():
    _, h0, _, _ = _train(0, epochs=3)
    _, h1, _, _ = _train(1, epochs=3)
    assert h0["train_loss"] != h1["train_loss"]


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
