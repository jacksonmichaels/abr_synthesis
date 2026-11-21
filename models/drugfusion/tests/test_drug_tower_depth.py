"""
Tests for two small additions of 2026-11-20:

  --drug-layers N / --drug-ff-mult M   depth and feed-forward ratio of the
                                       dense drug tower's transformer
  test_macro_auc_scorable              the TEST macro over drugs with enough
                                       isolates of both classes (JSON, additive)

Construction, parameter counts and one forward pass only -- no training loop.
Synthetic and CPU-only; runs without pytest:

    python models/drugfusion/tests/test_drug_tower_depth.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_lean_flags as tl                                             # noqa: E402
from models.drugfusion.network import DF_DEFAULTS                        # noqa: E402
from models.drugfusion.train import MIN_TEST_CLASS, parse_args, scorable_macro  # noqa: E402


def _layer_params(net):
    return sum(p.numel() for p in net.drug_tower.encoder.layers[0].parameters())


def test_the_defaults_are_one_layer_at_twice_the_width():
    assert DF_DEFAULTS["drug_layers"] == 1 and DF_DEFAULTS["drug_ff_mult"] == 2
    net = tl._lean()
    assert tl._n(net) == tl.LEAN_PARAMS
    assert len(net.drug_tower.encoder.layers) == 1
    assert "drug_layers" not in net.config and "drug_ff_mult" not in net.config


def test_the_canonical_checkpoint_loads_strictly_into_the_default_tower():
    if not tl.CKPT.exists():
        print("      (skipped: no df_Z_LEAN_L2 checkpoint on this machine)")
        return
    sd = torch.load(tl.CKPT, map_location="cpu", weights_only=False)["state_dict"]
    tl._lean().load_state_dict(sd, strict=True)


def test_each_extra_layer_adds_exactly_one_layers_parameters():
    base = tl._lean()
    per = _layer_params(base)
    for n in (2, 3):
        net = tl._lean(drug_layers=n)
        assert len(net.drug_tower.encoder.layers) == n
        assert tl._n(net) == tl.LEAN_PARAMS + (n - 1) * per
        assert net.config["drug_layers"] == n


def test_ff_mult_widens_only_the_feed_forward():
    base, wide = tl._lean(), tl._lean(drug_ff_mult=4)
    d = base.drug_tower.d_tower
    # linear1: d -> ff (weights + bias), linear2: ff -> d (weights)
    assert tl._n(wide) - tl._n(base) == (4 - 2) * d * (2 * d + 1)
    assert wide.drug_tower.encoder.layers[0].linear1.out_features == 4 * d


def test_a_deeper_tower_scores_and_rebuilds_from_its_config():
    net = tl._lean(drug_layers=2, drug_ff_mult=4)
    out = tl._out(net)
    assert torch.isfinite(out).all()
    assert (net.config["drug_layers"], net.config["drug_ff_mult"]) == (2, 4)


def test_zero_layers_is_refused_in_favour_of_drug_encoder_0():
    try:
        tl._lean(drug_layers=0)
    except ValueError:
        pass
    else:
        raise AssertionError("drug_layers=0 was accepted")
    assert tl._lean(drug_encoder=0).drug_tower.encoder is None


def test_the_cli_carries_both_flags():
    a = parse_args(["--drugs", "all", "--drug-layers", "2", "--drug-ff-mult", "4"])
    assert (a.drug_layers, a.drug_ff_mult) == (2, 4)
    d = parse_args(["--drugs", "all"])
    assert (d.drug_layers, d.drug_ff_mult) == (1, 2)


def test_the_scorable_macro_leaves_out_a_small_class_cell():
    per = {"A": {"auc": 0.90, "n_R": 300, "n_S": 700},
           "B": {"auc": 0.80, "n_R": 60, "n_S": 50},
           "LEVO": {"auc": 0.97, "n_R": 24, "n_S": 105},        # lineage 2's cell
           "NAN": {"auc": float("nan"), "n_R": 0, "n_S": 500}}
    macro, kept = scorable_macro(per, ["A", "B", "LEVO", "NAN"])
    assert kept == ["A", "B"] and abs(macro - 0.85) < 1e-12
    assert MIN_TEST_CLASS == 50
    # only the listed (trained) drugs count
    assert scorable_macro(per, ["A"]) == (0.90, ["A"])
    m, k = scorable_macro(per, ["LEVO"])
    assert k == [] and m != m


if __name__ == "__main__":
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
    raise SystemExit(fails)
