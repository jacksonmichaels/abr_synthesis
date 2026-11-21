"""
Tests for the confound mask as a TRAINING AUGMENTATION: the stochastic mask and
the eval-time regime switch (`modalities.confound.MaskPolicy`), on DrugFusion's
`locus_mask` and on LocusFusion's new in-forward mask.

What `test_confound_mask.py` tests is the finished experiment: a fixed mask,
trained and scored with the loci gone. What this file tests is the other three
cells of the 2x2 -- a random subset hidden per training step, and scoring one
checkpoint with the mask on or off:

  * a hidden locus cannot move the logit of a drug it is hidden from
  * p = 1 reduces to the fixed mask, p = 0 to no mask at all
  * the stochastic mask is OFF in eval(), like dropout
  * the draws are seeded and reproducible
  * nothing changes when the new parameters are absent

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_confound_augment.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
from modalities import confound as cf                                    # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402
from models.locusfusion.network import LocusFusionNet                    # noqa: E402

DRUGS = list(ft.DRUGS)
INH, RIF = DRUGS.index("ISONIAZID"), DRUGS.index("RIFAMPICIN")
#: a synthetic mask on the synthetic 19-locus axis: locus 1 is hidden from
#: isoniazid and readable by rifampicin, and no drug loses everything
HIDDEN_LOCUS = 1


def _mask(n_drugs=None, loci=19, rows=(INH,), locus=HIDDEN_LOCUS):
    M = np.zeros((len(DRUGS) if n_drugs is None else n_drugs, loci), bool)
    for r in rows:
        M[r, locus] = True
    return M


def _mask1(locus=HIDDEN_LOCUS):
    """The one-row mask a LocusFusion specialist takes."""
    return _mask(n_drugs=1, rows=(0,), locus=locus)


def _df(mask, p=1.0, seed=0, arm="A3", **kw):
    """A deterministic DrugFusion net (no dropout anywhere) with that mask."""
    m, _ = td._net(arm, repr_name="genes_dense", locus_mask=mask, locus_mask_p=p,
                   locus_mask_seed=seed, dropout=0.0, drug_dropout=0.0, **kw)
    return m


def _lf(mask, p=1.0, seed=0, drugs=("PYRAZINAMIDE",), **kw):
    """A deterministic LocusFusion specialist with the in-forward mask."""
    torch.manual_seed(0)
    return LocusFusionNet(td.LOCI, td.KEPT, list(drugs), max_variants=16, dropout=0.0,
                          locus_mask=mask, locus_mask_p=p, locus_mask_seed=seed, **kw)


def _perturb(batch, li, seed=9):
    """The same batch with one locus's token content replaced."""
    b = {k: v.clone() for k, v in batch.items()}
    g = torch.Generator().manual_seed(seed)
    b["feat"][:, li] = torch.rand(b["feat"][:, li].shape, generator=g)
    b["valid"][:, li] = True
    b["n_occ"][:, li] = 77
    return b


# ---- MaskPolicy: the regimes ---------------------------------------------------
def test_policy_p1_is_the_fixed_mask_and_draws_no_random_numbers():
    """The default. `apply` hands back the very tensor it was given, in training
    and in eval, and no generator is ever created -- which is what makes a run
    without the new flags identical to one from before they existed."""
    pol = cf.MaskPolicy()
    assert pol.p == 1.0 and not pol.stochastic
    M = torch.as_tensor(_mask())
    for training in (True, False):
        assert pol.apply(M, training) is M
    assert pol._gens == {}
    assert pol.config() == {"p": 1.0, "seed": 0, "train_mode": "fixed",
                            "eval_mode": "fixed"}


def test_policy_p0_is_no_mask_in_either_regime():
    pol = cf.MaskPolicy(p=0.0)
    M = torch.as_tensor(_mask())
    for training in (True, False):
        assert pol.apply(M, training) is None
    assert pol._gens == {}
    assert pol.config()["train_mode"] == "off"


def test_policy_is_stochastic_in_training_and_off_in_eval():
    """The decision that matters: stochastic masking is dropout over loci, so
    eval() hides NOTHING. The augmentation is meant to improve the model that
    has every locus at test time, and that is the model eval() scores."""
    pol = cf.MaskPolicy(p=0.5, seed=1)
    M = torch.as_tensor(_mask(rows=range(len(DRUGS)), locus=HIDDEN_LOCUS))
    assert pol.apply(M, training=False) is None
    assert pol.mode(training=True) == cf.STOCHASTIC
    assert pol.mode(training=False) == cf.OFF
    assert pol.config() == {"p": 0.5, "seed": 1, "train_mode": "stochastic",
                            "eval_mode": "off"}
    drawn = pol.apply(M, training=True)
    assert drawn is not M and drawn.shape == M.shape


def test_policy_draws_a_subset_at_about_the_rate_p():
    """Each hidden cell is dropped independently with probability p, so the
    draw is always a SUBSET of the fixed mask -- a drug that keeps one locus
    under the fixed mask can never lose it here -- and the rate is p."""
    M = torch.ones(11, 40, dtype=torch.bool)
    pol = cf.MaskPolicy(p=0.3, seed=7)
    rate = []
    for _ in range(200):
        d = pol.apply(M, training=True)
        assert bool((d & ~M).any()) is False
        rate.append(float(d.float().mean()))
    assert abs(float(np.mean(rate)) - 0.3) < 0.01, np.mean(rate)
    assert float(np.std(rate)) > 0, "every draw identical"


def test_policy_override_forces_either_regime():
    pol = cf.MaskPolicy(p=0.5, seed=1)
    M = torch.as_tensor(_mask())
    with pol.override(cf.FIXED):
        assert pol.apply(M, training=False) is M
        assert pol.apply(M, training=True) is M       # training too, if asked
    with pol.override(cf.OFF):
        assert pol.apply(M, training=True) is None
    assert pol.apply(M, training=False) is None       # back to as-trained
    for bad in ("stochastic", "on", None):
        try:
            with pol.override(bad):
                pass
        except ValueError:
            continue
        raise AssertionError(f"override accepted {bad!r}")


def test_policy_restores_the_previous_override_when_nested():
    pol = cf.MaskPolicy(p=0.5)
    M = torch.as_tensor(_mask())
    with pol.override(cf.FIXED):
        with pol.override(cf.OFF):
            assert pol.apply(M, training=False) is None
        assert pol.apply(M, training=False) is M


def test_policy_draws_are_seeded_and_reproducible():
    M = torch.ones(11, 40, dtype=torch.bool)
    a = [cf.MaskPolicy(p=0.4, seed=3).apply(M, True) for _ in range(1)][0]
    b = cf.MaskPolicy(p=0.4, seed=3).apply(M, True)
    c = cf.MaskPolicy(p=0.4, seed=4).apply(M, True)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    # and a stream can be restarted mid-run, which is how a fold reproduces
    pol = cf.MaskPolicy(p=0.4, seed=3)
    first = pol.apply(M, True)
    second = pol.apply(M, True)
    assert not torch.equal(first, second)
    pol.reseed()
    assert torch.equal(pol.apply(M, True), first)
    pol.reseed(4)
    assert torch.equal(pol.apply(M, True), c)


def test_policy_rejects_an_impossible_p():
    for bad in (-0.1, 1.5):
        try:
            cf.MaskPolicy(p=bad)
        except ValueError:
            continue
        raise AssertionError(f"p={bad} accepted")


def test_sample_hidden_limits_at_both_ends():
    M = torch.as_tensor(_mask(rows=range(len(DRUGS))))
    assert cf.sample_hidden(M, 1.0) is M
    assert not bool(cf.sample_hidden(M, 0.0).any())


def test_describe_is_unchanged_without_a_policy_and_records_one_with():
    M = _mask(rows=range(len(DRUGS)))
    loci = [f"g{i}" for i in range(19)]
    plain = cf.describe(DRUGS, loci, M)
    assert "policy" not in plain
    with_pol = cf.describe(DRUGS, loci, M, policy=cf.MaskPolicy(p=0.5, seed=2))
    assert {k: v for k, v in with_pol.items() if k != "policy"} == plain
    assert with_pol["policy"] == {"p": 0.5, "seed": 2, "train_mode": "stochastic",
                                  "eval_mode": "off"}


# ---- DrugFusion: the limits of p -----------------------------------------------
def test_dense_p1_is_exactly_the_fixed_mask():
    """The new parameter's default changes nothing: same weights, same logits,
    bit for bit, whether p is passed or left out."""
    M = _mask()
    b = td._batch()
    for arm in ("A2", "A3", "A6"):
        kw = {"fusion_layers": 0} if arm == "A6" else {}
        default = _df(M, arm=arm, **kw).eval()
        explicit = _df(M, p=1.0, arm=arm, **kw).eval()
        explicit.load_state_dict(default.state_dict(), strict=True)
        with torch.no_grad():
            assert torch.equal(default(**b), explicit(**b)), arm


def test_dense_p0_is_the_unmasked_model():
    M = _mask()
    b = td._batch()
    for arm in ("A2", "A3", "A6"):
        kw = {"fusion_layers": 0} if arm == "A6" else {}
        plain = _df(None, arm=arm, **kw).eval()
        off = _df(M, p=0.0, arm=arm, **kw).eval()
        off.load_state_dict(plain.state_dict(), strict=False)
        with torch.no_grad():
            assert torch.allclose(plain(**b), off(**b), atol=1e-6), arm


def test_dense_mask_p_without_a_mask_is_refused():
    for p in (0.0, 0.5):
        try:
            _df(None, p=p)
        except ValueError:
            continue
        raise AssertionError(f"locus_mask_p={p} accepted with no mask")


# ---- DrugFusion: train vs eval -------------------------------------------------
def test_dense_the_stochastic_mask_is_off_in_eval():
    """Scored in eval(), a p<1 model is the model with every locus: identical to
    the same weights with no mask at all. Nothing is rescaled, and the hidden
    loci come back in full."""
    M = _mask()
    b = td._batch()
    plain = _df(None).eval()
    aug = _df(M, p=0.5, seed=5).eval()
    aug.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        assert torch.allclose(plain(**b), aug(**b), atol=1e-6)
        # and repeated eval passes are identical: no draw is being made
        assert torch.equal(aug(**b), aug(**b))
    assert aug.hidden_now() is None
    assert aug.mask_policy._gens == {}


def test_dense_the_stochastic_mask_is_on_in_training():
    """In train() the draws differ between steps, so the model sometimes sees a
    confounding locus and sometimes does not."""
    aug = _df(_mask(rows=range(len(DRUGS))), p=0.5, seed=5).train()
    b = td._batch()
    with torch.no_grad():
        outs = [aug(**b) for _ in range(12)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])
    assert all(torch.isfinite(o).all() for o in outs)


def test_dense_a_hidden_locus_sometimes_reaches_the_logit_in_training():
    """What the augmentation IS: on a step where the locus is not drawn, the
    drug can read it; averaged over steps it is an unreliable feature. Under
    the fixed mask it can never reach the logit (test_confound_mask.py)."""
    aug = _df(_mask(), p=0.5, seed=11).train()
    b, pert = td._batch(), _perturb(td._batch(), HIDDEN_LOCUS)
    moved = []
    for s in range(16):
        aug.mask_policy.reseed(s)
        with torch.no_grad():
            a = aug(**b)
        aug.mask_policy.reseed(s)                   # same draw, different input
        with torch.no_grad():
            c = aug(**pert)
        moved.append(float((a[:, INH] - c[:, INH]).abs().max()) > 1e-5)
    assert any(moved) and not all(moved), moved


# ---- DrugFusion: both regimes from one checkpoint ------------------------------
def test_dense_one_checkpoint_scores_under_both_regimes():
    """The pair that cannot drift: the same weights, the mask on and off."""
    M = _mask()
    b, pert = td._batch(), _perturb(td._batch(), HIDDEN_LOCUS)
    for arm in ("A2", "A3", "A6"):
        kw = {"fusion_layers": 0} if arm == "A6" else {}
        m = _df(M, arm=arm, **kw).eval()
        with torch.no_grad():
            with m.locus_mask_mode(cf.FIXED):
                on_a, on_c = m(**b), m(**pert)
            with m.locus_mask_mode(cf.OFF):
                off_a, off_c = m(**b), m(**pert)
        # masked: the hidden locus cannot move isoniazid's logit. Unmasked: it can
        assert torch.allclose(on_a[:, INH], on_c[:, INH], atol=1e-6), arm
        assert float((off_a[:, INH] - off_c[:, INH]).abs().max()) > 1e-5, arm
        # and the two regimes are different numbers for the same weights
        assert float((on_a[:, INH] - off_a[:, INH]).abs().max()) > 1e-5, arm
        # rifampicin reads the locus in both: the mask is per (drug, locus)
        assert float((on_a[:, RIF] - on_c[:, RIF]).abs().max()) > 1e-5, arm


def test_dense_the_off_regime_equals_a_model_built_without_a_mask():
    M = _mask()
    b = td._batch()
    plain = _df(None).eval()
    masked = _df(M).eval()
    masked.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        with masked.locus_mask_mode(cf.OFF):
            assert torch.allclose(plain(**b), masked(**b), atol=1e-6)


def test_dense_locus_mask_mode_is_a_no_op_on_an_unmasked_model():
    m = _df(None).eval()
    b = td._batch()
    with torch.no_grad():
        base = m(**b)
        for mode in (cf.FIXED, cf.OFF):
            with m.locus_mask_mode(mode):
                assert torch.equal(base, m(**b)), mode


def test_dense_the_stochastic_model_trains():
    m = _df(_mask(rows=range(len(DRUGS))), p=0.5, seed=2).train()
    m(**td._batch()).sum().backward()
    assert float(m.q_proj.weight.grad.abs().sum()) > 0


def test_dense_config_records_the_policy_only_when_there_is_a_mask():
    plain = _df(None)
    assert "locus_mask_p" not in plain.config and "locus_mask_seed" not in plain.config
    aug = _df(_mask(), p=0.25, seed=8)
    assert aug.config["locus_mask_p"] == 0.25 and aug.config["locus_mask_seed"] == 8
    # a checkpoint config round-trips: the regime is rebuilt with the weights
    assert aug.config["locus_mask"] == _mask().tolist()


# ---- LocusFusion: the in-forward mask ------------------------------------------
def test_lf_the_in_forward_mask_blocks_a_hidden_locus():
    M = _mask1()
    b = td._batch()
    m = _lf(M).eval()
    plain = _lf(None).eval()
    plain.load_state_dict(m.state_dict(), strict=False)
    with torch.no_grad():
        a, c = m(**b), m(**_perturb(b, HIDDEN_LOCUS))
        pa, pc = plain(**b), plain(**_perturb(b, HIDDEN_LOCUS))
    assert torch.allclose(a, c, atol=1e-6)                      # masked: no effect
    assert float((pa - pc).abs().max()) > 1e-5                  # unmasked: an effect


def test_lf_keeps_the_full_locus_axis_so_both_regimes_exist():
    """The difference from `--mask-confounders`, which drops the loci: this
    model still HAS them, so it has an unmasked score. A dropped-axis model has
    no unmasked score at all, which is why only this one can be scored twice."""
    M = _mask1()
    m, plain = _lf(M), _lf(None)
    assert len(m.loci) == len(plain.loci) == 19
    assert sum(p.numel() for p in m.parameters()) == \
        sum(p.numel() for p in plain.parameters())
    b = td._batch()
    m.eval()
    with torch.no_grad():
        with m.locus_mask_mode(cf.FIXED):
            on = m(**b)
        with m.locus_mask_mode(cf.OFF):
            off = m(**b)
    assert float((on - off).abs().max()) > 1e-5


def test_lf_an_all_false_mask_is_the_unmasked_model():
    plain = _lf(None).eval()
    masked = _lf(np.zeros((1, 19), bool)).eval()
    masked.load_state_dict(plain.state_dict(), strict=False)
    b = td._batch()
    with torch.no_grad():
        assert torch.allclose(plain(**b), masked(**b), atol=1e-5)


def test_lf_p0_and_eval_are_the_unmasked_model():
    plain = _lf(None).eval()
    for p in (0.0, 0.5):
        m = _lf(_mask1(), p=p).eval()
        m.load_state_dict(plain.state_dict(), strict=False)
        b = td._batch()
        with torch.no_grad():
            assert torch.allclose(plain(**b), m(**b), atol=1e-6), p
        assert m.hidden_now() is None, p


def test_lf_p1_is_the_fixed_mask_bit_for_bit():
    M = _mask1()
    default, explicit = _lf(M).eval(), _lf(M, p=1.0).eval()
    explicit.load_state_dict(default.state_dict(), strict=True)
    b = td._batch()
    with torch.no_grad():
        assert torch.equal(default(**b), explicit(**b))


def test_lf_stochastic_varies_in_training_and_stays_finite():
    m = _lf(_mask1(), p=0.5, seed=4).train()
    b = td._batch()
    with torch.no_grad():
        outs = [m(**b) for _ in range(12)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])
    assert all(torch.isfinite(o).all() for o in outs)


def test_lf_a_wide_stochastic_mask_never_hides_every_locus():
    """A draw is a subset of the fixed mask, so if the fixed mask leaves a locus
    readable the draw does too, and the readout's softmax always has a key."""
    M = np.zeros((1, 19), bool)
    M[0, :18] = True                                 # 18 of 19 hidden
    m = _lf(M, p=0.9, seed=6).train()
    b = td._batch()
    with torch.no_grad():
        for _ in range(20):
            assert torch.isfinite(m(**b)).all()


def test_lf_an_all_hidden_mask_is_refused():
    try:
        _lf(np.ones((1, 19), bool))
    except ValueError:
        return
    raise AssertionError("a fully hidden row was accepted")


def test_lf_a_bad_mask_shape_is_refused():
    try:
        _lf(np.zeros((2, 19), bool))                 # one drug, two rows
    except ValueError:
        return
    raise AssertionError("a wrong-shaped mask was accepted")


def test_lf_mask_p_without_a_mask_is_refused():
    try:
        _lf(None, p=0.5)
    except ValueError:
        return
    raise AssertionError("locus_mask_p accepted with no mask")


def test_lf_return_attn_is_refused_under_the_mask():
    m = _lf(_mask1()).eval()
    with torch.no_grad():
        try:
            m(**td._batch(), return_attn=True)
        except ValueError:
            pass
        else:
            raise AssertionError("return_attn accepted under the mask")
        # and it still works with the mask switched off
        with m.locus_mask_mode(cf.OFF):
            logits, attn = m(**td._batch(), return_attn=True)
    assert logits.shape[1] == 1 and attn is not None


def test_lf_unmasked_config_is_unchanged():
    """No key appears in an unmasked model's config, so every checkpoint and
    every result JSON written before this change still reads the same."""
    plain = _lf(None)
    assert not {"locus_mask", "locus_mask_p", "locus_mask_seed"} & set(plain.config)
    masked = _lf(_mask1(), p=0.5, seed=3)
    assert masked.config["locus_mask_p"] == 0.5 and masked.config["locus_mask_seed"] == 3


def test_lf_a_multi_drug_mask_is_per_drug():
    """The loop is over output queries, so an 11-output LocusFusion takes a
    (drug, locus) mask too -- the same rule DrugFusion applies."""
    M = np.zeros((2, 19), bool)
    M[0, HIDDEN_LOCUS] = True
    m = _lf(M, drugs=("ISONIAZID", "RIFAMPICIN")).eval()
    b = td._batch()
    with torch.no_grad():
        a, c = m(**b), m(**_perturb(b, HIDDEN_LOCUS))
    assert a.shape[1] == 2
    assert torch.allclose(a[:, 0], c[:, 0], atol=1e-6)
    assert float((a[:, 1] - c[:, 1]).abs().max()) > 1e-5


def test_lf_the_masked_model_trains():
    m = _lf(_mask1(), p=0.5, seed=1).train()
    m(**td._batch()).sum().backward()
    assert float(m.fc_out.weight.grad.abs().sum()) > 0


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
