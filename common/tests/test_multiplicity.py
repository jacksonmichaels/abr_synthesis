"""Tests for common/multiplicity.py.

Hand-checked small examples plus two independent oracles: scipy's
`false_discovery_control` for BH and BY, and the three `holm` implementations
this module replaced (re-stated here verbatim) for Holm. Hochberg is checked
against its defining property -- it rejects exactly the step-up set, which is a
superset of Holm's -- and against a worked example computed by hand below.

Pure numpy/scipy, CPU, runs without pytest like the rest of the suite:

    python common/tests/test_multiplicity.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.multiplicity import (METHODS, adjust, adjust_frame,   # noqa: E402
                                 holm, verdict_flips)

#: the worked example every hand check below uses. m = 5.
#:   p        0.010   0.012   0.030   0.040   0.600
#:   rank i       1       2       3       4       5
P5 = np.array([0.010, 0.012, 0.030, 0.040, 0.600])

#: an unsorted family, to catch an implementation that assumes sorted input
P5_SHUFFLED = np.array([0.040, 0.600, 0.010, 0.030, 0.012])
ORDER = np.array([3, 4, 0, 2, 1])          # P5_SHUFFLED == P5[[2, 4, 0, 3, 1]]


def _close(got, want, tol=1e-12):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = ~(np.isclose(got, want, atol=tol, rtol=0) | (np.isnan(got) & np.isnan(want)))
    assert not bad.any(), f"\n got  {got}\n want {want}\n at   {np.nonzero(bad)[0]}"


# ---- hand-checked arithmetic ---------------------------------------------------
def test_bonferroni_is_m_times_p_clipped():
    # 5 * [.01 .012 .03 .04 .6] = [.05 .06 .15 .20 3.0], last clipped to 1
    _close(adjust(P5, "bonferroni"), [0.05, 0.06, 0.15, 0.20, 1.0])


def test_none_is_the_identity():
    _close(adjust(P5, "none"), P5)
    _close(adjust(P5_SHUFFLED, "none"), P5_SHUFFLED)


def test_holm_by_hand():
    # multipliers 5,4,3,2,1 then a running MAX down the list:
    #   5*.010 = .050                      -> .050
    #   4*.012 = .048  max(.050, .048)     -> .050   (the running max binds)
    #   3*.030 = .090                      -> .090
    #   2*.040 = .080  max(.090, .080)     -> .090   (binds again)
    #   1*.600 = .600                      -> .600
    _close(adjust(P5, "holm"), [0.050, 0.050, 0.090, 0.090, 0.600])


def test_hochberg_by_hand():
    # same multipliers, running MIN swept from the LARGEST p back:
    #   1*.600 = .600                      -> .600
    #   2*.040 = .080  min(.600, .080)     -> .080
    #   3*.030 = .090  min(.080, .090)     -> .080   (the running min binds)
    #   4*.012 = .048                      -> .048
    #   5*.010 = .050  min(.048, .050)     -> .048   (binds again)
    _close(adjust(P5, "hochberg"), [0.048, 0.048, 0.080, 0.080, 0.600])


def test_bh_by_hand():
    # multiplier m/i = 5/1, 5/2, 5/3, 5/4, 5/5, running MIN from the largest p:
    #   5/5*.600 = .600                    -> .600
    #   5/4*.040 = .050                    -> .050
    #   5/3*.030 = .050  min(.050, .050)   -> .050
    #   5/2*.012 = .030                    -> .030
    #   5/1*.010 = .050  min(.030, .050)   -> .030   (the running min binds)
    _close(adjust(P5, "bh"), [0.030, 0.030, 0.050, 0.050, 0.600])


def test_by_is_bh_times_the_harmonic_sum():
    c = 1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5          # 2.283333...
    _close(adjust(P5, "by"), np.minimum(np.array([0.030, 0.030, 0.050, 0.050, 0.600]) * c,
                                        1.0))


def test_hochberg_is_never_larger_than_holm():
    # the defining relation: Hochberg rejects a superset of Holm's rejections
    rs = np.random.default_rng(0)
    for _ in range(200):
        p = rs.random(rs.integers(2, 30))
        h, hb = adjust(p, "holm"), adjust(p, "hochberg")
        assert np.all(hb <= h + 1e-12), (p, h, hb)


def test_bh_is_never_larger_than_holm_or_bonferroni():
    rs = np.random.default_rng(1)
    for _ in range(200):
        p = rs.random(rs.integers(2, 30))
        assert np.all(adjust(p, "bh") <= adjust(p, "holm") + 1e-12)
        assert np.all(adjust(p, "bh") <= adjust(p, "bonferroni") + 1e-12)
        assert np.all(adjust(p, "by") >= adjust(p, "bh") - 1e-12)


# ---- the step-up methods against scipy ----------------------------------------
def test_bh_and_by_match_scipy():
    """scipy.stats.false_discovery_control is the independent oracle for the two
    FDR methods -- the ones whose running minimum is easiest to sweep the wrong
    way."""
    from scipy.stats import false_discovery_control
    rs = np.random.default_rng(2)
    for _ in range(300):
        n = int(rs.integers(1, 40))
        p = rs.random(n) ** rs.choice([1, 2, 4])     # skew some families small
        for ours, theirs in (("bh", "bh"), ("by", "by")):
            _close(adjust(p, ours), false_discovery_control(p, method=theirs), tol=1e-12)


def test_bh_matches_scipy_with_ties_and_zeros():
    from scipy.stats import false_discovery_control
    for p in (np.array([0.02, 0.02, 0.02, 0.9]),
              np.array([0.0, 0.5, 1.0]),
              np.array([1.0, 1.0, 1.0]),
              np.array([0.04, 0.04, 0.04, 0.04, 0.04])):
        _close(adjust(p, "bh"), false_discovery_control(p, method="bh"))
        _close(adjust(p, "by"), false_discovery_control(p, method="by"))


# ---- Holm against the implementations this module replaced --------------------
def _holm_readout(pvals):
    """Verbatim from experiments/*/readout.py before the refactor."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    idx = np.nonzero(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(order) - i) * p[j])
        out[j] = min(running, 1.0)
    return out


def _holm_make_results(ps):
    """Verbatim from models/drugfusion/make_results.py SETUP before the refactor
    (no NaN handling -- that is the one behaviour difference, see the next
    test)."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, ps[j] * (len(ps) - i))
        out[j] = min(1.0, run)
    return out


def test_holm_reproduces_both_old_implementations():
    """The refactor must not move a single published p_holm."""
    rs = np.random.default_rng(3)
    for _ in range(500):
        p = rs.random(rs.integers(1, 40)) ** rs.choice([1, 3])
        _close(holm(p), _holm_readout(p))
        _close(holm(p), _holm_make_results(p))


def test_holm_handles_nan_like_the_readouts_did():
    p = np.array([0.01, np.nan, 0.02, 0.60])
    got = holm(p)
    _close(got, _holm_readout(p))
    # m is 3, not 4: the untestable row does not inflate the family
    _close(got[[0, 2, 3]], adjust(np.array([0.01, 0.02, 0.60]), "holm"))
    assert np.isnan(got[1])


def test_every_method_passes_nan_through_and_excludes_it_from_m():
    p = np.array([0.01, np.nan, 0.02, 0.60])
    for m in METHODS:
        got = adjust(p, m)
        assert np.isnan(got[1]), m
        _close(got[[0, 2, 3]], adjust(p[[0, 2, 3]], m), tol=1e-12)


# ---- order, shape and degenerate families -------------------------------------
def test_order_is_preserved():
    for m in METHODS:
        _close(adjust(P5_SHUFFLED, m), adjust(P5, m)[ORDER])


def test_adjusted_p_is_monotone_in_p():
    rs = np.random.default_rng(4)
    for m in METHODS:
        for _ in range(100):
            p = rs.random(12)
            a = adjust(p, m)
            s = np.argsort(p, kind="stable")
            assert np.all(np.diff(a[s]) >= -1e-12), (m, p)


def test_family_of_one_is_unchanged():
    for m in METHODS:
        _close(adjust([0.031], m), [0.031])


def test_empty_and_all_nan_families():
    for m in METHODS:
        assert adjust([], m).shape == (0,)
        assert np.all(np.isnan(adjust([np.nan, np.nan], m)))


def test_nothing_exceeds_one_or_drops_below_the_raw_p():
    rs = np.random.default_rng(5)
    for m in METHODS:
        for _ in range(100):
            p = rs.random(rs.integers(1, 20))
            a = adjust(p, m)
            assert np.all(a <= 1.0 + 1e-12) and np.all(a >= p - 1e-12), m


def test_unknown_method_raises():
    for bad in ("fdr_bh", "sidak", "Holm", ""):
        try:
            adjust(P5, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should not be accepted")


# ---- the frame and flip helpers ------------------------------------------------
def test_adjust_frame_adds_one_column_per_method_and_copies():
    import pandas as pd
    T = pd.DataFrame({"a": list("vwxyz"), "p": P5})
    out = adjust_frame(T, methods=("holm", "bh", "none"))
    assert list(out.columns) == ["a", "p", "p_holm", "p_bh", "p_none"]
    _close(out.p_holm.to_numpy(), adjust(P5, "holm"))
    assert "p_holm" not in T.columns          # the input frame is untouched
    # the default is the repo default, alone
    assert list(adjust_frame(T).columns) == ["a", "p", "p_holm"]


def test_verdict_flips_counts_against_holm():
    # at alpha = .05 on P5, Holm rejects NOTHING: its smallest adjusted p is
    # exactly .050 and the inequality is strict. Hochberg gets .048 for the same
    # two rows and BH .030, so both reject rows 0 and 1 -- two flips each.
    # Bonferroni's smallest is .050 too, so it also rejects nothing.
    f = verdict_flips(P5, alpha=0.05)
    assert f["holm"] == (0, [])
    assert f["hochberg"] == (2, [0, 1])
    assert f["bh"] == (2, [0, 1])
    assert f["by"] == (0, [])
    assert f["bonferroni"] == (0, [])
    assert f["none"] == (4, [0, 1, 2, 3])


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
