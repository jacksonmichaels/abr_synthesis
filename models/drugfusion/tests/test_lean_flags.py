"""
Tests for the two tower flags added for `experiments/lean_ablations/`:

  --locus-emb none        no per-locus vector on the variant tokens
  --genome-pos post_film  a locus-level genome position, added to the locus
                          vectors after DrugFusion's FiLM, before stage 2

and for the claim that the default path is unchanged: the default model has the
parameters of the canonical checkpoint (`df_Z_LEAN_L2`, 870,401) and loads it
strictly.

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_lean_flags.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402
from models.drugfusion import representations as reps                    # noqa: E402
from models.drugfusion.network import DrugFusionNet                      # noqa: E402
from models.locusfusion.network import (LF_DEFAULTS, LocusFusionNet,     # noqa: E402
                                        genome_pos_features)

#: the canonical model's flags: A3, no distance channels, shared locus encoder,
#: no keyed summary norm
LEAN = dict(locus_encoder="shared", summary_norm="none")
LEAN_PARAMS = 870_401
D = LF_DEFAULTS["d_model"]
#: 19 synthetic loci spread round the chromosome, alternating strand
POS = [[200_000.0 * i + 1_234.0, 1.0 if i % 2 else -1.0] for i in range(19)]
CKPT = ROOT / "outputs/model_weights_df/df_Z_LEAN_L2/MULTIDRUG/best.pt"


def _lean(arm="A3", **kw):
    """The canonical configuration on the synthetic loci (no distance channels)."""
    feats = reps.build("genes_dense", ft.DRUGS)
    torch.manual_seed(0)
    return DrugFusionNet(td.LOCI, td.KEPT, ft.DRUGS, feats, arm=arm, prox=None,
                         dist_drugs=(), **{**LEAN, **kw})


def _n(net):
    return sum(p.numel() for p in net.parameters())


def _out(net, **kw):
    net.eval()
    with torch.no_grad():
        return net(**td._batch(**kw))


# ---- the default path -----------------------------------------------------------
def test_the_default_lean_model_has_the_canonical_parameter_count():
    assert _n(_lean()) == LEAN_PARAMS


def test_the_defaults_are_the_old_behaviour():
    assert LF_DEFAULTS["locus_emb"] == "token" and LF_DEFAULTS["genome_pos"] == "none"
    net = _lean()
    assert net.geno.locus_emb is not None
    assert not hasattr(net.geno, "genome_pos_proj")
    assert "genome_pos_feat" not in net.state_dict()


def test_the_canonical_checkpoint_still_loads_strictly():
    if not CKPT.exists():
        print("      (skipped: no df_Z_LEAN_L2 checkpoint on this machine)")
        return
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    net = _lean()
    own = net.state_dict()
    assert set(own) == set(sd), set(own) ^ set(sd)
    # the synthetic loci and `kept` differ from the real ones only in VALUES
    assert all(own[k].shape == sd[k].shape for k in sd)
    net.load_state_dict(sd, strict=True)


# ---- --locus-emb none -------------------------------------------------------------
def test_no_locus_emb_removes_exactly_one_table():
    for null in ("projected", "codebook"):
        a, b = _lean(null_token=null), _lean(null_token=null, locus_emb="none")
        assert _n(a) - _n(b) == 19 * D
        assert b.geno.locus_emb is None
        assert not any(k.startswith("geno.locus_emb") for k in b.state_dict())


def test_no_locus_emb_equals_a_zeroed_table():
    for null in ("projected", "codebook"):
        a, b = _lean(null_token=null), _lean(null_token=null, locus_emb="none")
        sd = {k: v for k, v in a.state_dict().items() if not k.startswith("geno.locus_emb")}
        b.load_state_dict(sd, strict=True)
        with torch.no_grad():
            a.geno.locus_emb.weight.zero_()
        assert torch.equal(_out(a), _out(b))


def test_no_locus_emb_changes_the_output_of_a_trained_table():
    a = _lean()
    before = _out(a)
    with torch.no_grad():
        a.geno.locus_emb.weight.normal_()
    assert not torch.allclose(before, _out(a))


def test_the_null_token_still_names_its_locus_without_locus_emb():
    net = _lean(locus_emb="none", null_token="codebook")
    out = _out(net)
    with torch.no_grad():
        net.geno.null_emb.weight.normal_()
    assert not torch.allclose(out, _out(net))


def test_a_bad_value_is_refused():
    for kw in (dict(locus_emb="null"), dict(genome_pos="pre_film")):
        try:
            _lean(**kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} was accepted")


# ---- --genome-pos -----------------------------------------------------------------
def test_genome_pos_features_shape_range_and_strand():
    f = genome_pos_features(POS, 32)
    assert f.shape == (19, 33) and f.dtype == torch.float32
    assert float(f[:, :32].abs().max()) <= 1.0 + 1e-6
    assert torch.equal(f[:, 32], torch.tensor([p[1] for p in POS]))
    assert len({tuple(r.tolist()) for r in f}) == 19


def test_genome_pos_is_periodic_in_one_turn_at_the_longest_wavelength():
    from models.locusfusion.network import GENOME_LENGTH
    a = genome_pos_features([[0.0, 1.0]], 32)
    b = genome_pos_features([[GENOME_LENGTH, 1.0]], 32)
    # the last sine / cosine pair has wavelength = the chromosome
    assert torch.allclose(a[0, [15, 31]], b[0, [15, 31]], atol=1e-4)


def test_the_shuffled_control_is_a_permutation_with_no_fixed_identity():
    f, s = genome_pos_features(POS, 32), genome_pos_features(POS, 32, shuffle=True)
    assert sorted(map(tuple, f.tolist())) == sorted(map(tuple, s.tolist()))
    assert not torch.equal(f, s)


def test_genome_pos_adds_one_linear_layer():
    a, b = _lean(), _lean(genome_pos="post_film", locus_pos=POS)
    assert _n(b) - _n(a) == (32 + 1) * D + D


def test_genome_pos_starts_as_the_model_without_it():
    a, b = _lean(), _lean(genome_pos="post_film", locus_pos=POS)
    sd = {k: v for k, v in b.state_dict().items() if "genome_pos" not in k}
    a.load_state_dict(sd, strict=True)
    assert torch.equal(_out(a), _out(b))


def test_genome_pos_changes_the_output_once_trained_and_gets_a_gradient():
    net = _lean(genome_pos="post_film", locus_pos=POS)
    before = _out(net)
    net.train()
    net(**td._batch()).sum().backward()
    g = net.geno.genome_pos_proj.weight.grad
    assert g is not None and float(g.abs().sum()) > 0
    with torch.no_grad():
        net.geno.genome_pos_proj.weight.normal_(std=0.5)
    assert not torch.allclose(before, _out(net))


def test_genome_pos_enters_after_the_film():
    """The position is added to what `fuse` is handed. With the FiLM scale set
    to -1 (gamma = -1, beta = 0) the drug zeroes every locus vector, so what
    reaches stage 2 is the position alone and the logits stop depending on the
    isolate; a position added BEFORE the FiLM would be zeroed with it and a
    change to the position weights could not move the output."""
    net = _lean(genome_pos="post_film", locus_pos=POS)
    with torch.no_grad():
        net.film.weight.zero_()
        net.film.bias.zero_()
        net.film.bias[:D] = -1.0
        net.geno.genome_pos_proj.weight.normal_(std=0.5)
    out = _out(net)
    assert torch.allclose(out[0], out[1], atol=1e-5), "isolate still visible"
    with torch.no_grad():
        net.geno.genome_pos_proj.weight.normal_(std=0.5)
    assert not torch.allclose(out, _out(net))


def test_genome_pos_is_refused_on_the_arm_with_no_across_locus_stage():
    try:
        _lean(arm="A6", fusion_layers=0, genome_pos="post_film", locus_pos=POS)
    except ValueError:
        return
    raise AssertionError("A6 accepted genome_pos")


def test_a_model_rebuilt_from_its_config_gets_the_positions_from_the_state_dict():
    net = _lean(genome_pos="post_film", locus_pos=POS)
    cfg = net.config
    assert cfg["genome_pos"] == "post_film" and cfg["locus_emb"] == "token"
    assert np.allclose(cfg["locus_pos"], POS)
    cap = {k: cfg[k] for k in LF_DEFAULTS}                 # as vector_probe rebuilds
    feats = reps.build("genes_dense", ft.DRUGS)
    twin = DrugFusionNet(td.LOCI, td.KEPT, ft.DRUGS, feats, arm="A3", prox=None,
                         dist_drugs=(), **cap)
    assert float(twin.geno.genome_pos_feat.abs().sum()) == 0.0
    twin.load_state_dict(net.state_dict(), strict=True)
    assert torch.equal(twin.geno.genome_pos_feat, net.geno.genome_pos_feat)


def test_plain_locusfusion_takes_both_flags():
    torch.manual_seed(0)
    net = LocusFusionNet(td.LOCI, td.KEPT, ft.DRUGS, locus_emb="none",
                         genome_pos="post_film", locus_pos=POS, **LEAN)
    net.eval()
    with torch.no_grad():
        out = net(**td._batch(B=3))
    assert out.shape == (3, len(ft.DRUGS)) and torch.isfinite(out).all()


# ---- the seven arms of experiments/lean_ablations ----------------------------------
ARMS = {
    "la_codebook":          (dict(null_token="codebook"), LEAN_PARAMS),
    "la_nolocemb":          (dict(locus_emb="none"), LEAN_PARAMS - 19 * D),
    "la_codebook_nolocemb": (dict(null_token="codebook", locus_emb="none"),
                             LEAN_PARAMS - 19 * D),
    "la_nofuse":            (dict(fusion_layers=0), None),
    "la_noenc":             (dict(drug_encoder=0), LEAN_PARAMS - 132_480),
    "la_nofuse_noenc":      (dict(fusion_layers=0, drug_encoder=0), None),
    "la_genomepos":         (dict(genome_pos="post_film", locus_pos=POS),
                             LEAN_PARAMS + 33 * D + D),
}


def test_every_arm_builds_scores_and_has_the_expected_size():
    sizes = {}
    for name, (kw, want) in ARMS.items():
        net = _lean(**kw)
        sizes[name] = _n(net)
        out = _out(net, B=4)
        assert out.shape == (4, len(ft.DRUGS)) and torch.isfinite(out).all(), name
        if want is not None:
            assert sizes[name] == want, (name, sizes[name], want)
    # the two removals are additive
    assert (LEAN_PARAMS - sizes["la_nofuse_noenc"]
            == (LEAN_PARAMS - sizes["la_nofuse"]) + (LEAN_PARAMS - sizes["la_noenc"]))
    print("      " + "  ".join(f"{k}={v:,}" for k, v in sizes.items()))


def test_the_cli_carries_both_flags():
    from models.drugfusion.train import parse_args
    a = parse_args(["--drugs", "all", "--locus-emb", "none", "--genome-pos", "post_film"])
    assert a.locus_emb == "none" and a.genome_pos == "post_film"
    d = parse_args(["--drugs", "all"])
    assert d.locus_emb == "token" and d.genome_pos == "none"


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
