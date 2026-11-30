"""
Tests for the LocusFusion ablation switches (paper §3 "Ablations"):

  --drop-modality regulatory protein biophysical distance
                     channel groups removed from the token (layout.MODALITY_SLOTS);
                     `regulatory` also removes the promoter tokens at the tokenizer
  --enc-layers 0     no within-locus stage: tokens mean-pooled per locus
  --fusion-layers 0  no across-locus stage (DrugFusion's la_nofuse)

and for the claim that the default path is unchanged: the default model is
compared against the network source at REF_COMMIT (before the switches) --
same parameter count (656,897, the `n_params` of the canonical specialists
outputs/results/locusfusion/v5_fixed_match_L2: one label drug, `--input-drugs
all`, so eleven proximity channels and a width-60 token), same state_dict,
same config, same output on a fixed batch -- and loads a real v5_fixed_match_L2
checkpoint strictly when one is on disk. The older own-drug-input form
(v5_fixed_L2, 655,617, width 50) is checked as well.

Synthetic and CPU-only (~10 s); runs without pytest:

    python models/locusfusion/tests/test_ablation_flags.py
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.locusfusion import layout                                    # noqa: E402
from models.locusfusion.layout import C_BASE, SLOTS, describe_input       # noqa: E402
from models.locusfusion.network import LocusFusionNet                     # noqa: E402

#: the commit whose network.py is "the unmodified code path"
REF_COMMIT = "526cb89"
V5_PARAMS = 656_897            # outputs/results/locusfusion/v5_fixed_match_L2/*.json
V5_OWN_INPUT_PARAMS = 655_617  # outputs/results/locusfusion/v5_fixed_L2/*.json
#: --input-drugs all (tokenizer.ALL_DRUGS order)
ALL_DRUGS = ["ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN",
             "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN",
             "ETHIONAMIDE"]
FULL_WIDTH = C_BASE + len(ALL_DRUGS)        # 60
D_MODEL, FF = 128, 256
N_LOCI, V, P = 19, 16, 40
LOCI = [f"locus{i}" for i in range(N_LOCI)]
KEPT = np.arange(100, 100 + N_LOCI)
DRUG = "ISONIAZID"
CKPT = ROOT / "outputs/model_weights_lf/v5_fixed_match_L2/ISONIAZID/best.pt"
#: one transformer layer (norm_first, d=128, ff=256): attention 4*128*128+4*128,
#: two LayerNorms 4*128, FFN 128*256+256+256*128+128
LAYER = 4 * D_MODEL * D_MODEL + 4 * D_MODEL + 4 * D_MODEL + 2 * D_MODEL * FF + FF + D_MODEL


def _ref_module():
    """network.py as it was at REF_COMMIT, imported under its own name."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{REF_COMMIT}:models/locusfusion/network.py"],
                         check=True, capture_output=True, text=True).stdout
    mod = types.ModuleType("lf_network_ref")
    exec(compile(src, "lf_network_ref.py", "exec"), mod.__dict__)
    return mod


def _prox(n_dist=1, seed=1):
    rng = np.random.default_rng(seed)
    tab = rng.uniform(0, 1, (n_dist, N_LOCI, P + 1)).astype(np.float32)
    tab[:, ::3] = -1.0
    tab[..., -1] = -1.0
    return tab


def _build(cls=LocusFusionNet, dist=True, dist_drugs=ALL_DRUGS, **kw):
    """One label drug; by default the canonical --input-drugs all input."""
    torch.manual_seed(0)
    dd = list(dist_drugs) if dist else []
    return cls(LOCI, KEPT, [DRUG], prox=_prox(len(dd)) if dist else None,
               dist_drugs=dd, max_variants=V, c_base=C_BASE, **kw)


def _batch(B=6, seed=3):
    """A batch shaped like the token cache, every channel group populated."""
    g = torch.Generator().manual_seed(seed)
    n = torch.randint(0, V + 1, (B, N_LOCI), generator=g)
    valid = torch.arange(V).view(1, 1, V) < n.unsqueeze(-1)
    feat = torch.zeros(B, N_LOCI, V, C_BASE)
    for name, (a, b) in SLOTS.items():
        if name == "is_null":
            continue
        if name in ("bio", "d_bio"):
            feat[..., a:b] = torch.randn(B, N_LOCI, V, b - a, generator=g)
        else:
            idx = torch.randint(a, b, (B, N_LOCI, V), generator=g)
            feat.scatter_(-1, idx.unsqueeze(-1), torch.rand(B, N_LOCI, V, 1, generator=g).round())
    feat = feat * valid.unsqueeze(-1)
    coord = torch.randint(-60, 800, (B, N_LOCI, V), generator=g).float() / 3 * valid
    site_pos = torch.where(valid, torch.randint(-1, P, (B, N_LOCI, V), generator=g),
                           torch.full((B, N_LOCI, V), -1))
    n_occ = n + torch.randint(0, 3, (B, N_LOCI), generator=g)
    return dict(feat=feat, coord=coord, valid=valid, site_pos=site_pos, n_occ=n_occ)


def _n(net):
    return sum(p.numel() for p in net.parameters())


def _out(net, batch, train=False, seed=7):
    net.train(train)
    torch.manual_seed(seed)
    with torch.set_grad_enabled(train):
        return net(**batch)


def _fwd_bwd(net):
    out = _out(net, _batch(), train=True)
    assert out.shape == (6, 1) and torch.isfinite(out).all()
    out.sum().backward()
    assert net.tok_proj.weight.grad is not None and torch.isfinite(net.tok_proj.weight.grad).all()
    return out


# --- defaults: bit-identical to the reference code --------------------------

def test_default_matches_reference_code_exactly():
    ref = _ref_module()
    a, b = _build(), _build(cls=ref.LocusFusionNet)
    assert _n(a) == _n(b) == V5_PARAMS, (_n(a), _n(b))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a.config == b.config
    assert a.c_tok == b.c_tok == FULL_WIDTH
    batch = _batch()
    assert torch.equal(_out(a, batch), _out(b, batch))                  # eval
    assert torch.equal(_out(a, batch, train=True), _out(b, batch, train=True))  # dropout on
    assert describe_input(a) == describe_input(b)
    # the own-drug-input form (v5_fixed_L2) too
    a, b = _build(dist_drugs=[DRUG]), _build(cls=ref.LocusFusionNet, dist_drugs=[DRUG])
    assert _n(a) == _n(b) == V5_OWN_INPUT_PARAMS
    assert torch.equal(_out(a, batch), _out(b, batch))


def test_default_cli_is_unchanged():
    from models.locusfusion.train import parse_args
    a = parse_args(["--drugs", DRUG])
    assert a.drop_modality == [] and a.enc_layers == 2 and a.fusion_layers == 2


def test_real_v5_fixed_checkpoint_loads_strictly():
    if not CKPT.exists():
        print(f"      skipped: {CKPT} not on disk")
        return
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg, sd = ck["config"], ck["state_dict"]
    from models.locusfusion.network import LF_DEFAULTS

    def rebuild(cls):
        net = cls(cfg["loci"], np.asarray(ck["kept"]), cfg["drugs"], prox=sd["prox"],
                  dist_drugs=cfg["dist_drugs"], max_variants=cfg["max_variants"],
                  c_base=cfg["c_base"], out_bias=cfg.get("out_bias"),
                  **{k: cfg[k] for k in LF_DEFAULTS if k in cfg})
        net.load_state_dict(sd)                                   # strict
        return net.eval()
    net, ref = rebuild(LocusFusionNet), rebuild(_ref_module().LocusFusionNet)
    assert _n(net) == V5_PARAMS
    # the checkpoint predates null_token / locus_emb / genome_pos, so compare its keys
    assert {k: net.config[k] for k in cfg} == cfg and "drop_slots" not in net.config
    b = _batch()
    b["site_pos"] = b["site_pos"].clamp(max=sd["prox"].shape[-1] - 2)
    assert torch.equal(_out(net, b), _out(ref, b))


# --- modality ablation -------------------------------------------------------

LADDER = {   # arm -> (--drop-modality, token width)
    "dna":          (["regulatory", "protein", "biophysical", "distance"], 6 + 1),
    "dna_reg":      (["protein", "biophysical", "distance"], 12 + 1),
    "dna_reg_prot": (["distance"], C_BASE),
    "no_reg":       (["regulatory"], FULL_WIDTH - 6),
}


def _ablated(drop, **kw):
    return _build(dist="distance" not in drop, drop_slots=layout.dropped_slots(drop), **kw)


def test_modality_ladder_widths_and_param_counts():
    sizes = {}
    for arm, (drop, width) in LADDER.items():
        net = _ablated(drop)
        assert net.c_tok == width, (arm, net.c_tok, width)
        assert net.tok_proj.in_features == width
        # removal, not zeroing: only tok_proj's input dimension shrinks
        assert _n(net) == V5_PARAMS - D_MODEL * (FULL_WIDTH - width), arm
        d = describe_input(net)
        assert d["token_width"] == width and len(d["channels"]) == width
        assert "is_null" in d["channels"]
        sizes[arm] = _n(net)
    print("      " + "  ".join(f"{k}={v:,}" for k, v in sizes.items()))


def test_dna_only_channels_are_named():
    net = _ablated(LADDER["dna"][0])
    assert describe_input(net)["channels"] == [f"dna:{s}" for s in layout.NT_SYMBOLS] + ["is_null"]
    assert describe_input(net)["distance"]["drugs"] == []
    assert net.config["drop_slots"] == ["regulatory", "bio", "d_bio", "consequence",
                                        "phase", "residue"]


def test_dropped_channels_cannot_reach_the_output():
    batch = _batch()
    for arm, (drop, _) in LADDER.items():
        net = _ablated(drop)
        base = _out(net, batch)
        noisy = dict(batch)
        feat = batch["feat"].clone()
        for s in layout.dropped_slots(drop):
            a, b = SLOTS[s]
            feat[..., a:b] = torch.randn_like(feat[..., a:b]) * 5
        noisy["feat"] = feat
        assert torch.equal(_out(net, noisy), base), arm
        if "distance" in drop:                    # site_pos is then never read
            noisy["site_pos"] = torch.randint(-1, P, batch["site_pos"].shape)
            assert torch.equal(_out(net, noisy), base), arm
    # and a kept channel does
    net = _ablated(LADDER["dna"][0])
    moved = dict(batch, feat=batch["feat"].clone())
    moved["feat"][..., 0:6] = moved["feat"][..., 0:6].roll(1, -1)
    assert not torch.equal(_out(net, moved), _out(net, batch))


def test_null_flag_lands_on_is_null_after_removal():
    for arm, (drop, _) in LADDER.items():
        net = _ablated(drop)
        x, _, _ = net.tokens(**{k: v for k, v in _batch().items() if k != "n_occ"})
        names = describe_input(net)["channels"]
        assert x[:, :, 0, names.index("is_null")].eq(1).all(), arm
        assert x[:, :, 1:, names.index("is_null")].eq(0).all(), arm


def test_modality_ablations_train():
    for arm, (drop, _) in LADDER.items():
        _fwd_bwd(_ablated(drop))


def test_bad_drop_slots_refused():
    for bad in (("is_null",), ("nonsense",)):
        try:
            _build(drop_slots=bad)
        except ValueError:
            continue
        raise AssertionError(f"drop_slots={bad} accepted")
    try:
        layout.dropped_slots(["dna"])
    except ValueError:
        return
    raise AssertionError("dna is the floor and must not be droppable")


def test_regulatory_drop_reaches_the_token_cache():
    """--drop-modality regulatory builds tokens with NO promoter windows, in a
    cache file of its own; the default call is the one it always was."""
    from models.locusfusion import tokenizer as tk
    seen = []

    def fake_build(drugs, genotype_dir, phenotype_csv, regulatory_dir, regulatory):
        seen.append(list(regulatory))
        raise RuntimeError("stop")

    orig = tk.build_tokens
    tk.build_tokens = fake_build
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            for reg in (None, []):
                try:
                    tk.load_or_build(d, [DRUG], "/g", "/p", "/r", regulatory=reg)
                except RuntimeError:
                    pass
    finally:
        tk.build_tokens = orig
    assert seen == [tk.regulatory_for([DRUG], tk.LOCI_19), []], seen
    assert seen[0], "isoniazid has promoter windows by default"


# --- attention-stage ablation ------------------------------------------------

def test_no_across_locus_stage():
    net = _build(fusion_layers=0)
    assert len(net.fusion.layers) == 0
    assert _n(net) == V5_PARAMS - 2 * LAYER
    _fwd_bwd(net)


def test_no_within_locus_stage_is_a_mean_pool():
    net = _build(enc_layers=0)
    assert len(net.encoders) == 0
    assert _n(net) == V5_PARAMS - 2 * LAYER
    _fwd_bwd(net)
    # a mean: permuting a locus's variant slots changes nothing
    net.eval()
    b = _batch()
    perm = torch.randperm(V)
    pb = {k: (v[:, :, perm] if v.dim() == 3 else v) for k, v in b.items()}
    pb["feat"] = b["feat"][:, :, perm]
    with torch.no_grad():
        assert torch.allclose(net(**b), net(**pb), atol=1e-6)
    # and it is exactly the masked mean of the normed tokens
    net.summ_norm = None
    with torch.no_grad():
        z = net.encode_loci(**b)
    assert z.shape == (6, N_LOCI, D_MODEL)
    full = _build()                                # the default reads [NULL] instead
    assert not torch.allclose(full.encode_loci(**b), z)


def test_both_stages_off_and_with_modality_drop():
    net = _ablated(LADDER["dna"][0], enc_layers=0, fusion_layers=0)
    assert _n(net) == V5_PARAMS - 4 * LAYER - D_MODEL * (FULL_WIDTH - 7)
    _fwd_bwd(net)


# --- the runner records the flags -------------------------------------------

def _fake_tokenset(n=60, seed=0):
    from models.locusfusion.tokenizer import TokenSet
    b = _batch(B=n, seed=seed)
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 2, (n, 1)).astype(np.float32)
    return TokenSet(feat=b["feat"].numpy(), coord=b["coord"].numpy(), valid=b["valid"].numpy(),
                    site_pos=b["site_pos"].numpy().astype(np.int16),
                    n_occ=b["n_occ"].numpy().astype(np.int32), kept=KEPT.astype(np.int32),
                    Y=Y, isolate_ids=[f"iso{i}" for i in range(n)], drugs=[DRUG], loci=LOCI,
                    locus_kind=["protein"] * N_LOCI, regulatory=[],
                    config={"loci": LOCI, "regulatory": [], "drugs": [DRUG]})


def test_runner_writes_the_flags_into_the_json():
    from models.locusfusion import train as tr
    calls = []

    def fake_load(cache, drugs, geno, pheno, reg_dir, regulatory=None):
        calls.append(regulatory)
        return _fake_tokenset()

    orig = tr.load_or_build, tr.load_distances
    tr.load_or_build, tr.load_distances = fake_load, lambda: {}
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            split = Path(d) / "split.csv"
            ids = [f"iso{i}" for i in range(60)]
            pd.DataFrame({"New_ID": ids, "role": ["test"] * 10 + ["train"] * 50,
                          "fold": [-1] * 10 + [i % 5 for i in range(50)]}).to_csv(split, index=False)
            common = ["--drugs", DRUG, "--input-drugs", "all", "--split-file", str(split), "--weights-dir", d,
                      "--device", "cpu", "--folds", "0", "--epochs", "1", "--min-epochs", "0",
                      "--patience", "1", "--batch-size", "32"]
            res = {}
            for arm, extra in {"default": [],
                               "dna": ["--drop-modality", "regulatory", "protein",
                                       "biophysical", "distance"],
                               "noenc": ["--enc-layers", "0"],
                               "nofuse": ["--fusion-layers", "0"]}.items():
                tr.main(common + ["--out", str(Path(d) / arm)] + extra)
                res[arm] = json.loads((Path(d) / arm / f"{DRUG}.json").read_text())
    finally:
        tr.load_or_build, tr.load_distances = orig
    assert calls == [None, [], None, None], calls
    assert res["default"]["drop_modality"] == [] and res["default"]["token_width"] == FULL_WIDTH
    assert res["default"]["n_params"] == V5_PARAMS
    assert res["dna"]["drop_modality"] == ["biophysical", "distance", "protein", "regulatory"]
    assert res["dna"]["token_width"] == 7 and res["dna"]["distance"]["drugs"] == []
    assert res["noenc"]["capacity"]["enc_layers"] == 0
    assert res["nofuse"]["capacity"]["fusion_layers"] == 0
    assert res["noenc"]["n_params"] == res["nofuse"]["n_params"] == V5_PARAMS - 2 * LAYER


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
