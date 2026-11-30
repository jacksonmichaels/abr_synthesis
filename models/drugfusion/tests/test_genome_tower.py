"""
Tests for the drug-latent read (arm A6) and DrugFusion on the GenomeFusion tower.

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_genome_tower.py
"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.drugfusion import features as ft                             # noqa: E402
from models.drugfusion import representations as reps                    # noqa: E402
from models.drugfusion.network import SPARSE_ARMS, DrugFusionNet         # noqa: E402
from models.genomefusion.layout import C_BASE, N_NULL_STATS             # noqa: E402
from models.genomefusion.network import GenomeFusionNet                  # noqa: E402
from models.locusfusion.network import LocusFusionNet                    # noqa: E402

DRUGS = list(ft.DRUGS)
N_LOCI, N_FEAT, D = 40, 10, 32
SMALL = dict(d_model=D, nhead=4, enc_dim_ff=64, fusion_dim_ff=64, hidden=64)


# ---- synthetic packed batches ------------------------------------------------
def _isolates(n=9, seed=0):
    """Per isolate: {locus: n_tokens}. Isolate 0 changes nothing at all."""
    rng = np.random.default_rng(seed)
    out = [{}]
    for _ in range(n - 1):
        k = int(rng.integers(1, 12))
        loci = np.sort(rng.choice(N_LOCI, k, replace=False))
        out.append({int(lo): int(rng.integers(0, 6)) for lo in loci})
    return out


def _token_bank(isolates, seed=1):
    """Fixed token features per (isolate, locus), so a batch is a pure gather."""
    g = torch.Generator().manual_seed(seed)
    bank = []
    for iso in isolates:
        bank.append({lo: (torch.rand(n, C_BASE, generator=g),
                          torch.rand(n, generator=g) * 500,
                          torch.rand(N_NULL_STATS, generator=g))
                     for lo, n in iso.items()})
    return bank


def _pack(bank, rows):
    """The dict BatchBuilder.build returns, for the isolates in `rows`."""
    feat, coord, tok_pair, pair_bi, pair_slot, pair_lid, stats, pair_n = ([] for _ in range(8))
    p = 0
    for bi, r in enumerate(rows):
        for slot, (lo, (f, c, st)) in enumerate(sorted(bank[r].items())):
            feat.append(f)
            coord.append(c)
            tok_pair += [p] * len(f)
            pair_bi.append(bi)
            pair_slot.append(slot + 1)
            pair_lid.append(lo)
            stats.append(st)
            pair_n.append(len(f))
            p += 1
    lng = lambda a: torch.as_tensor(a, dtype=torch.long)                 # noqa: E731
    return {"B": len(rows), "P": p,
            "Lmax": max([len(bank[r]) for r in rows] + [0]) + 1,
            "tok_feat": torch.cat(feat) if feat else torch.zeros(0, C_BASE),
            "tok_coord": torch.cat(coord) if coord else torch.zeros(0),
            "tok_pair": lng(tok_pair), "pair_bi": lng(pair_bi), "pair_slot": lng(pair_slot),
            "pair_lid": lng(pair_lid),
            "pair_stats": torch.stack(stats) if stats else torch.zeros(0, N_NULL_STATS),
            "pair_n": lng(pair_n)}


def _tower(drugs=DRUGS, **kw):
    rs = np.random.RandomState(0)
    feats = rs.rand(N_LOCI, N_FEAT).astype(np.float32)
    reg = np.full(N_LOCI, -1, np.int64)
    reg[:5] = np.arange(5, 10)
    torch.manual_seed(0)
    return GenomeFusionNet(feats, drugs, c_tok=C_BASE, regulated_lid=reg, **{**SMALL, **kw})


def _df(arm, **kw):
    feats = reps.build("onehot" if arm == "A0" else "genes_dense", DRUGS)
    tower = _tower(**({"fusion_layers": 0} if arm == "A6" else {}))
    torch.manual_seed(0)
    return DrugFusionNet(None, None, DRUGS, feats, arm=arm, tower=tower, **kw)


def _old_gf_forward(m, b):
    """GenomeFusionNet.forward as it was before the split into stages."""
    B, Lmax, d = b["B"], b["Lmax"], m.d_model
    pair_vec = m.encode_pairs(b)
    fused = torch.zeros(B, Lmax, d)
    lvalid = torch.zeros(B, Lmax, dtype=torch.bool)
    fused[:, 0] = m.reference
    lvalid[:, 0] = True
    if b["P"]:
        fused[b["pair_bi"], b["pair_slot"]] = pair_vec
        lvalid[b["pair_bi"], b["pair_slot"]] = True
    fused = m.summ_norm(fused) * lvalid.unsqueeze(-1)
    pad = ~lvalid
    fused = m.fusion(fused, src_key_padding_mask=pad)
    q = m.drug_queries.unsqueeze(0).expand(B, -1, -1)
    pooled, _ = m.pool_attn(q, fused, fused, key_padding_mask=pad, need_weights=False)
    return m.fc_out(F.relu(m.fc1(m.norm(pooled)))).squeeze(-1)


BANK = _token_bank(_isolates())
ROWS = list(range(len(BANK)))


# ---- the towers ----------------------------------------------------------------
def test_genomefusion_split_forward_is_the_old_forward():
    m = _tower()
    b = _pack(BANK, ROWS)
    for mode in (m.eval, m.train):
        mode()
        torch.manual_seed(5)
        new = m(b)
        torch.manual_seed(5)
        old = _old_gf_forward(m, b)
        assert torch.equal(new, old), float((new - old).abs().max())


def test_genomefusion_runs_with_no_across_locus_stage():
    m = _tower(fusion_layers=0).eval()
    with torch.no_grad():
        out = m(_pack(BANK, ROWS))
    assert out.shape == (len(ROWS), len(DRUGS)) and torch.isfinite(out).all()
    assert not len(m.fusion.layers)


def test_locusfusion_runs_with_no_across_locus_stage():
    loci = [f"g{i}" for i in range(19)]
    torch.manual_seed(0)
    m = LocusFusionNet(loci, np.full(19, 100), DRUGS, fusion_layers=0, **{
        k: v for k, v in SMALL.items() if k != "fusion_dim_ff"}).eval()
    z = torch.rand(3, 19, D)
    assert m.fuse(z) is z
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        out = m(torch.rand(3, 19, 16, 49, generator=g), torch.rand(3, 19, 16, generator=g),
                torch.rand(3, 19, 16, generator=g) > 0.4,
                torch.randint(-1, 50, (3, 19, 16), generator=g),
                torch.randint(0, 80, (3, 19), generator=g))
    assert out.shape == (3, len(DRUGS)) and torch.isfinite(out).all()


def test_locusfusion_readout_is_score_of_attend():
    loci = [f"g{i}" for i in range(19)]
    torch.manual_seed(0)
    m = LocusFusionNet(loci, np.full(19, 100), DRUGS, **{
        k: v for k, v in SMALL.items()}).eval()
    fused, q = torch.rand(4, 19, D), torch.rand(4, 3, D)
    with torch.no_grad():
        assert torch.equal(m.readout(fused, q), m.score(m.attend(fused, q)))


# ---- DrugFusion on the sparse tower ----------------------------------------------
def test_every_sparse_arm_scores_one_logit_per_pair_and_trains():
    for arm in SPARSE_ARMS:
        m = _df(arm)
        out = m(batch=_pack(BANK, ROWS))
        assert out.shape == (len(ROWS), len(DRUGS)), arm
        assert torch.isfinite(out).all(), arm
        out.sum().backward()
        g = [p.grad for p in m.drug_tower.parameters() if p.grad is not None]
        assert g and any(float(x.abs().sum()) > 0 for x in g), arm
        assert float(m.geno.tok_proj.weight.grad.abs().sum()) > 0, arm


def test_sparse_subset_of_drugs_scores_as_the_full_pass():
    idx = torch.tensor([7, 2, 0])
    for arm in SPARSE_ARMS:
        m = _df(arm).eval()
        if arm in ("A3", "A6"):                    # a live FiLM, not its zero init
            torch.nn.init.normal_(m.film.weight, std=0.05)
        b = _pack(BANK, ROWS)
        with torch.no_grad():
            full, sub = m(batch=b), m(batch=b, drug_idx=idx)
        torch.testing.assert_close(full[:, idx], sub, rtol=1e-4, atol=1e-5)


def test_an_isolates_logits_do_not_depend_on_its_batch():
    """Padding must be inert: the same isolate alone and beside wider ones."""
    for arm in SPARSE_ARMS:
        m = _df(arm).eval()
        if arm in ("A3", "A6"):
            torch.nn.init.normal_(m.film.weight, std=0.05)
            torch.nn.init.normal_(m.film.bias, std=0.05)
        with torch.no_grad():
            full = m(batch=_pack(BANK, ROWS))
            for r in (0, 3, len(ROWS) - 1):
                one = m(batch=_pack(BANK, [r]))
                torch.testing.assert_close(full[r:r + 1], one, rtol=1e-4, atol=1e-5)


def test_an_isolate_with_no_active_locus_is_scored_from_the_reference_token():
    for arm in SPARSE_ARMS:
        m = _df(arm).eval()
        with torch.no_grad():
            out = m(batch=_pack(BANK, [0]))
        assert out.shape == (1, len(DRUGS)) and torch.isfinite(out).all(), arm


def test_fixed_locus_arms_are_refused_on_the_sparse_tower():
    feats = reps.build("genes_dense", DRUGS)
    for arm in ("A1", "A4", "A5"):
        try:
            DrugFusionNet(None, None, DRUGS, feats, arm=arm, tower=_tower())
        except ValueError:
            continue
        raise AssertionError(f"{arm} was built on the GenomeFusion tower")


# ---- arm A6 ------------------------------------------------------------------------
def _lf_net(arm, **kw):
    loci = [f"g{i}" for i in range(19)]
    feats = reps.build("genes_dense", DRUGS)
    torch.manual_seed(0)
    return DrugFusionNet(loci, np.full(19, 100, np.int32), DRUGS, feats, arm=arm, **kw)


def _lf_batch(B=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return dict(feat=torch.rand(B, 19, 16, 49, generator=g),
                coord=torch.rand(B, 19, 16, generator=g) * 100,
                valid=torch.rand(B, 19, 16, generator=g) > 0.4,
                site_pos=torch.randint(-1, 50, (B, 19, 16), generator=g),
                n_occ=torch.randint(0, 80, (B, 19), generator=g))


def test_a6_never_runs_the_across_locus_stage():
    m = _lf_net("A6", fusion_layers=0).eval()
    assert not len(m.geno.fusion.layers)
    called = []
    m.geno.fuse = lambda *a, **k: called.append(1)
    with torch.no_grad():
        out = m(**_lf_batch())
    assert out.shape == (5, len(DRUGS)) and not called


def test_a6_with_one_latent_and_no_mixing_is_a3_without_stage_2():
    """The ladder's bottom rung: A6(n_latents=1, latent_layers=0) is A3 with
    fusion_layers=0, up to the one learned query offset."""
    a3 = _lf_net("A3", fusion_layers=0).eval()
    a6 = _lf_net("A6", fusion_layers=0, n_latents=1, latent_layers=0).eval()
    assert a6.lat_mix is None
    own = {k: v for k, v in a3.state_dict().items()}
    missing, unexpected = a6.load_state_dict(own, strict=False)
    assert missing == ["lat_slots"] and not unexpected
    with torch.no_grad():
        a6.lat_slots.zero_()
        for mod in (a3, a6):
            torch.nn.init.normal_(mod.film.weight, std=0.05)
        a6.film.load_state_dict(a3.film.state_dict())
        x = _lf_batch()
        torch.testing.assert_close(a3(**x), a6(**x), rtol=1e-4, atol=1e-5)


def test_a6_latents_get_gradient_and_differ():
    m = _lf_net("A6", fusion_layers=0)
    m(**_lf_batch()).sum().backward()
    assert float(m.lat_slots.grad.abs().sum()) > 0
    assert m.lat_slots.shape == (8, m.d_model)
    assert float(torch.pdist(m.lat_slots.detach()).min()) > 0


def test_a6_parameter_count_is_below_a3s():
    """Two fusion layers go; one latent layer and eight offsets come in."""
    n = lambda m: sum(p.numel() for p in m.parameters())                 # noqa: E731
    assert n(_lf_net("A6", fusion_layers=0)) < n(_lf_net("A3"))


# ---- the runner ------------------------------------------------------------------
def test_both_runners_read_labels_on_the_repo_convention():
    # R=0 / S=1 / -1 missing, so sigmoid is P(susceptible) and the shared
    # `_metrics` reads it correctly. GenomeFusion encoded R=1 until 2026-11-22;
    # the adapter flipped it then and must not flip it now.
    import pandas as pd
    from models.genomefusion.data import LABEL_CONVENTION, Labels
    assert LABEL_CONVENTION == "R=0/S=1"

    class _Store:                       # Labels needs ids and len() only
        ids = ["a", "b", "c"]

        def __len__(self):
            return len(self.ids)

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "ph.csv"
        pd.DataFrame({"New_ID": ["a", "b", "c"],
                      "ISONIAZID": ["R", "S", None]}).to_csv(csv, index=False)
        Y = Labels(_Store(), ["ISONIAZID"], str(csv)).Y
    assert Y[:, 0].tolist() == [0, 1, -1]


class _FakeGenomeData:
    """GenomeData's surface over the synthetic bank, labels tied to one locus."""

    def __init__(self, n=160, seed=3):
        isolates = _isolates(n, seed)
        self.bank = _token_bank(isolates, seed)
        marker = np.array([7 in iso for iso in isolates])
        Y = np.where(marker[:, None], 0, 1).repeat(len(DRUGS), 1).astype(np.int8)
        Y[::7, 1] = -1                                     # some missing pairs
        self.Y, self.ids = Y, [f"iso{i}" for i in range(n)]
        self.n_active = np.array([len(i) for i in isolates])
        idx = np.arange(n)
        self.train_idx, self.test_idx = idx[: n * 3 // 4], idx[n * 3 // 4:]
        self.folds = [(self.train_idx[20:], self.train_idx[:20])]

    def batch(self, idx):
        return _pack(self.bank, [int(i) for i in idx])

    def train_batches(self, idx, batch_size, rng):
        from models.genomefusion.data import length_grouped_batches
        return length_grouped_batches(self.n_active, np.asarray(idx), batch_size, rng,
                                      locus_budget=4096)

    def eval_batches(self, idx):
        from models.genomefusion.data import budget_batches
        return budget_batches(self.n_active, np.asarray(idx), 16, 4096)


def test_train_fold_learns_and_predict_keeps_row_order():
    from common.training.multidrug import _alpha_matrix
    from models.drugfusion import train_genome as tg
    # the label is "locus 7 is active", so the read has to find one locus by its
    # identity. lr 1e-3 (8x the protocol's) keeps it to seconds; at 3e-3 the arm
    # collapses to a constant output, which is the test's lr and not the model.
    data = _FakeGenomeData(n=240)
    data.folds = [(data.train_idx[60:], data.train_idx[:60])]
    m = _df("A6")
    args = types.SimpleNamespace(seed=0, lr=1e-3, weight_decay=0.0, patience=100,
                                 min_delta=1e-4, min_epochs=0, epochs=36, batch_size=16,
                                 device="cpu")
    tr, va = data.folds[0]
    alpha = _alpha_matrix(data.Y, data.train_idx, len(DRUGS))
    best_epoch, hist, cut = tg.train_fold(m, data, alpha, tr, va, args, 0)
    assert cut is None and len(hist["val_auc"]) == 36
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert max(hist["val_auc"]) > 0.9, max(hist["val_auc"])
    # row order: a shuffled index list scores as the sorted one, permuted back
    order = np.random.default_rng(0).permutation(data.test_idx)
    a = tg.predict(m, data, data.test_idx)
    b = tg.predict(m, data, order)
    pos = {int(r): i for i, r in enumerate(data.test_idx)}
    np.testing.assert_allclose(a[[pos[int(r)] for r in order]], b, rtol=1e-4, atol=1e-5)


def test_the_wall_clock_budget_stops_cleanly():
    from common.training.multidrug import _alpha_matrix
    from models.drugfusion import train_genome as tg
    data = _FakeGenomeData(n=60)
    m = _df("A2")
    args = types.SimpleNamespace(seed=0, lr=None, weight_decay=0.0, patience=30,
                                 min_delta=1e-4, min_epochs=0, epochs=50, batch_size=16,
                                 device="cpu")
    tr, va = data.folds[0]
    alpha = _alpha_matrix(data.Y, data.train_idx, len(DRUGS))
    _, hist, cut = tg.train_fold(m, data, alpha, tr, va, args, 0, deadline=1.0)
    assert cut and not hist["val_auc"]


def _run_standalone():
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"  ok   {name}")
        except Exception as e:                              # noqa: BLE001
            fails += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{'FAILED' if fails else 'all tests passed'} ({fails} failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
