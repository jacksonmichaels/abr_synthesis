"""
Tests for the confound mask (modalities/confound.py) and its three users:
DrugFusion's `locus_mask` on both towers, GenomeFusion's `confound_loci`, and
LocusFusion's locus-axis subset.

Synthetic and CPU-only; runs without pytest, like the rest of the suite:

    python models/drugfusion/tests/test_confound_mask.py
"""
import copy
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
import test_genome_tower as tg                                           # noqa: E402
from common import bigtb as tb                                           # noqa: E402
from modalities import confound as cf                                    # noqa: E402
from modalities.loader import LOCI_19                                    # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402

DRUGS = list(ft.DRUGS)
INH, RIF = DRUGS.index("ISONIAZID"), DRUGS.index("RIFAMPICIN")


# ---- the rule ------------------------------------------------------------------
def test_another_drugs_gene_is_hidden_and_the_drugs_own_is_not():
    bad = cf.confound_genes("ISONIAZID")
    assert "rpoB" in bad and "pncA" in bad and "gyrA" in bad
    assert not bad & {"katG", "inhA", "fabG1", "ahpC"}
    # a gene of a drug we do not model is still another drug's resistance gene
    assert "atpE" in bad and "ddn" in bad


def test_a_shared_gene_is_hidden_from_neither_owner():
    for d in ("KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "STREPTOMYCIN"):
        assert "rrs" not in cf.confound_genes(d)
    assert "inhA" not in cf.confound_genes("ETHIONAMIDE")
    assert "katG" in cf.confound_genes("ETHIONAMIDE")
    # tier-2 tolerance genes: kept by a drug that lists them, hidden otherwise
    assert "glpK" not in cf.confound_genes("RIFAMPICIN")
    assert "glpK" in cf.confound_genes("PYRAZINAMIDE")


def test_the_two_fluoroquinolones_share_one_mask():
    assert cf.confound_genes("LEVOFLOXACIN") == cf.confound_genes("MOXIFLOXACIN")


def test_the_masked_19_is_the_drugs_own_loci():
    """Every one of the 19 is some drug's resistance gene, so what a drug keeps
    is its own: Big-TB's list plus the WHO genes that fall inside the 19."""
    want = {"ISONIAZID": "fabG1 inhA katG", "RIFAMPICIN": "rpoB rpoC",
            "ETHAMBUTOL": "embA embB embC", "PYRAZINAMIDE": "pncA",
            "STREPTOMYCIN": "gid rpsL rrs", "KANAMYCIN": "eis rrs", "AMIKACIN": "eis rrs",
            "CAPREOMYCIN": "rrl rrs tlyA", "LEVOFLOXACIN": "gyrA gyrB",
            "MOXIFLOXACIN": "gyrA gyrB", "ETHIONAMIDE": "ethA ethR fabG1 inhA"}
    M = cf.hidden_matrix(DRUGS, LOCI_19)
    for i, d in enumerate(DRUGS):
        kept = {g for g, m in zip(LOCI_19, M[i]) if not m}
        assert kept == set(want[d].split()), (d, kept)
        assert set(tb.DRUG_TO_LOCI[d]) <= kept, d


# ---- DrugFusion, LocusFusion tower ----------------------------------------------
def _dense(arm, mask):
    kw = {"fusion_layers": 0} if arm == "A6" else {}
    m, _ = td._net(arm, repr_name=None if arm == "A0" else "genes_dense",
                   locus_mask=mask, **kw)
    return m.eval()


def _mask19():
    return cf.hidden_matrix(DRUGS, LOCI_19)


def _perturb_locus(batch, li, seed=9):
    b = {k: v.clone() for k, v in batch.items()}
    g = torch.Generator().manual_seed(seed)
    b["feat"][:, li] = torch.rand(b["feat"][:, li].shape, generator=g)
    b["valid"][:, li] = True
    b["n_occ"][:, li] = 77
    return b


def test_dense_a_hidden_locus_cannot_move_that_drugs_logit():
    rpoB = LOCI_19.index("rpoB")
    for arm in ("A0", "A2", "A3", "A6"):
        m = _dense(arm, _mask19())
        b = td._batch()
        with torch.no_grad():
            a, c = m(**b), m(**_perturb_locus(b, rpoB))
        assert torch.allclose(a[:, INH], c[:, INH], atol=1e-6), arm       # hidden from INH
        assert float((a[:, RIF] - c[:, RIF]).abs().max()) > 1e-4, arm     # read by RIF
        assert torch.isfinite(a).all(), arm


def test_dense_without_the_mask_the_same_locus_does_move_it():
    rpoB = LOCI_19.index("rpoB")
    m = _dense("A3", None)
    b = td._batch()
    with torch.no_grad():
        a, c = m(**b), m(**_perturb_locus(b, rpoB))
    assert float((a[:, INH] - c[:, INH]).abs().max()) > 1e-4


def test_dense_an_all_false_mask_is_the_unmasked_model():
    for arm in ("A2", "A3", "A6"):
        plain = _dense(arm, None)
        masked = _dense(arm, np.zeros((len(DRUGS), 19), bool))
        masked.load_state_dict(plain.state_dict(), strict=False)
        b = td._batch()
        with torch.no_grad():
            assert torch.allclose(plain(**b), masked(**b), atol=1e-5), arm


def test_dense_drug_idx_selects_the_matching_mask_rows():
    m = _dense("A3", _mask19())
    b = td._batch()
    with torch.no_grad():
        full = m(**b)
        some = m(**b, drug_idx=torch.tensor([RIF, INH]))
    assert torch.allclose(some, full[:, [RIF, INH]], atol=1e-5)


def test_the_mask_is_refused_where_it_is_not_built():
    for arm in ("A1", "A4"):
        try:
            td._net(arm, locus_mask=_mask19())
        except ValueError:
            continue
        raise AssertionError(f"{arm} accepted a locus_mask")
    try:
        td._net("A3", locus_mask=np.ones((len(DRUGS), 19), bool))
    except ValueError:
        return
    raise AssertionError("a fully hidden row was accepted")


# ---- DrugFusion, GenomeFusion tower ----------------------------------------------
def _sparse_mask(hidden_locus, drug):
    M = np.zeros((len(DRUGS), tg.N_LOCI), bool)
    M[drug, hidden_locus] = True
    return M


def _bank_with_locus_changed(lo, seed=3):
    bank = copy.deepcopy(tg.BANK)
    g = torch.Generator().manual_seed(seed)
    rows = [r for r, iso in enumerate(bank) if lo in iso]
    for r in rows:
        f, c, st = bank[r][lo]
        bank[r][lo] = (torch.rand(f.shape, generator=g), c, torch.rand(st.shape, generator=g))
    return bank, rows


def test_sparse_a_hidden_locus_cannot_move_that_drugs_logit():
    lo = max(range(tg.N_LOCI), key=lambda k: sum(k in iso for iso in tg.BANK))
    changed, rows = _bank_with_locus_changed(lo)
    assert rows
    for arm in ("A0", "A2", "A3", "A6"):
        m = tg._df(arm, locus_mask=_sparse_mask(lo, INH)).eval()
        with torch.no_grad():
            a, c = m(batch=tg._pack(tg.BANK, tg.ROWS)), m(batch=tg._pack(changed, tg.ROWS))
        assert torch.allclose(a[:, INH], c[:, INH], atol=1e-6), arm
        assert float((a[rows][:, RIF] - c[rows][:, RIF]).abs().max()) > 1e-5, arm
        assert torch.isfinite(a).all(), arm


def test_sparse_an_all_false_mask_is_the_unmasked_model():
    for arm in ("A2", "A3", "A6"):
        plain = tg._df(arm).eval()
        masked = tg._df(arm, locus_mask=np.zeros((len(DRUGS), tg.N_LOCI), bool)).eval()
        masked.load_state_dict(plain.state_dict(), strict=False)
        b = tg._pack(tg.BANK, tg.ROWS)
        with torch.no_grad():
            assert torch.allclose(plain(batch=b), masked(batch=b), atol=1e-5), arm


def test_sparse_an_isolate_with_every_active_locus_hidden_still_scores():
    """The reference token is never hidden, so the read always has a key."""
    M = np.zeros((len(DRUGS), tg.N_LOCI), bool)
    M[INH] = True
    for arm in ("A3", "A6"):
        m = tg._df(arm, locus_mask=M).eval()
        with torch.no_grad():
            out = m(batch=tg._pack(tg.BANK, tg.ROWS))
        assert torch.isfinite(out).all(), arm
        # with nothing but the reference to read, every isolate scores the same
        assert float(out[:, INH].std()) < 1e-6, arm


def test_the_masked_model_trains():
    m = tg._df("A6", locus_mask=_sparse_mask(3, INH)).train()
    m(batch=tg._pack(tg.BANK, tg.ROWS)).sum().backward()
    assert float(m.q_proj.weight.grad.abs().sum()) > 0


# ---- GenomeFusion's locus rule ----------------------------------------------------
def _locus(gene="", name="", kind="cds", regulates=()):
    return types.SimpleNamespace(gene=gene, name=name or gene, kind=kind,
                                 regulates=tuple(regulates))


def test_confound_loci_follow_genes_and_their_regulatory_loci():
    from models.genomefusion.train import confound_loci
    part = types.SimpleNamespace(loci=[
        _locus("katG", "Rv1908c"),                                  # 0 INH's own
        _locus("rpoB", "Rv0667"),                                   # 1 RIF's
        _locus("", "Rv1482c-Rv1483", "intergenic", ("fabG1", "inhA")),  # 2 INH/ETO promoter
        _locus("", "Rv0666-Rv0667", "intergenic", ("rpoB",)),       # 3 a RIF promoter locus
        _locus("furA", "Rv1909c", "cds", ("katG",)),                # 4 INH gene + katG region
        _locus("dnaN", "Rv0002"),                                   # 5 nobody's
        _locus("", "Rv0002-Rv0003", "intergenic"),                  # 6 nobody's
        _locus("", "Rv1129c", "cds"),                               # 7 tier 2, tag only
    ])
    assert confound_loci(part, "ISONIAZID").tolist() == [1, 3]
    assert confound_loci(part, "PYRAZINAMIDE").tolist() == [0, 1, 2, 3, 4, 7]
    assert confound_loci(part, "ETHIONAMIDE").tolist() == [0, 1, 3, 4, 7]


# ---- LocusFusion's locus-axis subset ------------------------------------------------
def test_locusfusion_data_keeps_only_the_chosen_loci():
    import tempfile
    import pandas as pd
    from models.locusfusion.train import MODEL_KEYS, Data
    N, L, V = 12, 19, 4
    rs = np.random.RandomState(0)
    ts = types.SimpleNamespace(
        drugs=["PYRAZINAMIDE"], isolate_ids=[f"i{k}" for k in range(N)],
        Y=rs.randint(0, 2, (N, 1)).astype(np.float32),
        feat=rs.rand(N, L, V, 5).astype(np.float32), coord=rs.rand(N, L, V).astype(np.float32),
        valid=rs.rand(N, L, V) > 0.5, site_pos=rs.randint(-1, 9, (N, L, V)).astype(np.int16),
        n_occ=rs.randint(0, 9, (N, L)).astype(np.int32))
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "s.csv"
        pd.DataFrame({"New_ID": ts.isolate_ids, "role": ["train"] * 10 + ["test"] * 2,
                      "fold": [k % 5 for k in range(N)]}).to_csv(sp, index=False)
        keep = np.flatnonzero(~cf.hidden_matrix(["PYRAZINAMIDE"], LOCI_19)[0])
        d = Data(ts, ["PYRAZINAMIDE"], str(sp), "cpu", locus_idx=keep)
    assert keep.tolist() == [LOCI_19.index("pncA")]
    for k in MODEL_KEYS:
        assert d.t[k].shape[1] == 1, k
    assert torch.equal(d.t["feat"], torch.as_tensor(ts.feat[:, keep]))


# ---- the catalogue is a parameter: extra drugs and the scrambled control --------
#: what `experiments/confound_mask/README.md` records as kept of the 19, which is
#: what the finished runs were trained with. The override must not move these.
KEPT_19 = {"ISONIAZID": ["fabG1", "inhA", "katG"], "RIFAMPICIN": ["rpoB", "rpoC"],
           "ETHAMBUTOL": ["embA", "embB", "embC"], "PYRAZINAMIDE": ["pncA"],
           "STREPTOMYCIN": ["gid", "rpsL", "rrs"], "KANAMYCIN": ["eis", "rrs"],
           "AMIKACIN": ["eis", "rrs"], "CAPREOMYCIN": ["rrl", "rrs", "tlyA"],
           "LEVOFLOXACIN": ["gyrA", "gyrB"], "MOXIFLOXACIN": ["gyrA", "gyrB"],
           "ETHIONAMIDE": ["ethA", "ethR", "fabG1", "inhA"]}


def _kept(drug, own=None):
    M = cf.hidden_matrix([drug], LOCI_19, own=own)
    return sorted(g for g, m in zip(LOCI_19, M[0]) if not m)


def test_the_default_catalogue_still_keeps_what_the_finished_runs_kept():
    for drug, kept in KEPT_19.items():
        assert _kept(drug) == sorted(kept), drug


def test_an_override_for_one_drug_leaves_every_other_drug_untouched():
    own = {"OFLOXACIN": ["gyrA", "gyrB"]}
    for drug, kept in KEPT_19.items():
        assert _kept(drug, own) == sorted(kept), drug


def test_a_drug_outside_the_catalogues_is_refused_until_its_genes_are_named():
    try:
        cf.known_genes("OFLOXACIN")
    except ValueError as e:
        assert "OFLOXACIN" in str(e)
    else:
        raise AssertionError("an uncatalogued drug should raise without `own`")
    assert cf.known_genes("OFLOXACIN", {"OFLOXACIN": ["gyrA", "gyrB"]}) == {"gyrA", "gyrB"}


def test_an_extra_drug_keeps_its_own_genes_and_loses_the_others():
    own = {"OFLOXACIN": ["gyrA", "gyrB"]}
    assert _kept("OFLOXACIN", own) == ["gyrA", "gyrB"]
    bad = cf.confound_genes("OFLOXACIN", own)
    assert "katG" in bad and "rpoB" in bad
    assert not bad & {"gyrA", "gyrB"}


def test_a_drug_with_no_target_in_the_19_is_refused_there():
    # PAS, cycloserine and amoxicillin have no locus among the 19, so the mask
    # would hide every one of them. Only the genome leaves them an input.
    own = {"CYCLOSERINE": []}
    try:
        cf.hidden_matrix(["CYCLOSERINE"], LOCI_19, own=own)
    except ValueError as e:
        assert "every locus" in str(e)
    else:
        raise AssertionError("an all-hidden row should be refused")


def test_a_scramble_hands_every_drug_another_drugs_genes():
    drugs = list(KEPT_19)
    sc = cf.scrambled_own(drugs, seed=0)
    for d in drugs:
        assert sc[d] != cf.known_genes(d), d
    # the same gene sets, permuted: nothing is invented and nothing is lost
    assert sorted(map(sorted, sc.values())) == \
        sorted(map(sorted, (cf.known_genes(d) for d in drugs)))


def test_a_scramble_is_reproducible_from_its_seed():
    drugs = list(KEPT_19)
    assert cf.scrambled_own(drugs, seed=3) == cf.scrambled_own(drugs, seed=3)


def test_a_scramble_still_leaves_every_drug_something_to_read():
    drugs = list(KEPT_19)
    M = cf.hidden_matrix(drugs, LOCI_19, own=cf.scrambled_own(drugs, seed=0))
    assert not M.all(1).any()


def test_describe_records_the_override_so_a_control_run_is_identifiable():
    drugs = list(KEPT_19)
    sc = cf.scrambled_own(drugs, seed=0)
    M = cf.hidden_matrix(drugs, LOCI_19, own=sc)
    assert "own_override" not in cf.describe(drugs, LOCI_19, M)
    got = cf.describe(drugs, LOCI_19, M, own=sc)["own_override"]
    assert got["ISONIAZID"] == sorted(sc["ISONIAZID"])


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
