"""
Tests for the distance-only drug input of `experiments/drug_arbitrary`: the
binding-site distance channel as the WHOLE drug representation.

Two things are under test.

1. **The mechanism.** `--drug-block-ablate genes,class,chem` makes `u_d`
   constant, which is the drug-blind floor on its own. The distance channel
   lives in the GENOTYPE token, so it survives that ablation -- but only under
   `--prox-mode single`, where the token carries the queried drug's distance.
   Under `per_drug` every drug's channel is in every token, the token is the
   same whichever drug is asked about, and the run is a floor wearing a
   distance label. Both are asserted here, on logits, not on intentions.

2. **The degeneracy.** The distance channel is built from `sites.json`, whose
   protein sites are defined by RESIDUES ON A LOCUS, so `build_distances`
   caches one array per locus and every drug binding that site reads the same
   numbers. With `--extra-drug-sites` the three never-trained drugs that have a
   site inside the 19 loci therefore get BIT-IDENTICAL input to a trained
   classmate, and the other three get no distance at all. The tests below prove
   the resulting logit columns are equal for ANY weights, trained or not, which
   is why the never-trained-drug gate cannot be passed by this arm -- see
   `experiments/drug_arbitrary/README.md`.

Synthetic loci, real distance table, CPU, no training, no pytest:

    python models/drugfusion/tests/test_distance_only.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_drugfusion as td                                             # noqa: E402
from modalities.loader import LOCI_19                                    # noqa: E402
from models.drugfusion import features as ft                             # noqa: E402
from modalities.structure.binding_sites.build_distances import (         # noqa: E402
    load_distances)
from models.drugfusion import extra_drugs as xd                          # noqa: E402
from models.drugfusion import representations as reps                    # noqa: E402
from models.drugfusion.network import DrugFusionNet                      # noqa: E402
from models.drugfusion.train import _drug_input                          # noqa: E402
from models.locusfusion.layout import DIST_MISSING                       # noqa: E402
from models.locusfusion.network import (proximity_groups,                # noqa: E402
                                        proximity_table,
                                        shuffle_proximity_rows)

ALL_BLOCKS = "genes,class,chem"
#: the eleven modelled drugs, in `features.DRUGS` order, read at IMPORT time:
#: `ft.DRUGS` is a module global that `enable_extra_drugs()` rewrites in place,
#: and these tests run inside that context (AGENTS.md gotcha).
ELEVEN_DRUGS = list(ft.DRUGS)
assert len(ELEVEN_DRUGS) == 11, ELEVEN_DRUGS


def _eleven():
    return list(ELEVEN_DRUGS)


def _real_prox(drugs, extra_sites=False):
    """The REAL proximity table for `drugs`, on the 19 loci in `LOCI_19` order."""
    dist = load_distances()
    if extra_sites:
        dist, _ = xd.extra_drug_distances(dist, drugs)
    return proximity_table(list(drugs), list(LOCI_19), dist)


def _net(drugs, prox, *, prox_mode="single", ablate=ALL_BLOCKS, dist=True, seed=0):
    """A DrugFusion A3 net on the synthetic loci with a REAL distance table.

    The network's locus list is synthetic and only its length and order matter:
    `prox` is indexed by the same positional locus axis.
    """
    feats = reps.build("genes_dense", list(drugs))
    torch.manual_seed(seed)
    return DrugFusionNet(td.LOCI, td.KEPT, list(drugs), feats, arm="A3",
                         prox=(prox if dist else None),
                         dist_drugs=(list(drugs) if dist else ()),
                         prox_mode=prox_mode, drug_block_ablate=ablate)


def _logits(net, batch=None):
    net.eval()
    with torch.no_grad():
        return net(**(batch or td._batch())).numpy()


def _u(net):
    net.eval()
    with torch.no_grad():
        return net.drug_vectors().numpy()


# ---- proximity_groups ----------------------------------------------------------
def test_eleven_real_drugs_have_ten_distinct_distance_rows():
    d = _eleven()
    g = proximity_groups(_real_prox(d))
    named = sorted(sorted(d[i] for i in x) for x in g)
    assert len(g) == 10, f"{len(g)} groups, want 10: {named}"
    assert ["LEVOFLOXACIN", "MOXIFLOXACIN"] in named, named


def test_the_six_never_trained_drugs_have_no_distance_at_all():
    d = _eleven() + list(xd.TEST_DRUGS)
    prox = _real_prox(d)
    for drug in xd.TEST_DRUGS:
        row = prox[d.index(drug)]
        assert float(row.max()) <= DIST_MISSING, f"{drug} has a distance row"


def test_extra_drug_sites_gives_three_of_the_six_a_classmates_row_exactly():
    d = _eleven() + list(xd.TEST_DRUGS)
    prox = _real_prox(d, extra_sites=True)
    for new, old in (("OFLOXACIN", "LEVOFLOXACIN"), ("RIFABUTIN", "RIFAMPICIN"),
                     ("PROTHIONAMIDE", "ETHIONAMIDE")):
        assert np.array_equal(prox[d.index(new)], prox[d.index(old)]), \
            f"{new} row differs from {old}'s"
    for drug in ("PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE", "AMOXICILLIN"):
        assert float(prox[d.index(drug)].max()) <= DIST_MISSING, drug


def test_extra_drug_distances_refuses_a_per_drug_ribosome_locus():
    dist = load_distances()
    saved = dict(xd.EXTRA_DRUG_SITES)
    try:
        xd.EXTRA_DRUG_SITES.clear()
        xd.EXTRA_DRUG_SITES["OFLOXACIN"] = ("rrs",)       # measured to drug ATOMS
        try:
            xd.extra_drug_distances(dist, ["OFLOXACIN"])
        except ValueError:
            pass
        else:
            raise AssertionError("a ribosome locus's per-drug array was copied")
    finally:
        xd.EXTRA_DRUG_SITES.clear()
        xd.EXTRA_DRUG_SITES.update(saved)


# ---- the shuffle control -------------------------------------------------------
def test_the_shuffle_moves_every_row_and_keeps_the_groups():
    d = _eleven()
    prox = _real_prox(d)
    sh, rows = shuffle_proximity_rows(prox, 0)
    assert all(rows[i] != i for i in range(len(d))), rows
    for i in range(len(d)):
        assert not np.array_equal(sh[i], prox[i]), f"{d[i]} kept its own row"
    before = [sorted(x) for x in proximity_groups(prox)]
    after = [sorted(x) for x in proximity_groups(sh)]
    assert sorted(before) == sorted(after), (before, after)


def test_the_shuffle_is_a_permutation_of_existing_rows():
    d = _eleven()
    prox = _real_prox(d)
    sh, _ = shuffle_proximity_rows(prox, 3)
    for i in range(len(d)):
        assert any(np.array_equal(sh[i], prox[j]) for j in range(len(d))), \
            f"{d[i]} got a row no drug has"


def test_the_shuffle_is_deterministic_and_seed_dependent():
    prox = _real_prox(_eleven())
    a, ra = shuffle_proximity_rows(prox, 0)
    b, rb = shuffle_proximity_rows(prox, 0)
    c, rc = shuffle_proximity_rows(prox, 1)
    assert np.array_equal(a, b) and ra == rb
    assert ra != rc or not np.array_equal(a, c)


def test_the_shuffle_does_not_touch_the_global_rng():
    prox = _real_prox(_eleven())
    np.random.seed(12345)
    first = np.random.rand(4)
    np.random.seed(12345)
    shuffle_proximity_rows(prox, 7)
    assert np.array_equal(first, np.random.rand(4))


def test_held_out_slots_keep_their_row_and_trained_slots_still_move():
    d = _eleven() + list(xd.TEST_DRUGS)
    prox = _real_prox(d, extra_sites=True)
    held = [d.index(x) for x in xd.TEST_DRUGS]
    sh, rows = shuffle_proximity_rows(prox, 1, keep=held)
    for i in held:
        assert np.array_equal(sh[i], prox[i]), f"{d[i]} was shuffled"
        assert rows[i] == i
    # RIFAMPICIN shares its row with the held-out RIFABUTIN; it must still move
    for i in range(len(_eleven())):
        assert not np.array_equal(sh[i], prox[i]), f"{d[i]} kept its own row"


def test_the_shuffle_is_refused_without_distance_channels():
    import models.drugfusion.train as tr
    for argv in (["--shuffle-distance", "0", "--no-distance"],):
        try:
            tr.parse_args(["--drugs", "all", *argv])
        except SystemExit:
            continue
        raise AssertionError(f"{argv} was accepted")


def test_extra_drug_sites_is_refused_without_extra_drugs():
    import models.drugfusion.train as tr
    for argv in (["--extra-drug-sites"],
                 ["--extra-drug-sites", "--extra-drugs", "--no-distance"]):
        try:
            tr.parse_args(["--drugs", "all", *argv])
        except SystemExit:
            continue
        raise AssertionError(f"{argv} was accepted")


# ---- THE DRUG-CONDITIONING TEST ------------------------------------------------
def test_distance_only_is_drug_conditioned_with_every_block_ablated():
    """Same isolate, two drugs, different logits -- with all three drug blocks
    ablated, so `u_d` is constant and the ONLY drug input is the distance
    channel. This is the test that separates the arm from the floor."""
    d = _eleven()
    net = _net(d, _real_prox(d), prox_mode="single", ablate=ALL_BLOCKS)
    u = _u(net)
    assert np.abs(u - u[:1]).max() < 1e-5, "u_d is not constant: a block survived"
    out = _logits(net)
    # every pair of drugs with a DIFFERENT distance row must differ
    groups = proximity_groups(_real_prox(d))
    reps_ = [g[0] for g in groups]
    for a in range(len(reps_)):
        for b in range(a + 1, len(reps_)):
            delta = np.abs(out[:, reps_[a]] - out[:, reps_[b]]).max()
            assert delta > 0, f"{d[reps_[a]]} and {d[reps_[b]]} got identical logits"
    assert np.abs(out - out[:, :1]).max() > 1e-6, "the logits are drug-blind"


def test_per_drug_mode_with_every_block_ablated_is_the_floor():
    """`prox_mode='per_drug'` puts every drug's channel in every token, so the
    token does not depend on which drug is asked about: distance there does NOT
    survive the ablation as a drug input."""
    d = _eleven()
    out = _logits(_net(d, _real_prox(d), prox_mode="per_drug", ablate=ALL_BLOCKS))
    assert np.abs(out - out[:, :1]).max() < 1e-5, "per_drug distance conditioned the logits"


def test_no_distance_with_every_block_ablated_is_the_floor():
    d = _eleven()
    out = _logits(_net(d, None, prox_mode="per_drug", ablate=ALL_BLOCKS, dist=False))
    assert np.abs(out - out[:, :1]).max() < 1e-5, "the floor is not drug-blind"


def test_the_shuffled_arm_is_still_drug_conditioned():
    d = _eleven()
    sh, _ = shuffle_proximity_rows(_real_prox(d), 0)
    out = _logits(_net(d, sh, prox_mode="single", ablate=ALL_BLOCKS))
    assert np.abs(out - out[:, :1]).max() > 1e-6, "the shuffled control is drug-blind"


def test_levofloxacin_and_moxifloxacin_cannot_be_told_apart_by_distance_alone():
    """They share the QRDR site, so they share a distance row; with no drug
    tower left they are ONE score read against two label sets."""
    d = _eleven()
    out = _logits(_net(d, _real_prox(d), prox_mode="single", ablate=ALL_BLOCKS))
    i, j = d.index("LEVOFLOXACIN"), d.index("MOXIFLOXACIN")
    assert np.array_equal(out[:, i], out[:, j])


# ---- THE DEGENERACY, for any weights -------------------------------------------
#: float slack on a comparison between two drugs whose logits are the same
#: quantity computed over a different NUMBER of identical drug tokens: with
#: every block ablated each token holds the same vector, so the masked mean is
#: (3x)/3 against (4x)/4 -- equal in real arithmetic, not bit-identical in
#: float32. The same artefact makes `dg_blind_L2` look like three score groups
#: when it has two (2.1e-7 in probability).
TOKEN_COUNT_NOISE = 1e-5
#: never-trained drug -> (classmate whose distance row it reads, same number of
#: gene tokens, so the columns must be BIT-identical)
SAME_ROW = (("OFLOXACIN", "LEVOFLOXACIN", True),
            ("RIFABUTIN", "RIFAMPICIN", True),
            ("PROTHIONAMIDE", "ETHIONAMIDE", False))   # 4 tokens against 3


def test_a_never_trained_drug_gets_its_classmates_logits():
    """With `--extra-drug-sites`, distance-only conditioning hands OFLOXACIN
    LEVOFLOXACIN's input, RIFABUTIN RIFAMPICIN's and PROTHIONAMIDE
    ETHIONAMIDE's, so the logit columns are the same quantity for ANY weights.
    Their own-vector score therefore EQUALS the nearest-classmate substitute's
    by construction, which is one of the three references the gate requires
    them to beat."""
    with td.extra_drugs_enabled():
        d = list(ft.DRUGS)
        out = _logits(_net(d, _real_prox(d, extra_sites=True),
                           prox_mode="single", ablate=ALL_BLOCKS))
    for new, old, exact in SAME_ROW:
        a, b = out[:, d.index(new)], out[:, d.index(old)]
        gap = float(np.abs(a - b).max())
        assert gap <= TOKEN_COUNT_NOISE, f"{new} and {old} differ by {gap:.2e}"
        if exact:
            assert np.array_equal(a, b), f"{new} and {old} are not bit-identical"


def test_the_three_drugs_with_no_site_are_drug_blind_under_distance_only():
    """PAS, cycloserine and amoxicillin have no target inside the 19 loci, so
    there is nothing to measure a distance to: they share one column, and that
    column carries no drug input at all."""
    with td.extra_drugs_enabled():
        d = list(ft.DRUGS)
        out = _logits(_net(d, _real_prox(d, extra_sites=True),
                           prox_mode="single", ablate=ALL_BLOCKS))
    empty = ["PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE", "AMOXICILLIN"]
    ref = out[:, d.index(empty[0])]
    for x in empty[1:]:
        assert np.array_equal(out[:, d.index(x)], ref), x


def test_without_extra_drug_sites_the_six_fall_into_the_floors_two_constants():
    """The honest default: no flag, no rows, so a 17-drug distance-only run is
    drug-blind on every never-trained drug.

    'Drug-blind' here is TWO constants, not one, and that is a property of the
    ablated drug tower rather than of the distance channel: a drug with at
    least one target gene among the 19 loci gets the masked mean of identical
    tokens, and a drug with NO gene token gets `out(0)`, i.e. the output
    layer's bias. So OFX / PTH / RFB land on the trained drugs' blind constant
    and PAS / CYS / AMX on the other one. `dg_blind_L2` has exactly these two
    groups.
    """
    with td.extra_drugs_enabled() as extra:
        extra = list(extra)
        d = list(ft.DRUGS)
        out = _logits(_net(d, _real_prox(d), prox_mode="single", ablate=ALL_BLOCKS))
    with_genes = [x for x in extra if x not in ("PARA-AMINOSALICYLIC_ACID",
                                                "CYCLOSERINE", "AMOXICILLIN")]
    ref = out[:, d.index("ISONIAZID")]          # a trained drug's blind column
    for x in with_genes:
        gap = float(np.abs(out[:, d.index(x)] - ref).max())
        assert gap <= TOKEN_COUNT_NOISE, f"{x} is {gap:.2e} from the blind constant"
    empty = out[:, d.index("PARA-AMINOSALICYLIC_ACID")]
    for x in ("CYCLOSERINE", "AMOXICILLIN"):
        assert np.array_equal(out[:, d.index(x)], empty), x


def test_the_ablated_drug_tower_has_two_constants_not_one():
    """The floor itself, named: `--no-distance` with every block ablated gives
    a drug with gene tokens one constant and a drug with none another. At
    ELEVEN drugs every drug has a target gene, so the floor really is one
    score; the split only appears once the extras are in the run."""
    with td.extra_drugs_enabled():
        d = list(ft.DRUGS)
        out = _logits(_net(d, None, ablate=ALL_BLOCKS, dist=False))
    empty = [d.index(x) for x in ("PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE",
                                  "AMOXICILLIN")]
    rest = [i for i in range(len(d)) if i not in empty]
    assert np.abs(out[:, rest] - out[:, rest[:1]]).max() <= TOKEN_COUNT_NOISE
    assert np.abs(out[:, empty] - out[:, empty[:1]]).max() == 0.0
    assert np.abs(out[:, empty[0]] - out[:, rest[0]]).max() > TOKEN_COUNT_NOISE

    out11 = _logits(_net(_eleven(), None, ablate=ALL_BLOCKS, dist=False))
    assert np.abs(out11 - out11[:, :1]).max() <= TOKEN_COUNT_NOISE, \
        "the eleven-drug floor is not a single score"


# ---- the JSON record -----------------------------------------------------------
def test_the_json_says_what_the_drug_input_was():
    d = _eleven()
    prox = _real_prox(d)
    info = {"extra_drug_sites": False, "shuffle_seed": None}

    only = _drug_input(_net(d, prox, prox_mode="single", ablate=ALL_BLOCKS), info)
    assert only["blocks_live"] == [] and not only["drug_tower_is_a_drug_input"]
    assert only["distance_is_a_drug_input"] is True
    assert only["conditioned_by"] == ["genotype site_proximity channel"]

    floor = _drug_input(_net(d, None, ablate=ALL_BLOCKS, dist=False), info)
    assert floor["distance_is_a_drug_input"] is False
    assert floor["conditioned_by"] == [], floor["conditioned_by"]

    fake = _drug_input(_net(d, prox, prox_mode="per_drug", ablate=ALL_BLOCKS), info)
    assert fake["conditioned_by"] == [], "per_drug distance was called a drug input"

    full = _drug_input(_net(d, prox, prox_mode="single", ablate=""), info)
    assert full["blocks_live"] == ["genes", "class", "chem"]
    assert len(full["conditioned_by"]) == 2, full["conditioned_by"]


def test_the_json_carries_the_distance_table_description():
    d = _eleven()
    prox = _real_prox(d)
    sh, rows = shuffle_proximity_rows(prox, 0)
    info = {"extra_drug_sites": True, "shuffle_seed": 0,
            "row_groups": [[d[i] for i in g] for g in proximity_groups(prox)],
            "shuffle_rows": {d[i]: d[s] for i, s in rows.items()}}
    got = _drug_input(_net(d, sh, prox_mode="single", ablate=ALL_BLOCKS), info)
    assert got["distance_table"]["shuffle_seed"] == 0
    assert len(got["distance_table"]["row_groups"]) == 10


# ---- the runner's own distance table -------------------------------------------
def test_the_runner_builds_the_table_the_flags_ask_for():
    import models.drugfusion.train as tr
    d = _eleven()

    a = tr.parse_args(["--drugs", "all", "--prox-mode", "single"])
    prox, info = tr.distance_table(d, list(LOCI_19), a, verbose=False)
    assert info["n_distinct_rows"] == 10 and info["no_distance_drugs"] == []
    assert info["shuffle_seed"] is None and info["extra_drug_sites"] is False
    assert ["LEVOFLOXACIN", "MOXIFLOXACIN"] in [sorted(g) for g in info["row_groups"]]

    b = tr.parse_args(["--drugs", "all", "--prox-mode", "single",
                       "--shuffle-distance", "0"])
    sh, binfo = tr.distance_table(d, list(LOCI_19), b, verbose=False)
    assert binfo["shuffle_seed"] == 0
    assert all(k != v for k, v in binfo["shuffle_rows"].items())
    assert binfo["n_distinct_rows"] == 10, "the shuffle changed the group count"
    for i in range(len(d)):
        assert not np.array_equal(sh[i], prox[i]), d[i]


def test_the_runner_records_the_six_drugs_with_no_distance():
    import models.drugfusion.train as tr
    with td.extra_drugs_enabled():
        d = list(ft.DRUGS)
        a = tr.parse_args(["--drugs", "all", "--extra-drugs", "--prox-mode", "single"])
        _, info = tr.distance_table(d, list(LOCI_19), a, verbose=False)
        assert sorted(info["no_distance_drugs"]) == sorted(xd.TEST_DRUGS), \
            info["no_distance_drugs"]

        b = tr.parse_args(["--drugs", "all", "--extra-drugs", "--extra-drug-sites",
                           "--prox-mode", "single"])
        _, binfo = tr.distance_table(d, list(LOCI_19), b, verbose=False)
    assert sorted(binfo["no_distance_drugs"]) == sorted(
        ["PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE", "AMOXICILLIN"])
    assert len(binfo["added"]) == 5
    groups = [sorted(g) for g in binfo["row_groups"]]
    assert sorted(["LEVOFLOXACIN", "MOXIFLOXACIN", "OFLOXACIN"]) in groups, groups
    assert sorted(["RIFAMPICIN", "RIFABUTIN"]) in groups, groups
    assert sorted(["ETHIONAMIDE", "PROTHIONAMIDE"]) in groups, groups


def test_the_runner_leaves_held_out_rows_alone_when_shuffling():
    import models.drugfusion.train as tr
    with td.extra_drugs_enabled():
        d = list(ft.DRUGS)
        a = tr.parse_args(["--drugs", "all", "--extra-drugs", "--extra-drug-sites",
                           "--prox-mode", "single"])
        plain, _ = tr.distance_table(d, list(LOCI_19), a, verbose=False)
        b = tr.parse_args(["--drugs", "all", "--extra-drugs", "--extra-drug-sites",
                           "--prox-mode", "single", "--shuffle-distance", "0"])
        sh, info = tr.distance_table(d, list(LOCI_19), b, verbose=False)
    for drug in xd.TEST_DRUGS:
        j = d.index(drug)
        assert np.array_equal(sh[j], plain[j]), f"{drug} was shuffled"
        assert info["shuffle_rows"][drug] == drug


# ---- old behaviour is the default ----------------------------------------------
def test_the_defaults_are_the_old_behaviour():
    import models.drugfusion.train as tr
    a = tr.parse_args(["--drugs", "all"])
    assert a.shuffle_distance is None and a.extra_drug_sites is False
    assert a.prox_mode == "per_drug" and a.drug_block_ablate == ""


def _run():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print(f"  ok   {n}")
        except Exception as e:                                   # noqa: BLE001
            bad += 1
            print(f"  FAIL {n}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    return bad


if __name__ == "__main__":
    sys.exit(1 if _run() else 0)
