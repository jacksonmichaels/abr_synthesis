"""End-to-end test of models/abstract/train.py on a synthetic cohort.

    python models/abstract/tests/test_runner.py

No FASTA, no token cache, no real split: a fake TokenSet of 120 isolates is
substituted for `load_or_build`, and each model runs one fold for two epochs on
CPU. Seconds, so it is safe on a login node.

This is the part that unit tests of the networks cannot reach: the fold loop,
the held-out-drug masking, the per-fold event vocabulary, the metric's bank
wiring, and the result JSON actually being written.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from models.abstract import train as T                               # noqa: E402
from models.locusfusion.layout import C_BASE, SLOTS                  # noqa: E402
from models.locusfusion.tokenizer import LOCI_19, TokenSet           # noqa: E402

DRUGS = ["ISONIAZID", "RIFAMPICIN", "PYRAZINAMIDE", "MOXIFLOXACIN"]
N, V = 120, 6
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def fake_tokenset(seed=0):
    g = np.random.default_rng(seed)
    L = len(LOCI_19)
    feat = np.zeros((N, L, V, C_BASE), np.float32)
    valid = g.random((N, L, V)) < 0.35
    for s, e in (SLOTS["dna"], SLOTS["consequence"], SLOTS["phase"]):
        np.put_along_axis(feat, g.integers(s, e, (N, L, V))[..., None], 1.0, axis=-1)
    # Residues and coordinates come from a SMALL pool so events recur across
    # isolates. Drawn freely they are all singletons, the metric model's
    # vocabulary (min_count=2) comes back empty and its test passes vacuously.
    rs, _ = SLOTS["residue"]
    np.put_along_axis(feat, (rs + g.integers(0, 4, (N, L, V)))[..., None], 1.0, axis=-1)
    ds, de = SLOTS["d_bio"]
    feat[..., ds:de] = g.normal(size=(N, L, V, de - ds)).astype(np.float32)
    feat *= valid[..., None]
    # a learnable signal: katG changes drive ISONIAZID resistance
    katg = LOCI_19.index("katG")
    sick = valid[:, katg].sum(1) > 2
    Y = g.integers(0, 2, (N, len(DRUGS))).astype(np.float32)
    Y[:, 0] = np.where(sick, 0.0, 1.0)
    Y[g.random((N, len(DRUGS))) < 0.1] = -1.0
    Y[:, 0] = np.where(sick, 0.0, 1.0)                 # keep drug 0 fully labelled
    return TokenSet(
        feat=feat,
        coord=g.integers(0, 12, (N, L, V)).astype(np.float32) * valid,
        valid=valid,
        site_pos=np.where(g.random((N, L, V)) < 0.5,
                          g.integers(0, 40, (N, L, V)), -1).astype(np.int16),
        n_occ=valid.sum(-1).astype(np.int32),
        kept=np.full(L, 200, np.int32), Y=Y,
        isolate_ids=[f"ISO{i:04d}" for i in range(N)], drugs=list(DRUGS),
        loci=list(LOCI_19), locus_kind=["protein"] * L, regulatory=[],
        config={"synthetic": True})


def fake_split(path, ids, seed=0):
    g = np.random.default_rng(seed)
    role = np.where(g.random(len(ids)) < 0.25, "test", "train")
    fold = g.integers(0, 2, len(ids))
    pd.DataFrame({"New_ID": ids, "role": role, "fold": fold}).to_csv(path, index=False)


def run(tmp, model, extra=()):
    out = Path(tmp) / model
    argv = ["--model", model, "--drugs", *DRUGS, "--split-file", str(Path(tmp) / "s.csv"),
            "--out", str(out), "--weights-dir", str(Path(tmp) / "w"),
            "--device", "cpu", "--folds", "0", "--epochs", "2", "--min-epochs", "1",
            "--patience", "1", "--batch-size", "32", "--max-events", "256", *extra]
    return T.main(argv), out


def main():
    ts = fake_tokenset()
    dist = {(d, l): np.linspace(2.0, 30.0, 25) for d in DRUGS for l in LOCI_19[:4]}
    T.load_or_build = lambda *a, **k: ts
    T.load_distances = lambda *a, **k: dist

    tmp = tempfile.mkdtemp(prefix="abstract_runner_")
    try:
        fake_split(Path(tmp) / "s.csv", ts.isolate_ids)
        for model in ("effectfield", "graph", "metric"):
            print(model)
            res, out = run(tmp, model)
            check("result JSON written", (out / "MULTIDRUG.json").exists())
            check("test predictions written", (out / "MULTIDRUG_test_predictions.csv").exists())
            check("CV AUC is a number", res["cv_auc_mean"] == res["cv_auc_mean"],
                  res["cv_auc_mean"])
            check("per-drug block covers every drug",
                  sorted(res["per_drug"]) == sorted(DRUGS))
            check("co-resistance control reported",
                  "control" in res["cv_folds"][0]["per_drug"]["ISONIAZID"])
            check("val_ids_sha1 recorded", bool(res["cv_folds"][0]["val_ids_sha1"]))
            check("model name recorded", res["model"] == model)
            on_disk = json.loads((out / "MULTIDRUG.json").read_text())
            check("JSON round-trips", on_disk["model"] == model)

        print("held-out drug")
        res, _ = run(tmp, "effectfield", ("--hold-out", "MOXIFLOXACIN"))
        h = res["held_out"]
        check("held-out block present", h is not None and h["drug"] == "MOXIFLOXACIN")
        check("nearest trained drug is not the held-out one",
              h["nearest_trained_drug"] != "MOXIFLOXACIN", h["nearest_trained_drug"])
        check("held-out drug is excluded from trained_drugs",
              "MOXIFLOXACIN" not in res["trained_drugs"])
        check("baseline scored without retraining",
              "nearest_classmate_baseline" in h)

        print("shuffle control")
        res, _ = run(tmp, "graph", ("--shuffle-fields", "0"))
        check("shuffle seed recorded",
              res["drug_fields"]["shuffle_seed"] == 0, res["drug_fields"]["shuffle_seed"])

        print("metric vocabulary")
        res, _ = run(tmp, "metric")
        ev = res["events"]
        check("event vocabulary fitted", ev and ev["n_events_kept"] > 0, ev)
        check("vocabulary respects the cap", ev["n_events_kept"] <= 256, ev)
        check("isolates actually carry events",
              ev["mean_events_per_isolate"] > 1.0, ev["mean_events_per_isolate"])

        # a promoter variant must be keyed by its base: two isolates differing
        # only in which base a promoter column carries are different events
        from models.abstract import inputs as _iv
        ts2 = fake_tokenset()
        gs = SLOTS["regulatory"][0]
        ts2.feat[:, 0, 0, :] = 0.0
        ts2.feat[0, 0, 0, gs + 0] = 1.0
        ts2.feat[1, 0, 0, gs + 1] = 1.0
        ts2.valid[:2, 0, 0] = True
        ts2.coord[:2, 0, 0] = -5.0
        k = _iv.event_ids(ts2)
        check("promoter variants differ by base", k[0, 0, 0] != k[1, 0, 0],
              (int(k[0, 0, 0]), int(k[1, 0, 0])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
