"""
`--save-all-folds` on the LocusFusion trainer: every fold's weights as
fold<k>.pt beside best.pt, and a default run that writes exactly what it wrote
before the flag existed.

Synthetic tokens, CPU, a tiny model, two epochs: runs in seconds, no pytest:

    python models/locusfusion/tests/test_save_all_folds.py
"""
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.locusfusion import train as lft                              # noqa: E402
from models.locusfusion.layout import C_BASE                             # noqa: E402

LOCI, DRUG, N, V = ["katG", "inhA", "rpoB"], "ISONIAZID", 60, 4
TINY = ["--d-model", "16", "--nhead", "2", "--enc-layers", "1", "--enc-dim-ff", "16",
        "--fusion-layers", "1", "--fusion-dim-ff", "16", "--pos-dims", "4",
        "--hidden", "8", "--epochs", "2", "--min-epochs", "1", "--patience", "1",
        "--batch-size", "16", "--device", "cpu"]


def _tokens():
    rs = np.random.RandomState(0)
    L = len(LOCI)
    return types.SimpleNamespace(
        drugs=[DRUG], loci=list(LOCI), kept=np.full(L, 50),
        isolate_ids=[f"i{k}" for k in range(N)],
        Y=rs.randint(0, 2, (N, 1)).astype(np.float32),
        feat=rs.rand(N, L, V, C_BASE).astype(np.float32),
        coord=rs.rand(N, L, V).astype(np.float32),
        valid=rs.rand(N, L, V) > 0.5,
        site_pos=np.full((N, L, V), -1, np.int16),
        n_occ=rs.randint(0, 4, (N, L)).astype(np.int32),
        config={"synthetic": True})


def _run(tmp, name, extra=()):
    tmp = Path(tmp)
    sp = tmp / "split.csv"
    if not sp.exists():
        pd.DataFrame({"New_ID": [f"i{k}" for k in range(N)],
                      "role": ["train"] * 50 + ["test"] * 10,
                      "fold": [k % 5 for k in range(N)]}).to_csv(sp, index=False)
    ts = _tokens()
    real = lft.load_or_build, lft.load_distances
    lft.load_or_build = lambda *a, **k: ts
    lft.load_distances = lambda: {}
    try:
        torch.set_num_threads(1)
        lft.main(["--drugs", DRUG, "--split-file", str(sp), "--out", str(tmp / name),
                  "--weights-dir", str(tmp / "w"), *TINY, *extra])
    finally:
        lft.load_or_build, lft.load_distances = real
    wdir = tmp / "w" / name / DRUG
    return json.loads((tmp / name / f"{DRUG}.json").read_text()), wdir


def test_default_writes_only_best_and_no_new_keys():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        res, wdir = _run(tmp, "plain")
        assert sorted(p.name for p in wdir.iterdir()) == ["best.pt"]
        assert "fold_weights" not in res
        ck = torch.load(wdir / "best.pt", weights_only=False)
        assert "save_all_folds" not in ck["args"]
        assert set(ck) == {"config", "kept", "state_dict", "fold", "token_config", "args"}


def test_flag_writes_every_fold_and_best_is_one_of_them():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        res, wdir = _run(tmp, "all", ["--save-all-folds"])
        names = sorted(p.name for p in wdir.iterdir())
        assert names == ["best.pt"] + [f"fold{k}.pt" for k in range(5)], names
        assert sorted(res["fold_weights"]) == [str(k) for k in range(5)]
        best = torch.load(wdir / "best.pt", weights_only=False)
        twin = torch.load(wdir / f"fold{res['test_model_fold']}.pt", weights_only=False)
        assert best["fold"] == twin["fold"] == res["test_model_fold"]
        for k, v in best["state_dict"].items():
            assert torch.equal(v, twin["state_dict"][k]), k
        for k in range(5):
            ck = torch.load(wdir / f"fold{k}.pt", weights_only=False)
            assert ck["fold"] == k and ck["args"]["save_all_folds"] is True
            assert set(ck["state_dict"]) == set(best["state_dict"])


def test_flag_does_not_change_the_trained_model_or_scores():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        a, wa = _run(tmp, "plain")
        b, wb = _run(tmp, "all", ["--save-all-folds"])
        drop = {"seconds", "weights", "fold_weights", "host", "slurm_job"}
        ja = {k: v for k, v in a.items() if k not in drop}
        jb = {k: v for k, v in b.items() if k not in drop}
        assert json.dumps(ja, sort_keys=True, default=float) == \
            json.dumps(jb, sort_keys=True, default=float)
        sa = torch.load(wa / "best.pt", weights_only=False)["state_dict"]
        sb = torch.load(wb / "best.pt", weights_only=False)["state_dict"]
        for k in sa:
            assert torch.equal(sa[k], sb[k]), k


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
