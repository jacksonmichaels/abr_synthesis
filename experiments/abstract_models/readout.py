"""Load the abstract-model runs and pair them for the shuffle gate.

Kept out of the notebook so the statistics are testable and the notebook stays
a read-out. Significance follows the repo's rule: exact paired Wilcoxon over
cells, Hodges-Lehmann point estimate and distribution-free CI, Holm across the
family of comparisons (`common.multiplicity`, which also carries the
alternative adjustments).

A "cell" is one (drug, fold) pair, so two models compared at 11 drugs x 5 folds
give 55 pairs. Pairing on folds alone would give 5, and an exact Wilcoxon on 5
pairs cannot return p < 0.0625 whatever the effect -- it has no power to clear
0.05 by construction.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


#: columns of the run table, declared so an EMPTY results folder still returns
#: a frame with the right schema -- the notebook is meant to be runnable, and
#: informative, before the first job lands
RUN_COLUMNS = ("run", "model", "shuffled", "held_out", "n_params", "folds",
               "cv_auc", "cv_std", "test_auc", "hours", "host", "slurm_job", "path")


def load_runs(results_dir=RESULTS):
    """One row per finished run folder."""
    rows = []
    for p in sorted(Path(results_dir).glob("*/MULTIDRUG.json")):
        try:
            j = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        rows.append({
            "run": p.parent.name, "model": j.get("model"),
            "shuffled": j.get("drug_fields", {}).get("shuffle_seed") is not None,
            "held_out": j.get("held_out_drug"),
            "n_params": j.get("n_params"), "folds": len(j.get("cv_folds", [])),
            "cv_auc": j.get("cv_auc_mean"), "cv_std": j.get("cv_auc_std"),
            "test_auc": j.get("test_macro_auc"), "hours": (j.get("seconds") or 0) / 3600,
            "host": j.get("host"), "slurm_job": j.get("slurm_job"), "path": str(p),
        })
    return pd.DataFrame(rows, columns=list(RUN_COLUMNS))


def cells(path):
    """(drug, fold) -> validation AUC, plus the co-resistance control AUC."""
    j = json.loads(Path(path).read_text())
    out = []
    for f in j.get("cv_folds", []):
        for drug, m in f["per_drug"].items():
            c = m.get("control", {})
            out.append({"drug": drug, "fold": f["fold"], "auc": m.get("auc"),
                        "n_R": m.get("n_R"), "n_S": m.get("n_S"),
                        "control_auc": c.get("auc"), "control_n_R": c.get("n_R"),
                        "val_ids_sha1": f.get("val_ids_sha1")})
    return pd.DataFrame(out)


def paired(path_a, path_b):
    """Cells of two runs, inner-joined on (drug, fold).

    Refuses to pair folds whose validation sets differ: `val_ids_sha1` is
    recorded per fold precisely so a comparison cannot silently straddle two
    different splits.
    """
    a, b = cells(path_a), cells(path_b)
    m = a.merge(b, on=["drug", "fold"], suffixes=("_a", "_b"))
    bad = m[m.val_ids_sha1_a != m.val_ids_sha1_b]
    if len(bad):
        raise ValueError(f"{len(bad)} of {len(m)} cells have different validation "
                         f"sets; these runs are not comparable fold-by-fold")
    return m.dropna(subset=["auc_a", "auc_b"])


def _walsh(d):
    i, j = np.triu_indices(len(d), 0)
    return np.sort((d[i] + d[j]) / 2.0)


def wilcoxon_hl(diff, alpha=0.05):
    """Exact paired Wilcoxon on `diff`, with the Hodges-Lehmann estimate and a
    distribution-free CI from the Walsh averages."""
    from scipy.stats import norm, wilcoxon
    d = np.asarray([x for x in diff if x == x], float)
    n = len(d)
    if n < 3 or np.allclose(d, 0):
        return {"n": n, "p": float("nan"), "hl": float("nan"),
                "lo": float("nan"), "hi": float("nan")}
    method = "exact" if n <= 25 else "auto"
    p = float(wilcoxon(d, method=method).pvalue)
    w = _walsh(d)
    # normal approximation to the signed-rank critical value; fine at n >= 20
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    k = int(np.floor(mu - norm.ppf(1 - alpha / 2) * sd))
    k = max(k, 0)
    return {"n": n, "p": p, "hl": float(np.median(w)),
            "lo": float(w[k]), "hi": float(w[len(w) - 1 - k])}


def gate_table(runs, results_dir=RESULTS, methods=(mc.DEFAULT,)):
    """For each model: its real run against its own shuffled-fields control.

    This is the gate the whole experiment exists for. DrugFusion fails it --
    I-SHUF 0.9135 against A2's 0.9136 -- which is what says its drug features
    are read as an identifier.

    `p_holm` is always present and is what the notebook reports. `methods` adds
    one `p_<method>` column per extra adjustment from `common.multiplicity`
    (`methods=mc.METHODS` for all six). The family is one row per model, so it
    grows as models are trained.
    """
    rows = []
    # A canary passes the same filter as the full run and sorts before it
    # ("canary_effectfield_L2" < "effectfield_L2"), so select on fold count,
    # not on name order: a 1-fold canary paired against a 5-fold control
    # silently reports n=11 cells instead of 55.
    full = runs[~runs.run.str.startswith("canary", na=False)]
    for model in sorted(full.model.dropna().unique()):
        real = full[(full.model == model) & (~full.shuffled) & full.held_out.isna()]
        shuf = full[(full.model == model) & (full.shuffled)]
        if real.empty or shuf.empty:
            continue
        real = real.sort_values("folds", ascending=False)
        shuf = shuf.sort_values("folds", ascending=False)
        m = paired(real.iloc[0].path, shuf.iloc[0].path)
        st = wilcoxon_hl(m.auc_a - m.auc_b)
        rows.append({"model": model, "real": real.iloc[0].cv_auc,
                     "shuffled": shuf.iloc[0].cv_auc,
                     "delta": real.iloc[0].cv_auc - shuf.iloc[0].cv_auc, **st})
    t = pd.DataFrame(rows)
    if len(t):
        for m in dict.fromkeys((mc.DEFAULT, *methods)):
            t[f"p_{m}"] = mc.adjust(t.p.values, m)
    return t
