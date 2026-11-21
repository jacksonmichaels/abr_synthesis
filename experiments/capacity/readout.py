"""Load the capacity runs and pair each with the canonical model.

Kept out of the notebook so the statistics are testable. Significance follows
the repo's rule: exact paired Wilcoxon over (drug, fold) cells, Hodges-Lehmann
estimate with a distribution-free CI, Holm across the family (the rows of the
comparison table). LEVOFLOXACIN has no feasible test cell in lineage 2 and is
left out of every paired comparison.

Two kinds of uncertainty, never mixed: CV is +/- 1 sd across folds; TEST is a
percentile bootstrap over test isolates (the same resampled isolates for every
drug, and for both runs of a difference).

The Wilcoxon is the same few functions as experiments/drug_latent_read/readout.py,
copied so this folder can be read, re-run or thrown away as one unit. The
multiple-comparison adjustment is shared (`common.multiplicity`).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
#: the model every arm is a single change to
CANONICAL = ROOT / "outputs" / "results" / "drugfusion" / "df_Z_LEAN_L2" / "MULTIDRUG.json"
UNTESTED = ("LEVOFLOXACIN",)

#: run folder -> (label, where the parameters go, constructor overrides).
#: The overrides are what `param_table.py` builds; `submit.sh` passes the same
#: values as flags. The order is the order of every table and figure.
ARMS = {
    "cap_drug256_L2": ("drug tower 256", "drug tower width 128 -> 256",
                       {"drug_d": 256}),
    "cap_enc4_L2": ("stage 1, 4 layers", "per-locus encoder depth 2 -> 4",
                    {"enc_layers": 4}),
    "cap_ff512_L2": ("feed-forward 512", "feed-forward width 256 -> 512, both stages",
                     {"enc_dim_ff": 512, "fusion_dim_ff": 512}),
    "cap_fuse4_L2": ("stage 2, 4 layers", "across-locus encoder depth 2 -> 4",
                     {"fusion_layers": 4}),
    "cap_head512_L2": ("head 512", "head hidden width 256 -> 512",
                       {"hidden": 512}),
    "cap_wide256_L2": ("d_model 256", "every width doubled: d_model 256, feed-forward 512, "
                       "head 512 (the drug tower follows d_model)",
                       {"d_model": 256, "enc_dim_ff": 512, "fusion_dim_ff": 512,
                        "hidden": 512}),
}

RUN_COLUMNS = ("run", "label", "n_params", "folds", "cv_auc", "cv_std", "test_auc",
               "best_epochs", "val_drop", "epochs", "epoch_s", "hours", "slurm_job", "path")


def _row(name, path, label=None):
    j = json.loads(Path(path).read_text())
    folds = j.get("cv_folds", [])
    hist = [f["history"]["val_auc"] for f in folds if f.get("history")]
    n_ep = sum(len(h) for h in hist)
    secs = j.get("seconds") or 0.0
    return {"run": name, "label": label or ARMS.get(name, (name,))[0],
            "n_params": j.get("n_params"), "folds": len(folds),
            "cv_auc": j.get("cv_auc_mean"), "cv_std": j.get("cv_auc_std"),
            "test_auc": j.get("test_macro_auc"),
            "best_epochs": [f.get("best_epoch") for f in folds],
            # how far validation AUC has fallen from its peak by the last five
            # epochs trained: the over-fitting signal, averaged over folds
            "val_drop": float(np.mean([max(h) - np.mean(h[-5:]) for h in hist]))
            if hist else float("nan"),
            "epochs": n_ep, "epoch_s": secs / n_ep if n_ep else float("nan"),
            "hours": secs / 3600, "slurm_job": j.get("slurm_job"), "path": str(path)}


def load_runs(results_dir=RESULTS, with_canonical=True):
    """One row per finished 5-fold run, the canonical model first. Canaries are
    does-it-run checks and are never loaded."""
    rows = []
    if with_canonical and CANONICAL.exists():
        rows.append(_row("canonical", CANONICAL, label="lean (canonical)"))
    found = {p.parent.name: p for p in Path(results_dir).glob("*/MULTIDRUG.json")
             if not p.parent.name.startswith("canary_")}
    for name in [*ARMS, *sorted(set(found) - set(ARMS))]:
        if name in found:
            try:
                rows.append(_row(name, found[name]))
            except (json.JSONDecodeError, KeyError):
                continue
    return pd.DataFrame(rows, columns=list(RUN_COLUMNS))


def cells(path):
    """(drug, fold) -> validation AUC."""
    j = json.loads(Path(path).read_text())
    out = [{"drug": drug, "fold": f["fold"], "auc": m.get("auc"),
            "val_ids_sha1": f.get("val_ids_sha1")}
           for f in j.get("cv_folds", []) for drug, m in f["per_drug"].items()]
    return pd.DataFrame(out, columns=["drug", "fold", "auc", "val_ids_sha1"])


def paired(path_a, path_b, drop=UNTESTED):
    """Cells of two runs, inner-joined on (drug, fold). Refuses to pair folds
    whose validation sets differ (`val_ids_sha1`)."""
    a, b = cells(path_a), cells(path_b)
    m = a.merge(b, on=["drug", "fold"], suffixes=("_a", "_b"))
    bad = m[m.val_ids_sha1_a != m.val_ids_sha1_b]
    if len(bad):
        raise ValueError(f"{len(bad)} of {len(m)} cells have different validation sets; "
                         "these runs are not comparable fold-by-fold")
    m = m[~m.drug.isin(drop)]
    return m.dropna(subset=["auc_a", "auc_b"])


def _walsh(d):
    i, j = np.triu_indices(len(d), 0)
    return np.sort((d[i] + d[j]) / 2.0)


def wilcoxon_hl(diff, alpha=0.05):
    """Exact paired Wilcoxon on `diff`, the Hodges-Lehmann estimate and a
    distribution-free CI from the Walsh averages."""
    from scipy.stats import norm, wilcoxon
    d = np.asarray([x for x in diff if x == x], float)
    n = len(d)
    if n < 3 or np.allclose(d, 0):
        return {"n": n, "p": float("nan"), "hl": float("nan"),
                "lo": float("nan"), "hi": float("nan")}
    p = float(wilcoxon(d, method="exact" if n <= 25 else "auto").pvalue)
    w = _walsh(d)
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    k = max(int(np.floor(mu - norm.ppf(1 - alpha / 2) * sd)), 0)
    return {"n": n, "p": p, "hl": float(np.median(w)),
            "lo": float(w[k]), "hi": float(w[len(w) - 1 - k])}


COMPARE_COLUMNS = ("run", "label", "n_params", "d_params", "n", "mean_run", "mean_ref",
                   "delta", "hl", "lo", "hi", "wins", "p", "p_holm", "note")


def compare_table(runs, methods=(mc.DEFAULT,)):
    """Each finished arm against the canonical model, over the paired
    (drug, fold) cells. The family for Holm is the rows of this table."""
    path = dict(zip(runs.run, runs.path))
    npar = dict(zip(runs.run, runs.n_params))
    rows = []
    for a in runs.run:
        if a == "canonical" or "canonical" not in path:
            continue
        base = {"run": a, "label": ARMS.get(a, (a,))[0], "n_params": npar[a],
                "d_params": npar[a] - npar["canonical"]}
        try:
            m = paired(path[a], path["canonical"])
        except ValueError as e:
            rows.append({**base, "n": 0, "note": str(e)})
            continue
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({**base, "n": w["n"], "mean_run": float(m.auc_a.mean()),
                     "mean_ref": float(m.auc_b.mean()),
                     "delta": float(d.mean()) if len(d) else float("nan"),
                     "hl": w["hl"], "lo": w["lo"], "hi": w["hi"],
                     "wins": int((d > 0).sum()), "p": w["p"], "note": ""})
    out = pd.DataFrame(rows, columns=list(COMPARE_COLUMNS))
    if len(out):
        for m in dict.fromkeys((mc.DEFAULT, *methods)):
            out[f"p_{m}"] = mc.adjust(out.p.to_numpy(float), m)
    return out


def per_drug_delta(path_a, path_b):
    """Per drug: mean and sd over folds of (run a - run b) validation AUC."""
    m = paired(path_a, path_b, drop=())
    m = m.assign(d=m.auc_a - m.auc_b)
    g = m.groupby("drug", sort=False).d.agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"mean": "delta", "std": "sd", "count": "folds"})


# ---- TEST: bootstrap over isolates ---------------------------------------------
def _auc_fast(y, p):
    from scipy.stats import rankdata
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n0 == 0 or n1 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def _preds(path):
    f = Path(path).with_name("MULTIDRUG_test_predictions.csv")
    return pd.read_csv(f, dtype={"New_ID": str}).set_index("New_ID") if f.exists() else None


def _macro(D, drugs, idx=None):
    aucs = []
    for d in drugs:
        y, p = D[f"y_{d}"].to_numpy(), D[f"P_S_{d}"].to_numpy()
        if idx is not None:
            y, p = y[idx], p[idx]
        k = y >= 0
        aucs.append(_auc_fast(y[k], p[k]))
    return float(np.nanmean(aucs)) if np.isfinite(aucs).any() else float("nan")


def test_table(runs, n_boot=1000, seed=0):
    """Macro TEST AUC per run with a 95% bootstrap CI over test isolates, and
    the arm - canonical difference with its own CI from the SAME resamples.
    Macro is over the drugs with both classes in the test set (LEVOFLOXACIN
    drops out by itself)."""
    path = dict(zip(runs.run, runs.path))
    ref = _preds(path["canonical"]) if "canonical" in path else None
    rows = []
    for name in runs.run:
        D = _preds(path[name])
        if D is None:
            continue
        drugs = [c[2:] for c in D.columns if c.startswith("y_") and c[2:] not in UNTESTED]
        both = ref is not None and name != "canonical"
        if both:
            ids = D.index.intersection(ref.index)
            D, R = D.loc[ids], ref.loc[ids]
        rng = np.random.default_rng(seed)
        draws, diffs = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(D), len(D))
            a = _macro(D, drugs, i)
            draws.append(a)
            if both:
                diffs.append(a - _macro(R, drugs, i))
        point = _macro(D, drugs)
        row = {"run": name, "n_test": len(D), "test_auc": point,
               "lo": float(np.nanpercentile(draws, 2.5)),
               "hi": float(np.nanpercentile(draws, 97.5))}
        if both:
            row.update(d_test=point - _macro(R, drugs),
                       d_lo=float(np.nanpercentile(diffs, 2.5)),
                       d_hi=float(np.nanpercentile(diffs, 97.5)))
        rows.append(row)
    return pd.DataFrame(rows, columns=["run", "n_test", "test_auc", "lo", "hi",
                                       "d_test", "d_lo", "d_hi"])


# ---- the evidence that existed before any of these runs --------------------------
#: finished eleven-drug runs whose only difference from a reference is LESS
#: capacity somewhere: run -> (reference, what was removed)
PRIOR = {
    "df_X_NOENC_A3_L2": ("df_I_A3_L2", "drug tower without its transformer layer"),
    "df_X_MIN32_A3_L2": ("df_I_A3_L2", "drug tower width 32, no layer, 5 fields fewer"),
    "df_Z_SHAREDENC_L2": ("df_I_A3_L2", "no per-locus FiLM adapter"),
    "df_Z_NOKEYNORM_L2": ("df_I_A3_L2", "no keyed summary norm"),
    "lf_nofuse_A3_L2": ("df_Z_NODIST_L2", "no across-locus stage"),
}


def prior_table():
    """What removing capacity cost, from runs that already exist."""
    def find(run):
        for base in (ROOT / "outputs" / "results" / "drugfusion",
                     ROOT / "experiments" / "drug_latent_read" / "results"):
            p = base / run / "MULTIDRUG.json"
            if p.exists():
                return p
        return None
    rows = []
    for run, (ref, what) in PRIOR.items():
        a, b = find(run), find(ref)
        if a is None or b is None:
            continue
        ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
        m = paired(a, b)
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({"run": run, "reference": ref, "removed": what,
                     "d_params": ja["n_params"] - jb["n_params"], "n": w["n"],
                     "delta": float(d.mean()), "hl": w["hl"], "lo": w["lo"], "hi": w["hi"],
                     "p": w["p"],
                     "d_test": ja["test_macro_auc"] - jb["test_macro_auc"]})
    return pd.DataFrame(rows)
