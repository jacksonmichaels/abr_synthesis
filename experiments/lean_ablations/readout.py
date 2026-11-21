"""Load the lean-ablation runs and pair each against the canonical model.

Kept out of the notebook so the statistics are testable and the notebook stays a
read-out. Significance follows the repo's rule: exact paired Wilcoxon over
(drug, fold) cells, Hodges-Lehmann estimate with a distribution-free CI, Holm
WITHIN each family (`common.multiplicity`). LEVOFLOXACIN has no feasible test
cell in lineage 2 and is left out of every paired comparison, so the paired
mean is over 50 cells and will not equal the JSON's 11-drug `cv_auc_mean`.

Two kinds of uncertainty, never mixed: CV = sd across the five folds; TEST =
a bootstrap over the held-out isolates.

Self-contained on purpose (see experiments/README.md): the Wilcoxon is the same
few functions as experiments/drug_latent_read/readout.py, copied so this folder
can be read, re-run or thrown away as one unit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
#: the model every arm is one change to
CANONICAL_RUN = "df_Z_LEAN_L2"
CANONICAL = ROOT / "outputs" / "results" / "drugfusion" / CANONICAL_RUN / "MULTIDRUG.json"
UNTESTED = ("LEVOFLOXACIN",)

#: run folder -> (family, label, the one change). Order = every table and figure.
RUNS = {
    "la_codebook_L2":          ("codebook", "codebook", "--null-token codebook"),
    "la_nolocemb_L2":          ("codebook", "no locus_emb", "--locus-emb none"),
    "la_codebook_nolocemb_L2": ("codebook", "codebook, no locus_emb",
                                "--null-token codebook --locus-emb none"),
    "la_nofuse_L2":            ("stack", "no stage 2", "--fusion-layers 0"),
    "la_noenc_L2":             ("stack", "no drug encoder", "--drug-encoder 0"),
    "la_nofuse_noenc_L2":      ("stack", "no stage 2, no drug encoder",
                                "--fusion-layers 0 --drug-encoder 0"),
    "la_genomepos_L2":         ("position", "genome position", "--genome-pos post_film"),
    "la_genomepos_shuf_L2":    ("position", "genome position, shuffled",
                                "--genome-pos post_film_shuffled"),
}
FAMILIES = ("codebook", "stack", "position")
#: (run, reference). Every arm against the canonical model; the position arm
#: also against its own shuffled control, which is the comparison that says
#: whether the POSITION did anything (see README, "what genome position can show").
COMPARISONS = tuple((r, "canonical") for r in RUNS) + (
    ("la_genomepos_L2", "la_genomepos_shuf_L2"),)

RUN_COLUMNS = ("run", "family", "label", "change", "n_params", "d_params", "folds",
               "cv_auc", "cv_std", "test_auc", "epochs", "epoch_s", "hours", "slurm_job",
               "path", "predictions")


def _row(name, path, family, label, change):
    j = json.loads(Path(path).read_text())
    folds = j.get("cv_folds", [])
    n_ep = sum(len(f["history"]["val_auc"]) for f in folds)
    secs = j.get("seconds") or 0.0
    pred = Path(path).with_name("MULTIDRUG_test_predictions.csv")
    return {"run": name, "family": family, "label": label, "change": change,
            "n_params": j.get("n_params"), "folds": len(folds),
            # macro over all eleven trained drugs, LEVOFLOXACIN included
            "cv_auc": j.get("cv_auc_mean"), "cv_std": j.get("cv_auc_std"),
            "test_auc": j.get("test_macro_auc"), "epochs": n_ep,
            "epoch_s": secs / n_ep if n_ep else float("nan"), "hours": secs / 3600,
            "slurm_job": j.get("slurm_job"), "path": str(path),
            "predictions": str(pred) if pred.exists() else None}


def load_runs(results_dir=RESULTS, canonical=CANONICAL):
    """One row per finished run, the canonical model first. Canaries (one fold,
    a few epochs) are a does-it-run check and never a result."""
    rows = []
    if Path(canonical).exists():
        rows.append(_row("canonical", canonical, "reference", "lean (canonical)", ""))
    found = {p.parent.name: p for p in Path(results_dir).glob("*/MULTIDRUG.json")
             if not p.parent.name.startswith("canary_")}
    for name in [*RUNS, *sorted(set(found) - set(RUNS))]:
        if name in found:
            fam, label, change = RUNS.get(name, ("other", name, ""))
            try:
                rows.append(_row(name, found[name], fam, label, change))
            except (json.JSONDecodeError, KeyError):
                continue
    out = pd.DataFrame(rows, columns=list(RUN_COLUMNS))
    if len(out) and (out.run == "canonical").any():
        base = out.loc[out.run == "canonical", "n_params"].iloc[0]
        out["d_params"] = out.n_params - base
    return out


def cells(path):
    """(drug, fold) -> validation AUC, with the fold's validation-set hash."""
    j = json.loads(Path(path).read_text())
    out = [{"drug": drug, "fold": f["fold"], "auc": m.get("auc"),
            "val_ids_sha1": f.get("val_ids_sha1")}
           for f in j.get("cv_folds", []) for drug, m in f["per_drug"].items()]
    return pd.DataFrame(out, columns=["drug", "fold", "auc", "val_ids_sha1"])


def paired(path_a, path_b, drop=UNTESTED):
    """Cells of two runs, inner-joined on (drug, fold). Refuses to pair folds
    whose validation sets differ (`val_ids_sha1`), so a comparison cannot
    silently straddle two cohorts."""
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


COMPARE_COLUMNS = ("family", "run", "reference", "n", "mean_run", "mean_ref", "delta", "hl",
                   "lo", "hi", "wins", "p", "p_holm", "d_params", "note")


def compare_table(runs, comparisons=COMPARISONS, methods=(mc.DEFAULT,)):
    """One row per comparison whose two runs have both finished.

    The adjustment is WITHIN a family (`family` column): the three codebook
    arms, the three lean-stack arms, and the position arm with its control.
    A row that could not be paired carries a NaN p and does not count. A family
    that is still filling in is adjusted over the rows it has, so `p_holm` can
    only grow as its remaining runs land.
    """
    path = dict(zip(runs.run, runs.path))
    npar = dict(zip(runs.run, runs.n_params))
    rows = []
    for a, b in comparisons:
        if a not in path or b not in path:
            continue
        row = {"family": RUNS.get(a, ("other",))[0], "run": a, "reference": b,
               "d_params": npar[a] - npar[b]}
        try:
            m = paired(path[a], path[b])
        except ValueError as e:
            rows.append({**row, "n": 0, "note": str(e)})
            continue
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({**row, "n": w["n"],
                     "mean_run": float(m.auc_a.mean()), "mean_ref": float(m.auc_b.mean()),
                     "delta": float(d.mean()) if len(d) else float("nan"),
                     "hl": w["hl"], "lo": w["lo"], "hi": w["hi"],
                     "wins": int((d > 0).sum()), "p": w["p"], "note": ""})
    out = pd.DataFrame(rows, columns=list(COMPARE_COLUMNS))
    for m in dict.fromkeys((mc.DEFAULT, *methods)):
        col = f"p_{m}"
        out[col] = np.nan
        for _, idx in out.groupby("family").groups.items():
            out.loc[idx, col] = mc.adjust(out.loc[idx, "p"].to_numpy(float), m)
    return out


def per_drug_delta(path_a, path_b):
    """Per drug: mean and sd over folds of (run a - run b) validation AUC."""
    m = paired(path_a, path_b, drop=())
    m = m.assign(d=m.auc_a - m.auc_b)
    g = m.groupby("drug", sort=False).d.agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"mean": "delta", "std": "sd", "count": "folds"})


# ---- TEST: bootstrap over isolates ----------------------------------------------
def _auc(y, p):
    from scipy.stats import rankdata
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _test_columns(pred_csv):
    """{drug: (ids, y, p)} for every drug with both classes among its labelled
    held-out isolates."""
    df = pd.read_csv(pred_csv)
    out = {}
    for c in df.columns:
        if not c.startswith("y_"):
            continue
        d = c[2:]
        y, p = df[c].to_numpy(float), df[f"P_S_{d}"].to_numpy(float)
        ok = y >= 0
        if len(set(y[ok])) == 2:
            out[d] = (df.New_ID.to_numpy()[ok], y[ok], p[ok])
    return out


def test_bootstrap(pred_a, pred_b=None, n_boot=1000, seed=0):
    """Macro TEST AUC of run a over its testable drugs, with a 95% interval from
    resampling the held-out isolates (each drug's labelled isolates resampled,
    the macro recomputed).

    With `pred_b`, also the PAIRED difference a - b: both runs are scored on
    the same resampled isolates, so the interval is for the difference and not
    two overlapping marginals. Returns a dict, or None with no predictions.
    """
    if not pred_a or not Path(pred_a).exists():
        return None
    a = _test_columns(pred_a)
    b = None
    if pred_b and Path(pred_b).exists():
        b = _test_columns(pred_b)
        for d in list(a):
            if d not in b or list(a[d][0]) != list(b[d][0]):
                b = None                      # different isolates: no paired interval
                break
    rng = np.random.default_rng(seed)
    drugs = list(a)
    point = float(np.mean([_auc(a[d][1], a[d][2]) for d in drugs]))
    boots, diffs = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        va, vb = [], []
        for d in drugs:
            _, y, p = a[d]
            i = rng.integers(0, len(y), len(y))
            va.append(_auc(y[i], p[i]))
            if b is not None:
                vb.append(_auc(y[i], b[d][2][i]))
        boots[k] = np.nanmean(va)
        diffs[k] = boots[k] - np.nanmean(vb) if b is not None else np.nan
    out = {"test": point, "lo": float(np.nanpercentile(boots, 2.5)),
           "hi": float(np.nanpercentile(boots, 97.5)), "n_drugs": len(drugs)}
    if b is not None:
        pb = float(np.mean([_auc(b[d][1], b[d][2]) for d in drugs]))
        out.update(diff=point - pb, diff_lo=float(np.nanpercentile(diffs, 2.5)),
                   diff_hi=float(np.nanpercentile(diffs, 97.5)))
    return out


def test_table(runs, n_boot=1000):
    """Per run: macro TEST AUC with its bootstrap interval, and the paired
    difference to the canonical model on the same resampled isolates."""
    ref = runs.loc[runs.run == "canonical", "predictions"]
    ref = ref.iloc[0] if len(ref) else None
    rows = []
    for r in runs.itertuples():
        t = test_bootstrap(r.predictions, None if r.run == "canonical" else ref, n_boot=n_boot)
        if t is not None:
            rows.append({"run": r.run, "label": r.label, **t})
    return pd.DataFrame(rows, columns=["run", "label", "test", "lo", "hi", "n_drugs",
                                       "diff", "diff_lo", "diff_hi"])
