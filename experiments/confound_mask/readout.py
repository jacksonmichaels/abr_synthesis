"""Load the confound-mask runs and pair them.

Kept out of the notebook so the statistics are testable and the notebook stays a
read-out. A run is either a folder of per-drug JSONs (the specialists: one
LocusFusion or GenomeFusion model per drug) or one MULTIDRUG.json (DrugFusion).
Both are flattened to (run, drug, fold) cells so every comparison is the same
few lines.

Pairing. Every run trains on heldout_2/MULTIDRUG.csv, so fold k of drug d is the
same rows of that file in every run, up to cohort (the two token stores differ
by an isolate or two). Runs are paired on (drug, fold) when their split files
agree; `sha_match` reports how many paired cells also carry an identical
`val_ids_sha1`. A specialist's hash covers the isolates labelled for its drug
and DrugFusion's covers the whole fold, so across those two kinds the hashes
differ by construction and the split file is the check.

Significance follows the repo's rule: exact paired Wilcoxon over (drug, fold)
cells, Hodges-Lehmann estimate with a distribution-free CI, Holm across the
family. LEVOFLOXACIN is left out of every summary, as in the DrugFusion
read-outs. The Wilcoxon is copied from experiments/drug_latent_read so this
folder can be read, re-run or thrown away as one unit; the multiple-comparison
adjustment is shared (`common.multiplicity`), because the family is a property
of the table and not of this folder.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
OUT = ROOT / "outputs" / "results"
DLR = ROOT / "experiments" / "drug_latent_read" / "results"
UNTESTED = ("LEVOFLOXACIN",)
DRUGS = ("ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN", "KANAMYCIN",
         "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN", "ETHIONAMIDE")
SHORT = {"ISONIAZID": "INH", "RIFAMPICIN": "RIF", "ETHAMBUTOL": "EMB", "PYRAZINAMIDE": "PZA",
         "STREPTOMYCIN": "STR", "KANAMYCIN": "KAN", "AMIKACIN": "AMK", "CAPREOMYCIN": "CAP",
         "LEVOFLOXACIN": "LEVO", "MOXIFLOXACIN": "MOXI", "ETHIONAMIDE": "ETO"}

#: model id -> (family, label, locus set). A model has an unmasked and a masked run.
MODELS = {
    "lf":        ("LocusFusion", "LocusFusion x11", "19"),
    "df":        ("DrugFusion", "DrugFusion A3", "19"),
    "gf19r":     ("GenomeFusion", "GenomeFusion x11", "19r"),
    "dfg19r_A3": ("DrugFusion", "DrugFusion A3 (GF tower)", "19r"),
    "dfg19r_A6": ("DrugFusion", "DrugFusion A6 (GF tower)", "19r"),
    "gf_genome": ("GenomeFusion", "GenomeFusion x11", "genome"),
    "dfg_genome_A6": ("DrugFusion", "DrugFusion A6 (GF tower)", "genome"),
}
#: (model id, masked) -> run folder
PATHS = {
    ("lf", False): OUT / "locusfusion" / "v5_fixed_match_L2",
    ("lf", True): RESULTS / "lf_mask_L2",
    ("df", False): OUT / "drugfusion" / "df_Z_NODIST_L2",
    ("df", True): RESULTS / "df_mask_A3_L2",
    ("gf19r", False): RESULTS / "gf19r_L2",
    ("gf19r", True): RESULTS / "gf19r_mask_L2",
    ("dfg19r_A3", False): DLR / "gf19r_A3_L2",
    ("dfg19r_A3", True): RESULTS / "dfg19r_mask_A3_L2",
    ("dfg19r_A6", False): DLR / "gf19r_A6_L2",
    ("dfg19r_A6", True): RESULTS / "dfg19r_mask_A6_L2",
    ("gf_genome", False): RESULTS / "gf_genome_L2",
    ("gf_genome", True): RESULTS / "gf_genome_mask_L2",
    ("dfg_genome_A6", False): RESULTS / "dfg_genome_A6_L2",
    ("dfg_genome_A6", True): RESULTS / "dfg_genome_mask_A6_L2",
}
SPECIALISTS = ("lf", "gf19r", "gf_genome")

CELL_COLUMNS = ("model", "masked", "drug", "fold", "auc", "control_auc", "val_ids_sha1",
                "best_epoch", "cut", "split_file")
TEST_COLUMNS = ("model", "masked", "drug", "test_auc", "predictions")


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _jsons(model, masked):
    """[(drug or None, parsed JSON, folder)] for one run; [] if nothing has landed."""
    folder = PATHS[(model, masked)]
    if model in SPECIALISTS:
        out = [(d, _read(folder / f"{d}.json"), folder) for d in DRUGS]
        return [x for x in out if x[1] is not None]
    j = _read(folder / "MULTIDRUG.json")
    return [(None, j, folder)] if j is not None else []


def load():
    """(cells, tests, runs): the three frames everything else is built from."""
    cells, tests, runs = [], [], []
    for (model, masked) in PATHS:
        got = _jsons(model, masked)
        n_folds, complete, hours, jobs = [], True, 0.0, []
        for drug, j, folder in got:
            hours += (j.get("seconds") or 0.0) / 3600
            jobs.append(str(j.get("slurm_job")))
            complete &= bool(j.get("complete", True))
            n_folds.append(len(j.get("cv_folds", [])))
            for f in j.get("cv_folds", []):
                per = f["per_drug"] if drug is None else {drug: f["per_drug"][drug]}
                for d, m in per.items():
                    cells.append({"model": model, "masked": masked, "drug": d,
                                  "fold": f["fold"], "auc": m.get("auc"),
                                  "control_auc": (m.get("control") or {}).get("auc"),
                                  "val_ids_sha1": f.get("val_ids_sha1"),
                                  "best_epoch": f.get("best_epoch"),
                                  "cut": f.get("stopped_early"),
                                  "split_file": Path(j.get("split_file", "")).name})
            tag = "MULTIDRUG" if drug is None else drug
            per_t = ({d: v["test"] for d, v in j.get("per_drug", {}).items()} if drug is None
                     else {drug: j.get("test", {})})
            for d, t in per_t.items():
                tests.append({"model": model, "masked": masked, "drug": d,
                              "test_auc": t.get("auc"),
                              "predictions": str(folder / f"{tag}_test_predictions.csv")})
        fam, label, locus = MODELS[model]
        want = len(DRUGS) if model in SPECIALISTS else 1
        runs.append({"model": model, "label": label, "locus_set": locus, "masked": masked,
                     "run": PATHS[(model, masked)].name, "jobs_done": len(got),
                     "jobs_expected": want,
                     "folds": (f"{min(n_folds)}-{max(n_folds)}" if n_folds and
                               min(n_folds) != max(n_folds) else
                               (str(n_folds[0]) if n_folds else "")),
                     "complete": bool(got) and len(got) == want and complete,
                     "gpu_hours": hours if got else float("nan")})
    cells = pd.DataFrame(cells, columns=list(CELL_COLUMNS))
    tests = pd.DataFrame(tests, columns=list(TEST_COLUMNS))
    runs = pd.DataFrame(runs)
    s = summary(cells, tests)
    runs = runs.merge(s, on=["model", "masked"], how="left")
    return cells, tests, runs


def tested(df):
    return df[~df.drug.isin(UNTESTED)]


def fold_macro(cells, model, masked):
    """Macro AUC over the tested drugs, per fold. A fold counts only if every
    drug the run has reported is present in it."""
    c = tested(cells[(cells.model == model) & (cells.masked == masked)]).dropna(subset=["auc"])
    if not len(c):
        return pd.Series(dtype=float)
    n = c.drug.nunique()
    g = c.groupby("fold").auc.agg(["mean", "count"])
    return g[g["count"] == n]["mean"]


def summary(cells, tests):
    """Per run: CV macro AUC (mean and sd across folds) and TEST macro AUC, both
    over the tested drugs that have reported."""
    rows = []
    for (model, masked) in PATHS:
        fm = fold_macro(cells, model, masked)
        t = tested(tests[(tests.model == model) & (tests.masked == masked)])
        c = tested(cells[(cells.model == model) & (cells.masked == masked)])
        rows.append({"model": model, "masked": masked, "n_drugs": c.drug.nunique(),
                     "cv_auc": fm.mean() if len(fm) else np.nan,
                     "cv_sd": fm.std(ddof=0) if len(fm) else np.nan,
                     "test_auc": t.test_auc.mean() if len(t) else np.nan})
    return pd.DataFrame(rows)


# ---- pairing and statistics ----------------------------------------------------
def paired(cells, a, b):
    """(drug, fold) cells of run a and run b, each a (model, masked) pair."""
    def pick(k):
        return tested(cells[(cells.model == k[0]) & (cells.masked == k[1])]).dropna(
            subset=["auc"])
    m = pick(a).merge(pick(b), on=["drug", "fold"], suffixes=("_a", "_b"))
    return m[m.split_file_a == m.split_file_b]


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


#: the cost of the mask: each model, masked minus unmasked
MASK_COST = tuple(((m, True), (m, False)) for m in MODELS)
#: GenomeFusion (and LocusFusion) specialists against DrugFusion at a matched
#: locus set, under the mask and, for context, without it
VERSUS = tuple(((spec, masked), (df, masked))
               for masked in (True, False)
               for spec, df in (("lf", "df"), ("gf19r", "dfg19r_A3"), ("gf19r", "dfg19r_A6"),
                                ("gf_genome", "dfg_genome_A6")))

COMPARE_COLUMNS = ("a", "b", "locus_set", "n", "drugs", "sha_match", "mean_a", "mean_b",
                   "delta", "hl", "lo", "hi", "wins", "p", "p_holm")


def name(key):
    return f"{MODELS[key[0]][1]}{', masked' if key[1] else ''}"


def compare_table(cells, comparisons, methods=(mc.DEFAULT,)):
    """One row per comparison in which both runs have reported cells; a minus b.

    `p_holm` is always present and is what the notebook reports. `methods` adds
    one `p_<method>` column per extra adjustment from `common.multiplicity`
    (`methods=mc.METHODS` for all six); the family is the rows of this table, so
    which comparisons are passed in is what every adjusted p depends on.
    """
    rows = []
    for a, b in comparisons:
        m = paired(cells, a, b)
        if not len(m):
            continue
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({"a": name(a), "b": name(b), "locus_set": MODELS[a[0]][2], "n": w["n"],
                     "drugs": m.drug.nunique(),
                     "sha_match": int((m.val_ids_sha1_a == m.val_ids_sha1_b).sum()),
                     "mean_a": float(m.auc_a.mean()), "mean_b": float(m.auc_b.mean()),
                     "delta": float(d.mean()), "hl": w["hl"], "lo": w["lo"], "hi": w["hi"],
                     "wins": int((d > 0).sum()), "p": w["p"]})
    out = pd.DataFrame(rows, columns=list(COMPARE_COLUMNS))
    if len(out):
        for m in dict.fromkeys((mc.DEFAULT, *methods)):
            out[f"p_{m}"] = mc.adjust(out.p.to_numpy(float), m)
    return out


def per_drug_delta(cells, a, b, col="auc"):
    """Per drug: mean and sd over folds of (run a - run b)."""
    m = paired(cells, a, b)
    if col != "auc":
        m = m.dropna(subset=[f"{col}_a", f"{col}_b"])
    if not len(m):
        return pd.DataFrame(columns=["drug", "delta", "sd", "folds"])
    m = m.assign(d=m[f"{col}_a"] - m[f"{col}_b"])
    g = m.groupby("drug").d.agg(["mean", lambda x: x.std(ddof=0), "count"]).reset_index()
    g.columns = ["drug", "delta", "sd", "folds"]
    return g.set_index("drug").reindex([d for d in DRUGS if d in set(g.drug)]).reset_index()


def per_drug_cv(cells, key):
    """Per drug: CV mean and sd across folds for one run."""
    c = tested(cells[(cells.model == key[0]) & (cells.masked == key[1])]).dropna(subset=["auc"])
    g = c.groupby("drug").auc.agg(["mean", lambda x: x.std(ddof=0)]).reset_index()
    g.columns = ["drug", "auc", "sd"]
    return g.set_index("drug").reindex([d for d in DRUGS if d in set(g.drug)]).reset_index()


# ---- TEST: bootstrap over isolates ----------------------------------------------
def _auc(y, p):
    from scipy.stats import rankdata
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def test_bootstrap(tests, key, n_boot=1000, seed=0):
    """Macro TEST AUC over the tested drugs with a 95% interval from resampling
    the held-out isolates (each drug's labelled isolates resampled, the macro
    recomputed). Returns (macro, lo, hi, n_drugs) or None."""
    t = tested(tests[(tests.model == key[0]) & (tests.masked == key[1])])
    cols = []
    for path, grp in t.groupby("predictions"):
        if not Path(path).exists():
            continue
        df = pd.read_csv(path)
        for d in grp.drug:
            if f"y_{d}" not in df:
                continue
            y, p = df[f"y_{d}"].to_numpy(float), df[f"P_S_{d}"].to_numpy(float)
            ok = y >= 0
            if len(set(y[ok])) == 2:
                cols.append((y[ok], p[ok]))
    if not cols:
        return None
    rng = np.random.default_rng(seed)
    point = float(np.mean([_auc(y, p) for y, p in cols]))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        vals = []
        for y, p in cols:
            i = rng.integers(0, len(y), len(y))
            vals.append(_auc(y[i], p[i]))
        boots[b] = np.nanmean(vals)
    return point, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5)), \
        len(cols)


# ---- what the mask is ---------------------------------------------------------
def mask_counts():
    """Per drug: loci kept of the 19, and loci hidden at 19r and on the genome."""
    from modalities.confound import hidden_matrix
    from modalities.loader import LOCI_19
    from models.genomefusion.partition import load_or_build
    from models.genomefusion.train import base_19r, confound_loci
    H = hidden_matrix(list(DRUGS), LOCI_19)
    part = load_or_build()
    b19 = base_19r(part)
    rows = []
    for i, d in enumerate(DRUGS):
        hid = confound_loci(part, d)
        rows.append({"drug": d, "kept of the 19": int((~H[i]).sum()),
                     "19r kept": int(len(b19) - np.isin(b19, hid).sum()),
                     "19r total": int(len(b19)), "genome hidden": int(len(hid)),
                     "genome total": len(part.loci)})
    return pd.DataFrame(rows)
