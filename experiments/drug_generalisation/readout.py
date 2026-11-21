"""Read-out statistics for experiments/drug_generalisation.

Kept out of the notebook so the numbers are testable. The gate is the one the
README fixed before running:

  * an arm is judged on the drugs it NEVER trained on (six; three for
    `dg_wide_L2`), not on trained-drug CV;
  * a held-out drug has one score -- the best fold's model on TEST -- so the
    unit is the isolate: a paired bootstrap over the isolates labelled for that
    drug, the same resampled isolates on both sides, 95% CI of the difference;
  * an arm must beat ALL THREE of (a) its own nearest-trained-drug substitute
    (the substitute's logit column of the same model, read against the held-out
    drug's labels), (b) the same drug's score in `dg_shuf_L2`, and (c) the
    drug-blind floor, the same drug's score in `dg_blind_L2`.

Two kinds of uncertainty, never mixed: CV = sd across the five folds; TEST = a
bootstrap over the held-out-lineage isolates.

Traps this module handles explicitly:
  * drugs with an empty gene list (PAS, cycloserine, amoxicillin) share one
    drug vector, hence one score column -- `score_groups` finds identical
    columns from the predictions themselves and the gate marks those rows
    `shared_vector`; they are one result read against three label sets;
  * `dg_wide_L2` trained those three, so its never-trained set is read from its
    own `trained_drugs`, not assumed;
  * a 17-drug run's `test_macro_auc` averages all 17 drugs; every trained-drug
    number here is recomputed over the eleven (ten on TEST / in paired cells:
    LEVOFLOXACIN is excluded as everywhere in the repo).

Self-contained on purpose (experiments/README.md): the Wilcoxon is the same few
functions as experiments/lean_ablations/readout.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
SHARED = ROOT / "outputs" / "results" / "drugfusion"
BASELINE = "df_TESTDRUGS_L2"            # shared run, NOT a folder here
CV_REFERENCE = "df_Z_NODIST_L2"         # README: trained-drug CV is read against it
SHUFFLED, BLIND = "dg_shuf_L2", "dg_blind_L2"
UNTESTED = ("LEVOFLOXACIN",)
ELEVEN = ("ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN",
          "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN",
          "ETHIONAMIDE")
N_BOOT = 2000

#: run -> (label, flags beyond the common set, role). Order = every table/figure.
#: role: "baseline" and "arm" are judged by the gate; "reference" runs are what
#: the gate is read against and get no verdict of their own.
RUNS = {
    BASELINE:          ("baseline", "", "baseline"),
    "dg_shuf_L2":      ("shuffled features", "--shuffle-features 0", "reference"),
    "dg_blind_L2":     ("drug-blind", "--drug-block-ablate genes,class,chem", "reference"),
    "dg_abl_class_L2": ("no class block", "--drug-block-ablate class", "arm"),
    "dg_abl_chem_L2":  ("no chem block", "--drug-block-ablate chem", "arm"),
    "dg_abl_genes_L2": ("no gene block", "--drug-block-ablate genes", "arm"),
    "dg_drop_L2":      ("block dropout 0.3", "--drug-block-dropout 0.3", "arm"),
    "dg_wide_L2":      ("14 trained drugs", "--train-extra PAS CYS AMX", "arm"),
    "dg_rotate_L2":    ("rotate 1 drug/epoch", "--rotate-holdout 1", "arm"),
    "dg_rotate3_L2":   ("rotate 3 drugs/epoch", "--rotate-holdout 3", "arm"),
}

SHORT = {"ISONIAZID": "INH", "RIFAMPICIN": "RIF", "ETHAMBUTOL": "EMB", "PYRAZINAMIDE": "PZA",
         "STREPTOMYCIN": "STR", "KANAMYCIN": "KAN", "AMIKACIN": "AMK", "CAPREOMYCIN": "CAP",
         "LEVOFLOXACIN": "LFX", "MOXIFLOXACIN": "MXF", "ETHIONAMIDE": "ETO",
         "OFLOXACIN": "OFX", "PROTHIONAMIDE": "PTH", "PARA-AMINOSALICYLIC_ACID": "PAS",
         "CYCLOSERINE": "CYS", "AMOXICILLIN": "AMX", "RIFABUTIN": "RFB"}


def short(d):
    return SHORT.get(d, d)


def run_path(name):
    base = SHARED if name in (BASELINE, CV_REFERENCE) else RESULTS
    return base / name / "MULTIDRUG.json"


def _json(name):
    return json.loads(run_path(name).read_text())


def pred_path(name):
    return run_path(name).with_name("MULTIDRUG_test_predictions.csv")


# ---------------------------------------------------------------- completion

def load_runs(queue=None):
    """One row per EXPECTED run, finished or not. `queue` is an optional
    {job name: state} from squeue, shown for runs with no JSON yet."""
    rows = []
    for name, (label, flags, role) in RUNS.items():
        p = run_path(name)
        row = {"run": name, "label": label, "role": role, "flags": flags,
               "state": "not finished", "folds": 0, "n_trained": np.nan,
               "never_trained": "", "cv_trained": np.nan, "cv_sd": np.nan,
               "n_params": np.nan, "hours": np.nan, "slurm_job": None,
               "predictions": False}
        if queue and name in queue:
            row["state"] = f"not finished ({queue[name].lower()})"
        if p.exists():
            try:
                j = json.loads(p.read_text())
            except json.JSONDecodeError:
                rows.append(row)
                continue
            folds = j.get("cv_folds", [])
            # macro over the ORIGINAL eleven in every run, so dg_wide_L2 (14
            # trained) is on the same footing; LEVOFLOXACIN included, as the
            # runner's own trained-drug macro does
            m = [float(np.nanmean([f["per_drug"][d]["auc"] for d in ELEVEN])) for f in folds]
            row.update(state="finished" if len(folds) == 5 else f"partial ({len(folds)} folds)",
                       folds=len(folds), n_trained=len(j["trained_drugs"]),
                       never_trained=" ".join(short(d) for d in never_trained(j)),
                       cv_trained=float(np.mean(m)) if m else np.nan,
                       cv_sd=float(np.std(m)) if m else np.nan,
                       n_params=j.get("n_params"), hours=(j.get("seconds") or 0) / 3600,
                       slurm_job=j.get("slurm_job"), predictions=pred_path(name).exists())
        rows.append(row)
    return pd.DataFrame(rows)


def finished(runs, roles=("baseline", "arm", "reference")):
    r = runs[(runs.state == "finished") & runs.predictions & runs.role.isin(roles)]
    return list(r.run)


def never_trained(j):
    """The drugs a run scored without ever putting them in the loss."""
    trained = set(j["trained_drugs"])
    return [d for d in j["drugs"] if d not in trained]


def substitutes(j):
    """{held-out drug: (nearest TRAINED drug, cosine)} as the runner chose it."""
    return {h["drug"]: (h["nearest_trained_drug"], h["nearest_cosine"])
            for h in (j.get("held_out_all") or [])}


# ---------------------------------------------------------------- predictions

_PRED = {}


def preds(name):
    if name not in _PRED:
        _PRED[name] = pd.read_csv(pred_path(name)).set_index("New_ID")
    return _PRED[name]


def score_groups(name, tol=0.0):
    """Sets of drugs whose TEST score columns are identical row for row -- i.e.
    drugs the model cannot tell apart. Read from the predictions, not assumed."""
    P = preds(name)
    cols = [c[4:] for c in P.columns if c.startswith("P_S_")]
    groups = []
    for d in cols:
        for g in groups:
            if np.max(np.abs(P["P_S_" + d].values - P["P_S_" + g[0]].values)) <= tol:
                g.append(d)
                break
        else:
            groups.append([d])
    return [g for g in groups if len(g) > 1]


def _rank_auc(y, p):
    """AUC along the last axis; y in {0, 1}. NaN where a row has one class."""
    from scipy.stats import rankdata
    r = rankdata(p, axis=-1)
    n1 = y.sum(-1)
    n0 = y.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (np.where(y == 1, r, 0.0).sum(-1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return np.where((n1 > 0) & (n0 > 0), a, np.nan)


class DrugBootstrap:
    """One held-out drug's labelled TEST isolates and ONE set of resamples, so
    every column scored through it is paired with every other."""

    def __init__(self, drug, ids, y, n_boot=N_BOOT, seed=0, loader=None):
        """`loader` resolves a run name to its predictions frame; it defaults to
        this module's `preds`, so another experiment folder can reuse the
        bootstrap over ITS runs by passing its own (`experiments/drug_arbitrary`
        does) without a second copy of the resampling."""
        self.drug, self.ids, self.y = drug, ids, y.astype(int)
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
        self.loader = loader or preds
        self._cache = {}

    def score(self, run, column):
        """(point AUC, bootstrap AUCs) of `run`'s logit column for drug `column`
        read against THIS drug's labels."""
        key = (run, column)
        if key not in self._cache:
            P = self.loader(run)
            y_run = P.loc[self.ids, "y_" + self.drug].values
            if not np.array_equal(y_run.astype(int), self.y):
                raise ValueError(f"{run}: labels for {self.drug} differ from the baseline's")
            p = P.loc[self.ids, "P_S_" + column].values
            self._cache[key] = (float(_rank_auc(self.y, p)),
                                _rank_auc(self.y[self.idx], p[self.idx]))
        return self._cache[key]


def drug_bootstrap(drug, n_boot=N_BOOT, seed=0, label_run=BASELINE):
    P = preds(label_run)
    y = P["y_" + drug]
    keep = y.isin([0.0, 1.0])
    return DrugBootstrap(drug, list(P.index[keep]), y[keep].values, n_boot, seed)


def _ci(b):
    b = b[~np.isnan(b)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (np.nan,) * 2


def _diff(a, b):
    """point difference and 95% CI of a - b, both (point, boot) from one DrugBootstrap."""
    lo, hi = _ci(a[1] - b[1])
    return a[0] - b[0], lo, hi


# ---------------------------------------------------------------- the gate

GATE_REFS = ("substitute", "shuffled", "blind")


def gate_table(runs, n_boot=N_BOOT, seed=0):
    """One row per (run, never-trained drug): own-vector TEST AUC with its
    bootstrap CI and the three paired differences the README requires.
    `pass` is True only when all three CIs lie above zero; it is left empty for
    the two reference runs and whenever a reference run has not finished."""
    done = finished(runs)
    if BASELINE not in done:
        return pd.DataFrame()
    role = dict(zip(runs.run, runs.role))
    label = dict(zip(runs.run, runs.label))
    boots, rows = {}, []
    for name in done:
        j = _json(name)
        sub = substitutes(j)
        groups = score_groups(name)
        same = {d: " ".join(short(x) for x in g if x != d) for g in groups for d in g}
        for drug in never_trained(j):
            B = boots.setdefault(drug, drug_bootstrap(drug, n_boot, seed))
            own = B.score(name, drug)
            lo, hi = _ci(own[1])
            row = {"run": name, "label": label[name], "role": role[name], "drug": drug,
                   "n": len(B.y), "n_R": int((B.y == 0).sum()),
                   # the drugs whose score column is identical to this one's
                   "same_scores_as": same.get(drug, ""),
                   "own": own[0], "own_lo": lo, "own_hi": hi,
                   "substitute_drug": sub.get(drug, (None,))[0],
                   "cosine": sub.get(drug, (None, np.nan))[1]}
            refs = {}
            if drug in sub:
                refs["substitute"] = B.score(name, sub[drug][0])
                row["substitute_auc"] = refs["substitute"][0]
                row["substitute_lo"], row["substitute_hi"] = _ci(refs["substitute"][1])
            if SHUFFLED in done and name != SHUFFLED:
                refs["shuffled"] = B.score(SHUFFLED, drug)
            if BLIND in done and name != BLIND:
                refs["blind"] = B.score(BLIND, drug)
            for r in GATE_REFS:
                d, dl, dh = _diff(own, refs[r]) if r in refs else (np.nan,) * 3
                row.update({f"d_{r}": d, f"d_{r}_lo": dl, f"d_{r}_hi": dh})
            if role[name] != "reference" and all(r in refs for r in GATE_REFS):
                row["pass"] = bool(all(row[f"d_{r}_lo"] > 0 for r in GATE_REFS))
            else:
                row["pass"] = None
            rows.append(row)
    return pd.DataFrame(rows)


def _units(g):
    """Never-trained drugs of one run, grouped into independent results: drugs
    with identical score columns are ONE score read against several label sets."""
    units, seen = [], set()
    for r in g.itertuples():
        if r.drug in seen:
            continue
        mates = {d for d in g.drug if short(d) in r.same_scores_as.split()}
        unit = [r.drug, *sorted(mates)]
        seen.update(unit)
        units.append(unit)
    return units


def gate_summary(gate):
    """Per judged run: how many never-trained drugs clear all three references.
    Held-out drugs sharing one score column are counted once (`units`); such a
    unit passes only if every one of its label sets passes."""
    rows = []
    for name, g in gate[gate.role != "reference"].groupby("run", sort=False):
        ok = dict(zip(g.drug, g["pass"].fillna(False).astype(bool)))
        units = _units(g)
        rows.append({"run": name, "label": g.label.iloc[0], "drugs": len(g),
                     "units": len(units),
                     "units_passing": sum(all(ok[d] for d in u) for u in units),
                     "drugs_passing": int(sum(ok.values())),
                     "beats_substitute": int((g.d_substitute_lo > 0).sum()),
                     "below_substitute": int((g.d_substitute_hi < 0).sum()),
                     "beats_shuffled": int((g.d_shuffled_lo > 0).sum()),
                     "beats_blind": int((g.d_blind_lo > 0).sum()),
                     "mean_own": g.own.mean(), "mean_d_substitute": g.d_substitute.mean(),
                     "mean_d_shuffled": g.d_shuffled.mean(), "mean_d_blind": g.d_blind.mean()})
    return pd.DataFrame(rows)


def arm_vs_baseline(runs, n_boot=N_BOOT, seed=0):
    """Own-vector AUC of each arm minus the baseline's, per never-trained drug,
    paired bootstrap over isolates: did the training-time change move a new
    drug at all?"""
    done = finished(runs, roles=("arm",))
    if BASELINE not in finished(runs):
        return pd.DataFrame()
    label = dict(zip(runs.run, runs.label))
    boots, rows = {}, []
    for name in done:
        for drug in never_trained(_json(name)):
            B = boots.setdefault(drug, drug_bootstrap(drug, n_boot, seed))
            d, lo, hi = _diff(B.score(name, drug), B.score(BASELINE, drug))
            rows.append({"run": name, "label": label[name], "drug": drug,
                         "arm": B.score(name, drug)[0], "baseline": B.score(BASELINE, drug)[0],
                         "diff": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- trained drugs

def cells(name):
    j = _json(name)
    out = [{"drug": drug, "fold": f["fold"], "auc": m.get("auc"),
            "val_ids_sha1": f.get("val_ids_sha1")}
           for f in j.get("cv_folds", []) for drug, m in f["per_drug"].items()]
    return pd.DataFrame(out, columns=["drug", "fold", "auc", "val_ids_sha1"])


def paired(a, b, drop=UNTESTED):
    """(fold, drug) cells of two runs on the drugs BOTH trained; refuses folds
    whose validation sets differ."""
    both = set(_json(a)["trained_drugs"]) & set(_json(b)["trained_drugs"])
    m = cells(a).merge(cells(b), on=["drug", "fold"], suffixes=("_a", "_b"))
    if (m.val_ids_sha1_a != m.val_ids_sha1_b).any():
        raise ValueError(f"{a} vs {b}: validation sets differ")
    m = m[m.drug.isin(both) & ~m.drug.isin(drop)]
    return m.dropna(subset=["auc_a", "auc_b"])


def _walsh(d):
    i, j = np.triu_indices(len(d), 0)
    return np.sort((d[i] + d[j]) / 2.0)


def wilcoxon_hl(diff, alpha=0.05):
    from scipy.stats import norm, wilcoxon
    d = np.asarray([x for x in diff if x == x], float)
    n = len(d)
    if n < 3 or np.allclose(d, 0):
        return {"n": n, "p": np.nan, "hl": np.nan, "lo": np.nan, "hi": np.nan}
    p = float(wilcoxon(d, method="exact" if n <= 25 else "auto").pvalue)
    w = _walsh(d)
    mu, sd = n * (n + 1) / 4.0, np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    k = max(int(np.floor(mu - norm.ppf(1 - alpha / 2) * sd)), 0)
    return {"n": n, "p": p, "hl": float(np.median(w)), "lo": float(w[k]),
            "hi": float(w[len(w) - 1 - k])}


def trained_cv_table(runs, reference=CV_REFERENCE):
    """Each finished run against `reference` over the scorable (fold, drug)
    cells of the eleven trained drugs; Holm across the family. NOT the
    criterion for these arms (README) -- shown so a trained-drug cost is seen."""
    rows = []
    label = dict(zip(runs.run, runs.label))
    if not run_path(reference).exists():
        return pd.DataFrame()
    for name in finished(runs):
        if name == reference:
            continue
        try:
            m = paired(name, reference)
        except ValueError as e:
            rows.append({"run": name, "label": label[name], "n": 0, "note": str(e)})
            continue
        d = (m.auc_a - m.auc_b).values
        s = wilcoxon_hl(d)
        rows.append({"run": name, "label": label[name], "n": s["n"],
                     "mean_run": m.auc_a.mean(), "mean_ref": m.auc_b.mean(),
                     "delta": d.mean(), "hl": s["hl"], "lo": s["lo"], "hi": s["hi"],
                     "p": s["p"],
                     "note": "one score group per token count; not comparable"
                     if name == BLIND else ""})
    out = pd.DataFrame(rows)
    if len(out) and "p" in out:
        ok = out.p.notna()
        out.loc[ok, "p_holm"] = mc.adjust(out.loc[ok, "p"].values, "holm")
    return out


def trained_test_table(runs, n_boot=1000, seed=0):
    """Macro TEST AUC over the ten testable TRAINED drugs (the eleven minus
    LEVOFLOXACIN), bootstrap over isolates, and the paired difference to the
    baseline on the same resampled isolates. Recomputed from the predictions:
    the JSON's `test_macro_auc` averages all 17 drugs."""
    done = finished(runs)
    if BASELINE not in done:
        return pd.DataFrame()
    drugs = [d for d in _json(BASELINE)["trained_drugs"] if d not in UNTESTED]
    ids = list(preds(BASELINE).index)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    label = dict(zip(runs.run, runs.label))

    def macro(name):
        P = preds(name).loc[ids]
        pt, bt = [], []
        for d in drugs:
            y = P["y_" + d].values
            p = P["P_S_" + d].values
            keep = np.isin(y, (0.0, 1.0))
            pt.append(float(_rank_auc(y[keep].astype(int), p[keep])))
            yb, pb = y[idx], p[idx]
            # unlabelled isolates get a label that never counts: mask by weight
            a = np.full(n_boot, np.nan)
            for b in range(n_boot):
                k = np.isin(yb[b], (0.0, 1.0))
                a[b] = _rank_auc(yb[b][k].astype(int), pb[b][k])
            bt.append(a)
        return float(np.mean(pt)), np.nanmean(np.vstack(bt), axis=0)

    base = macro(BASELINE)
    rows = []
    for name in done:
        m = base if name == BASELINE else macro(name)
        lo, hi = _ci(m[1])
        d, dl, dh = (0.0, np.nan, np.nan) if name == BASELINE else _diff(m, base)
        rows.append({"run": name, "label": label[name], "test_trained": m[0], "lo": lo,
                     "hi": hi, "diff": d, "diff_lo": dl, "diff_hi": dh})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the probe

def probe(which="probe"):
    p = RESULTS / which / "probe.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def exchange_matrix(P, held_out_only=True):
    """rows = target drug (each from the run that held it out), columns = the
    drug vector used to score it; no knockout. Point AUCs on TEST."""
    q = P[P.knockout == "none"]
    if held_out_only:
        q = q[q.held_out]
    return q.pivot_table(index="drug", columns="vector", values="auc", sort=False)


def exchange_summary(P):
    """Per held-out drug: its own vector's AUC, its rank among all vectors, the
    best other vector, and the drug-blind floor (all three blocks knocked out)."""
    rows = []
    q = P[P.held_out]
    for (run, drug), g in q.groupby(["run", "drug"], sort=False):
        n = g[g.knockout == "none"]
        own = n[n.own].auc.iloc[0]
        others = n[~n.own].sort_values("auc", ascending=False)
        floor = g[(g.knockout == "genes,class,chem") & g.own].auc
        rows.append({"run": run, "drug": drug, "n": int(n.n_labelled.iloc[0]),
                     "own": own, "rank_of_own": int((n.auc > own).sum()) + 1,
                     "n_vectors": len(n), "best_other": others.vector.iloc[0],
                     "best_other_auc": others.auc.iloc[0],
                     "blind_floor": float(floor.iloc[0]) if len(floor) else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["own_minus_floor"] = out.own - out.blind_floor
    return out


def knockout_table(P):
    """Mean own-vector AUC by scoring-time knockout, held-out drugs and trained
    drugs apart (a mean of point AUCs across runs and drugs; descriptive)."""
    q = P[P.own]
    t = q.groupby(["knockout", "held_out"], sort=False).auc.mean().unstack()
    t.columns = ["held-out" if c else "trained" for c in t.columns]
    base = t.loc["none"]
    for c in list(t.columns):
        t[c + " (change)"] = t[c] - base[c]
    return t
