"""Load the confound-augmentation runs and pair them. (Sketch: no run has
landed yet, so every frame here is empty until `submit.sh` has been run.)

A cell is (run, eval regime, drug, fold). The new thing this read-out has to
carry that `experiments/confound_mask/readout.py` did not is the EVAL REGIME:
one run can report two scores from one set of weights (`--mask-eval both`), the
primary under the regime it was trained with and `secondary_eval` under the
other. Keeping the regime in the frame is what stops the two being averaged
together by accident.

The four quantities, kept apart (README):

    A  retrained-mask cost   fixed-mask-trained masked  - full-trained unmasked
    B  scoring-time cost     one full checkpoint: masked - unmasked
    C  pass condition        stochastic unmasked        - full unmasked
    D  reliance              one checkpoint: masked - unmasked, aug against full

C is the claim this folder makes; A is the measurement the previous folder made.
They are not comparable and nothing here averages them.

Significance follows the repo's rule: exact paired Wilcoxon over (drug, fold)
cells, Hodges-Lehmann with a distribution-free CI, Holm WITHIN a family
(`common.multiplicity`). The families are fixed in the README before any run:
C (m = 2), D (m = 2), M (m = 1). The Wilcoxon is copied from
`experiments/confound_mask` so this folder reads as one unit.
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
CM = ROOT / "experiments" / "confound_mask" / "results"
UNTESTED = ("LEVOFLOXACIN",)
DRUGS = ("ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN",
         "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN",
         "ETHIONAMIDE")
SHORT = {"ISONIAZID": "INH", "RIFAMPICIN": "RIF", "ETHAMBUTOL": "EMB",
         "PYRAZINAMIDE": "PZA", "STREPTOMYCIN": "STR", "KANAMYCIN": "KAN",
         "AMIKACIN": "AMK", "CAPREOMYCIN": "CAP", "LEVOFLOXACIN": "LEVO",
         "MOXIFLOXACIN": "MOXI", "ETHIONAMIDE": "ETO"}

#: run id -> (model, label, train regime, folder, kind)
#:   kind: "specialist" = one JSON per drug, "multidrug" = one MULTIDRUG.json,
#:         "rescore"    = score_checkpoints.py output (one JSON per checkpoint)
#:   train regime: "full" | "fixed_drop" | "fixed_forward" | "stochastic" | "-"
RUNS = {
    "lf_full":      ("lf", "LocusFusion x11", "full",
                     OUT / "locusfusion" / "v5_fixed_match_L2", "specialist"),
    "df_full":      ("df", "DrugFusion A3", "full",
                     OUT / "drugfusion" / "df_Z_NODIST_L2", "multidrug"),
    "lf_mask":      ("lf", "LocusFusion x11, dropped axis", "fixed_drop",
                     CM / "lf_mask_L2", "specialist"),
    "df_mask":      ("df", "DrugFusion A3, masked", "fixed_forward",
                     CM / "df_mask_A3_L2", "multidrug"),
    "lf_fwdmask":   ("lf", "LocusFusion x11, forward mask", "fixed_forward",
                     RESULTS / "lf_fwdmask_L2", "specialist"),
    "lf_aug50":     ("lf", "LocusFusion x11, p=0.5", "stochastic",
                     RESULTS / "lf_aug50_L2", "specialist"),
    "df_aug50":     ("df", "DrugFusion A3, p=0.5", "stochastic",
                     RESULTS / "df_aug50_A3_L2", "multidrug"),
    "rs_lf_full":   ("lf", "LocusFusion x11 checkpoints", "-",
                     RESULTS / "rescore_lf_full_L2", "rescore"),
    "rs_df_full":   ("df", "DrugFusion A3 checkpoint", "-",
                     RESULTS / "rescore_df_full_L2", "rescore"),
    "rs_df_mask":   ("df", "DrugFusion A3 masked checkpoint", "-",
                     RESULTS / "rescore_df_mask_L2", "rescore"),
}
#: the regime a run's PRIMARY numbers are taken under, by train regime
PRIMARY = {"full": "off", "fixed_drop": "fixed", "fixed_forward": "fixed",
           "stochastic": "off", "-": None}

CELL_COLUMNS = ("run", "model", "train_regime", "eval_regime", "drug", "fold", "auc",
                "control_auc", "val_ids_sha1", "best_epoch", "split_file", "source")


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _jsons(run):
    """[(drug or None, parsed JSON)] for one run; [] if nothing has landed."""
    _, _, _, folder, kind = RUNS[run]
    if kind == "multidrug":
        j = _read(folder / "MULTIDRUG.json")
        return [(None, j)] if j else []
    out = [(d, _read(folder / f"{d}.json")) for d in DRUGS]
    out = [(d, j) for d, j in out if j is not None]
    if kind == "rescore" and not out:                     # a DrugFusion re-score
        j = _read(folder / "MULTIDRUG.json")
        return [(None, j)] if j else []
    return out


def _trainer_cells(run, drug, j):
    """Cells from a trainer JSON: the primary regime, plus `secondary_eval` if
    the run was asked for both."""
    model, _, train_regime, _, _ = RUNS[run]
    # the regime the primary numbers are under: what the run recorded, else what
    # its train regime implies (an unmasked run has no confound_mask block)
    regime = ((j.get("confound_mask") or {}).get("eval_regime")
              or PRIMARY[train_regime])
    rows = []
    for f in j.get("cv_folds", []):
        per = f["per_drug"] if drug is None else {drug: f["per_drug"][drug]}
        for d, m in per.items():
            rows.append({"run": run, "model": model, "train_regime": train_regime,
                         "eval_regime": regime, "drug": d, "fold": f["fold"],
                         "auc": m.get("auc"),
                         "control_auc": (m.get("control") or {}).get("auc"),
                         "val_ids_sha1": f.get("val_ids_sha1"),
                         "best_epoch": f.get("best_epoch"),
                         "split_file": Path(j.get("split_file", "")).name,
                         "source": "cv"})
    sec = j.get("secondary_eval")
    if sec:
        for f in sec.get("cv_folds", []):
            per = f["per_drug"] if drug is None else {drug: f["per_drug"][drug]}
            for d, m in per.items():
                rows.append({"run": run, "model": model, "train_regime": train_regime,
                             "eval_regime": sec["regime"], "drug": d, "fold": f["fold"],
                             "auc": m.get("auc"), "control_auc": None,
                             "val_ids_sha1": None, "best_epoch": None,
                             "split_file": Path(j.get("split_file", "")).name,
                             "source": "cv_secondary"})
    return rows


def _rescore_cells(run, drug, j):
    """Cells from score_checkpoints.py: one fold, both regimes, same weights."""
    model, _, _, _, _ = RUNS[run]
    rows = []
    for regime, block in (j.get("val") or {}).items():
        for d, m in block["per_drug"].items():
            if drug is not None and d != drug:
                continue
            rows.append({"run": run, "model": model,
                         "train_regime": j.get("trained_regime", "-"),
                         "eval_regime": regime, "drug": d, "fold": j.get("fold"),
                         "auc": m.get("auc"), "control_auc": None,
                         "val_ids_sha1": j.get("val_ids_sha1"), "best_epoch": None,
                         "split_file": Path(j.get("split_file", "")).name,
                         "source": "rescore"})
    return rows


def load():
    """(cells, runs): the two frames everything else is built from."""
    cells, runs = [], []
    for run, (model, label, train_regime, folder, kind) in RUNS.items():
        got = _jsons(run)
        for drug, j in got:
            cells += (_rescore_cells(run, drug, j) if kind == "rescore"
                      else _trainer_cells(run, drug, j))
        # one JSON per drug for the specialists, and for a re-score OF the
        # specialists (one checkpoint per drug was saved)
        want = len(DRUGS) if kind == "specialist" or (kind == "rescore" and model == "lf") else 1
        runs.append({"run": run, "model": model, "label": label,
                     "train_regime": train_regime, "kind": kind,
                     "folder": str(folder), "jobs_done": len(got), "jobs_expected": want,
                     "complete": bool(got) and len(got) == want
                     and all(bool(j.get("complete", True)) for _, j in got),
                     "gpu_hours": sum((j.get("seconds") or 0) / 3600 for _, j in got)})
    cells = pd.DataFrame(cells, columns=list(CELL_COLUMNS))
    return cells, pd.DataFrame(runs)


def tested(df):
    return df[~df.drug.isin(UNTESTED)]


def pick(cells, key):
    """The cells of one (run, eval regime)."""
    run, regime = key
    c = cells[(cells.run == run) & (cells.eval_regime == regime)]
    return tested(c).dropna(subset=["auc"])


# ---- statistics ----------------------------------------------------------------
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


def paired(cells, a, b):
    """(drug, fold) cells of two (run, eval regime) keys, same split file."""
    m = pick(cells, a).merge(pick(cells, b), on=["drug", "fold"], suffixes=("_a", "_b"))
    return m[m.split_file_a == m.split_file_b]


COMPARE_COLUMNS = ("a", "b", "n", "drugs", "mean_a", "mean_b", "delta", "hl", "lo", "hi",
                   "wins", "p", "p_holm")


def name(key):
    return f"{RUNS[key[0]][1]}, eval {key[1]}"


def compare_table(cells, comparisons, methods=(mc.DEFAULT,)):
    """One row per comparison, a minus b. The family is the rows of this table,
    so the README's families are passed in one at a time and never merged."""
    rows = []
    for a, b in comparisons:
        m = paired(cells, a, b)
        if not len(m):
            continue
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({"a": name(a), "b": name(b), "n": w["n"], "drugs": m.drug.nunique(),
                     "mean_a": float(m.auc_a.mean()), "mean_b": float(m.auc_b.mean()),
                     "delta": float(d.mean()), "hl": w["hl"], "lo": w["lo"], "hi": w["hi"],
                     "wins": int((d > 0).sum()), "p": w["p"]})
    out = pd.DataFrame(rows, columns=list(COMPARE_COLUMNS))
    if len(out):
        for meth in dict.fromkeys((mc.DEFAULT, *methods)):
            out[f"p_{meth}"] = mc.adjust(out.p.to_numpy(float), meth)
    return out


def drop(cells, run):
    """Quantity D for one run: per (drug, fold), masked minus unmasked from the
    SAME weights. Needs the run to have both regimes."""
    m = paired(cells, (run, "fixed"), (run, "off"))
    if not len(m):
        return pd.DataFrame(columns=["drug", "fold", "d"])
    return m.assign(d=m.auc_a - m.auc_b)[["drug", "fold", "d"]]


def reliance_table(cells, pairs, methods=(mc.DEFAULT,)):
    """Family D: is the augmented model's own drop smaller than the full
    model's? One Wilcoxon per model on D(aug) - D(full) over shared cells, so
    the interaction is tested rather than two p-values compared."""
    rows = []
    for aug, full in pairs:
        A, F = drop(cells, aug), drop(cells, full)
        if not (len(A) and len(F)):
            continue
        m = A.merge(F, on=["drug", "fold"], suffixes=("_aug", "_full"))
        w = wilcoxon_hl((m.d_aug - m.d_full).to_numpy())
        rows.append({"aug": RUNS[aug][1], "full": RUNS[full][1], "n": w["n"],
                     "drop_aug": float(m.d_aug.mean()), "drop_full": float(m.d_full.mean()),
                     "hl": w["hl"], "lo": w["lo"], "hi": w["hi"], "p": w["p"]})
    out = pd.DataFrame(rows)
    if len(out):
        for meth in dict.fromkeys((mc.DEFAULT, *methods)):
            out[f"p_{meth}"] = mc.adjust(out.p.to_numpy(float), meth)
    return out


# ---- the families, fixed before the runs ---------------------------------------
#: C, the pass condition (m = 2): the augmented model scored UNMASKED against
#: the full model. The unmasked score must not fall.
FAMILY_C = ((("lf_aug50", "off"), ("lf_full", "off")),
            (("df_aug50", "off"), ("df_full", "off")))
#: D, reliance (m = 2): (aug run, full run), each contributing its own
#: within-checkpoint drop
FAMILY_D = (("lf_aug50", "lf_full"), ("df_aug50", "df_full"))
#: M, the mechanism control (m = 1): does the forward mask reproduce the
#: dropped locus axis?
FAMILY_M = ((("lf_fwdmask", "fixed"), ("lf_mask", "fixed")),)
#: descriptive, not corrected with the above: B from the re-scored checkpoints
#: and the published A for reference
DESCRIPTIVE = ((("rs_lf_full", "fixed"), ("rs_lf_full", "off")),
               (("rs_df_full", "fixed"), ("rs_df_full", "off")),
               (("rs_df_mask", "off"), ("rs_df_mask", "fixed")),
               (("lf_mask", "fixed"), ("lf_full", "off")),
               (("df_mask", "fixed"), ("df_full", "off")))


def per_drug_delta(cells, a, b):
    """Per drug: mean and sd over folds of (a - b)."""
    m = paired(cells, a, b)
    if not len(m):
        return pd.DataFrame(columns=["drug", "delta", "sd", "folds"])
    m = m.assign(d=m.auc_a - m.auc_b)
    g = m.groupby("drug").d.agg(["mean", lambda x: x.std(ddof=0), "count"]).reset_index()
    g.columns = ["drug", "delta", "sd", "folds"]
    return g.set_index("drug").reindex([d for d in DRUGS if d in set(g.drug)]).reset_index()


def completion(runs):
    """First table of any notebook: what has landed."""
    return runs[["run", "label", "train_regime", "kind", "jobs_done", "jobs_expected",
                 "complete", "gpu_hours"]]
