"""Write `models/drugfusion/results.ipynb`: one section per thing we are choosing.

    python models/drugfusion/make_results.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        models/drugfusion/results.ipynb

Every cell tolerates a missing run, so the notebook is safe to re-run while the
sweep is in flight: an unfinished cell shows as `running` or `not submitted` and
its plot is skipped rather than failing.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _lines(src):
    return (src.strip("\n") + "\n").splitlines(keepends=True)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}


SETUP = '''
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import multiplicity as mc
from common import paper_style as ps

ps.apply()
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.size": 9.5,
                     "pdf.fonttype": 42})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

RESULTS = ROOT / "outputs" / "results"
DF_DIR, LF_DIR = RESULTS / "drugfusion", RESULTS / "locusfusion"
FIGDIR = RESULTS / "figures" / "drugfusion"
FIGDIR.mkdir(parents=True, exist_ok=True)
N = ps.NEUTRAL
C_DF, C_LF = ps.MODALITY["biophysical"], ps.MODEL["locusfusion"]
LINEAGE = 2

def mdir(model):
    """Where a family keeps its runs. `outputs/results/<model>/` for the model
    families; `experiments/<name>/results/` for a self-contained experiment,
    addressed as model="experiments/<name>"."""
    if model.startswith("experiments/"):
        return ROOT / model / "results"
    return RESULTS / model

def load(run, tag="MULTIDRUG", model="drugfusion"):
    p = mdir(model) / run / f"{tag}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:            # a job still writing the file
        return None

def squeue_names():
    try:
        out = subprocess.run(["squeue", "-u", __import__("getpass").getuser(),
                              "-h", "-o", "%j|%T"], capture_output=True, text=True,
                             timeout=30)
        rows = dict(l.split("|") for l in out.stdout.strip().splitlines() if "|" in l)
        # this account also runs unrelated jobs; count only this project's
        return {k: v for k, v in rows.items() if k.startswith(("df_", "lf_"))}
    except Exception:
        return {}

RUNNING = squeue_names()

#: a (drug, lineage) cell needs enough R and S on both sides of the split.
#: LEVOFLOXACIN has no feasible cell in any lineage: it trains but is never
#: scorable, so its AUC must never be read as a result.
_sum = pd.read_csv(RESULTS / "splits" / "summary.csv")
FEASIBLE = {r.drug: bool(r.feasible)
            for r in _sum[_sum.heldout_lineage == LINEAGE].itertuples()}
INFEASIBLE = sorted(d for d, ok in FEASIBLE.items() if not ok)

#: every cell the sweep defines, named as submit.sh names its runs.
HELDOUT_DRUGS = ["MOXIFLOXACIN", "AMIKACIN", "KANAMYCIN", "CAPREOMYCIN",
                 "ETHIONAMIDE", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE",
                 "ISONIAZID", "STREPTOMYCIN"]
EXPECTED = (
    [("0 baseline", f"v5_fixed_L{LINEAGE}", d, "locusfusion")
     for d in ("PYRAZINAMIDE", "ETHIONAMIDE")]
    + [("0 baseline", f"v5_fixed_multi_L{LINEAGE}", "MULTIDRUG", "locusfusion")]
    + [("1 gate", f"df_S1_A2_L{LINEAGE}", d, "drugfusion")
       for d in ("PYRAZINAMIDE", "ETHIONAMIDE")]
    + [("2 arm", f"df_I_{a}_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for a in ("A0", "A1", "A2", "A3", "A4")]
    + [("2 arm", f"df_I_SHUF_A2_L{LINEAGE}", "MULTIDRUG", "drugfusion")]
    + [("3 repr", f"df_R_{r}_A2_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for r in ("genes_dense_id", "genes", "vector")]
    + [("4 size", f"df_X_{x}_A3_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for x in ("NOENC", "MIN", "MIN32", "MINF")]
    + [("5 simplify", f"df_Z_{z}_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for z in ("NOKEYNORM", "SHAREDENC", "CODEBOOK", "NODIST", "LEAN")]
    + [("5 simplify", f"df_A3_1dist_L{LINEAGE}", "MULTIDRUG", "drugfusion")]
    + [("6 gi", f"df_A4_{g}_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for g in ("gi1", "zero")]
    + [("7 prior", f"df_A5_ec_L{LINEAGE}", "MULTIDRUG", "drugfusion")]
    + [("8 frozen", f"df_T_FROZEN_A3_L{LINEAGE}", "MULTIDRUG", "drugfusion")]
    + [("9 heldout", f"df_H_{d}_A3_L{LINEAGE}", "MULTIDRUG", "drugfusion")
       for d in HELDOUT_DRUGS]
)

def macro(run, tag="MULTIDRUG", model="drugfusion"):
    """(cv mean, cv sd, test) or (nan, nan, nan)."""
    r = load(run, tag, model)
    if r is None:
        return np.nan, np.nan, np.nan
    return (r.get("cv_auc_mean", np.nan), r.get("cv_auc_std", np.nan),
            r.get("test_macro_auc", np.nan))

def per_drug_cv(run, tag="MULTIDRUG", model="drugfusion"):
    r = load(run, tag, model)
    if r is None:
        return None
    return pd.Series({d: (v.get("cv_auc_mean", np.nan) if FEASIBLE.get(d, True)
                          else np.nan)
                      for d, v in (r.get("per_drug") or {}).items()}, name=run)

# ---- labels and axes ------------------------------------------------------
#: drugs are named in full on every axis; four-letter stubs are not readable.
DRUG_LABEL = {"ISONIAZID": "Isoniazid", "RIFAMPICIN": "Rifampicin",
              "ETHAMBUTOL": "Ethambutol", "PYRAZINAMIDE": "Pyrazinamide",
              "STREPTOMYCIN": "Streptomycin", "KANAMYCIN": "Kanamycin",
              "AMIKACIN": "Amikacin", "CAPREOMYCIN": "Capreomycin",
              "LEVOFLOXACIN": "Levofloxacin", "MOXIFLOXACIN": "Moxifloxacin",
              "ETHIONAMIDE": "Ethionamide"}

def dlab(d):
    return DRUG_LABEL.get(d, d.capitalize())

# ---- sample sizes, and the one drug order the notebook uses ---------------
#: straight from the split file, so every figure's n is the same number and
#: none of them depends on which run happened to finish.
_SPL = _sum[_sum.heldout_lineage == LINEAGE].set_index("drug")
N_TRAIN = {d: int(r.train_R + r.train_S) for d, r in _SPL.iterrows()}
N_TRAIN_R = {d: int(r.train_R) for d, r in _SPL.iterrows()}
N_TEST = {d: int(r.test_R + r.test_S) for d, r in _SPL.iterrows()}
N_TEST_R = {d: int(r.test_R) for d, r in _SPL.iterrows()}

def by_n(drugs):
    """The notebook's drug order, used by every per-drug table and figure:
    most labelled TRAINING isolates first. Training n is the key because every
    drug has one -- LEVOFLOXACIN has no scorable test cell but does train, and
    on this key it sorts last (140) rather than being special-cased."""
    return sorted(drugs, key=lambda d: (-N_TRAIN.get(d, 0), d))

def ntick(d, which="test"):
    """Tick label: the drug, then the n behind its bar and how many of those
    isolates are resistant."""
    if which == "test" and not FEASIBLE.get(d, True):
        return f"{dlab(d)}\\nno test cell"
    n, r = (N_TEST, N_TEST_R) if which == "test" else (N_TRAIN, N_TRAIN_R)
    if d not in n:
        return dlab(d)
    return f"{dlab(d)}\\n{n[d]:,} ({r[d]:,} R)"

def n_rows(run, tag="MULTIDRUG", model="drugfusion"):
    """Isolates in a run's saved test predictions."""
    f = mdir(model) / run / f"{tag}_test_predictions.csv"
    try:
        return sum(1 for _ in f.open()) - 1
    except Exception:
        return None

#: the n behind a macro AUC: isolates in the CV pool (the union over drugs, so
#: larger than any single drug's n) and isolates in the held-out lineage.
_REF = load(f"df_I_A3_L{LINEAGE}") or load(f"df_Z_LEAN_L{LINEAGE}") or {}
N_CV = _REF.get("n_isolates")
N_DRUGS = len(_REF.get("drugs") or []) or len(N_TRAIN)
N_TESTSET = n_rows(f"df_I_A3_L{LINEAGE}") or n_rows(f"df_Z_LEAN_L{LINEAGE}")

def macro_label(kind="CV"):
    """Axis label for a macro AUC, carrying the n it is computed over."""
    if kind == "CV":
        tail = f"{N_DRUGS} drugs, {N_CV:,} isolates" if N_CV else f"{N_DRUGS} drugs"
        return f"CV macro AUC\\n{tail}"
    tail = (f"CV {N_CV:,} isolates, TEST {N_TESTSET:,}"
            if N_CV and N_TESTSET else f"{N_DRUGS} drugs")
    return f"macro AUC over {N_DRUGS} drugs\\n{tail}"

def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

def span(values, pad=0.30, headroom=0.14, cap=1.0, floor=0.0):
    """y-limits that fit the data and leave room above for the value labels.
    `values` should already include the error-bar ends."""
    v = np.asarray([x for x in np.ravel(np.asarray(values, float))
                    if np.isfinite(x)], float)
    if v.size == 0:
        return floor, cap
    lo, hi = float(v.min()), float(v.max())
    rng = max(hi - lo, 2e-3)
    return max(floor, lo - rng * pad), min(cap, hi + rng * (pad + headroom))

def savefig(fig, stem):
    """Both formats, always: the PDF is what goes into a document."""
    fig.savefig(FIGDIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight")

# ---- uncertainty ----------------------------------------------------------
# Two different things, never mixed on one bar:
#   CV   spread ACROSS THE 5 FOLDS -- how much the number moves when the
#        training set is resampled. Reported as +-1 sd over folds.
#   TEST a bootstrap over the held-out ISOLATES of one fixed model -- how much
#        the number moves when the test sample is resampled. Reported as a 95%
#        percentile interval. There is only one test model, so fold spread does
#        not exist here and a sd would be a different claim.
N_BOOT = 400

def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)

def auc_ci(y, p, n_boot=N_BOOT, seed=0):
    """(auc, lo, hi): 95% percentile bootstrap over isolates."""
    y, p = np.asarray(y), np.asarray(p)
    keep = y >= 0
    y, p = y[keep], p[keep]
    point = _auc(y, p)
    if not np.isfinite(point) or len(y) < 20:
        return point, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        draws[b] = _auc(y[i], p[i])
    draws = draws[np.isfinite(draws)]
    if draws.size < n_boot // 2:
        return point, np.nan, np.nan
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

def _auc_fast(y, p):
    """The rank identity for a binary AUC -- the same number roc_auc_score
    returns, cheap enough to call inside a bootstrap loop."""
    from scipy.stats import rankdata
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n0 == 0 or n1 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)

def test_ci(run, drug, tag="MULTIDRUG", model="drugfusion"):
    """Bootstrap CI for one drug's TEST AUC, from the run's saved predictions."""
    f = mdir(model) / run / f"{tag}_test_predictions.csv"
    if not f.exists():
        return np.nan, np.nan, np.nan
    try:
        df = pd.read_csv(f, dtype={"New_ID": str})
    except Exception:
        return np.nan, np.nan, np.nan
    pc, yc = f"P_S_{drug}", f"y_{drug}"
    if pc not in df or yc not in df:
        return np.nan, np.nan, np.nan
    return auc_ci(df[yc].values, df[pc].values)

def macro_test_ci(run, tag="MULTIDRUG", model="drugfusion", n_boot=200, seed=0):
    """(macro TEST AUC, lo, hi). One bootstrap over the test ISOLATES, the same
    resampled isolates for every drug, then averaged over drugs -- so the
    interval carries the fact that the drugs share a test set. The point
    reproduces the run's own `test_macro_auc`."""
    f = mdir(model) / run / f"{tag}_test_predictions.csv"
    if not f.exists():
        return np.nan, np.nan, np.nan
    try:
        D = pd.read_csv(f, dtype={"New_ID": str})
    except Exception:
        return np.nan, np.nan, np.nan
    cols = [(D[f"y_{d}"].values, D[f"P_S_{d}"].values)
            for d in (load(run, tag, model) or {}).get("drugs", [])
            if f"y_{d}" in D and f"P_S_{d}" in D]
    if not cols:
        return np.nan, np.nan, np.nan
    pt = [_auc(y[y >= 0].astype(int), p[y >= 0]) for y, p in cols]
    point = float(np.nanmean(pt))
    rng = np.random.default_rng(seed)
    n, draws = len(D), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        a = []
        for y, p in cols:
            yb, pb = y[i], p[i]
            k = yb >= 0
            a.append(_auc_fast(yb[k].astype(int), pb[k]))
        a = [v for v in a if np.isfinite(v)]
        if len(a) == len(cols):
            draws.append(float(np.mean(a)))
    if len(draws) < n_boot // 2:
        return point, np.nan, np.nan
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

def fold_sd(run, drug, tag="MULTIDRUG", model="drugfusion"):
    """(mean, sd) of one drug's AUC across the CV folds."""
    r = load(run, tag, model)
    if r is None:
        return np.nan, np.nan
    v = []
    for f in r.get("cv_folds", []):
        m = (f.get("per_drug") or {}).get(drug)
        a = m.get("auc") if m else f.get("auc")
        if a is not None and np.isfinite(a):
            v.append(a)
    if not v:
        # LASSO writes no cv_folds: its per-fold AUCs sit on the winning C's
        # entry in c_path. Recomputed here with the same ddof=1 as every other
        # family, so the error bars are the same estimator (the JSON's own
        # cv_auc_std is ddof=0).
        best = r.get("best_C")
        for e in (r.get("c_path") or []):
            if e.get("C") == best:
                v = [a for a in (e.get("fold_aucs") or [])
                     if a is not None and np.isfinite(a)]
                break
    if not v:
        return np.nan, np.nan
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else np.nan)

def yerr(lo, hi, point):
    """matplotlib asymmetric yerr from an interval, NaN-safe."""
    lo, hi, point = np.asarray(lo, float), np.asarray(hi, float), np.asarray(point, float)
    down = np.where(np.isfinite(lo), point - lo, 0.0)
    up = np.where(np.isfinite(hi), hi - point, 0.0)
    return np.vstack([np.clip(down, 0, None), np.clip(up, 0, None)])


def fold_hashes(run, tag="MULTIDRUG", model="drugfusion"):
    r = load(run, tag, model)
    return [f.get("val_ids_sha1") for f in (r or {}).get("cv_folds", [])]

def cell_sizes(run, tag="MULTIDRUG", model="drugfusion"):
    """{(fold, drug): (n, n_R)} for the validation fold."""
    return _per_cell(run, tag, model,
                     lambda f, m: (m.get("n"), m.get("n_R")) if m else
                                  (f.get("n"), f.get("n_R")))

def cell_hashes(run, tag="MULTIDRUG", model="drugfusion"):
    """{(fold, drug): val_ids_sha1}. A multi-drug run records one hash per
    fold for the union of all drugs, so every one of its drugs carries that
    same hash."""
    return _per_cell(run, tag, model, lambda f, m: f.get("val_ids_sha1"))

def _per_cell(run, tag, model, get):
    r = load(run, tag, model)
    if r is None:
        return {}
    out = {}
    for f in r.get("cv_folds", []):
        blocks = f.get("per_drug")
        if blocks:
            for d, m in blocks.items():
                out[(f["fold"], d)] = get(f, m)
        elif r.get("drug"):                   # a single-drug run
            out[(f["fold"], r["drug"])] = get(f, None)
    return out

def pairing_evidence(ha, hb, sa, sb):
    """How well two families' folds pair, from their {(fold, drug): ...} maps.
    `val_ids_sha1` is the repo's check, but a multi-drug run hashes the union
    of all drugs' validation ids, so its hash never equals a per-drug run's
    even when the isolates are identical. Then fall back to each cell's n and
    n_R, which is weaker but still catches a different split."""
    ks = set(sa or {}) & set(sb or {})
    if not ks:
        return "no shared cells"
    if ha and hb and all(ha.get(k) and ha.get(k) == hb.get(k) for k in ks):
        return f"hashes match, {len(ks)} cells"
    if all(sa[k] == sb[k] for k in ks):
        return f"same split, val n matches, {len(ks)} cells"
    return "NOT PAIRED"

def wilcoxon_pair(A, B):
    """(n_cells, mean delta A-B, Hodges-Lehmann, p) over the shared
    (fold, drug) cells. Exact paired Wilcoxon, the repo's convention."""
    from scipy.stats import wilcoxon
    if not A or not B:
        return None
    ks = sorted(set(A) & set(B))
    ks = [k for k in ks if np.isfinite(A[k]) and np.isfinite(B[k])]
    if len(ks) < 6:
        return None
    xa = np.array([A[k] for k in ks]); xb = np.array([B[k] for k in ks])
    d = xa - xb
    p = wilcoxon(xa, xb, alternative="two-sided", zero_method="wilcox").pvalue
    walsh = sorted((d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d)))
    return len(ks), float(d.mean()), float(np.median(walsh)), float(p)

# The multiple-comparison adjustment is shared with every other read-out in the
# repo (common/multiplicity.py), so no two notebooks can correct differently.
# Holm is the default and the only one reported here; mc.adjust(p, "bh") and the
# other four are there for showing what the choice of adjustment costs.
holm = mc.holm

def fold_cells(run, tag="MULTIDRUG", model="drugfusion"):
    """{(fold, drug): AUC} -- the repo's pairing unit for a Wilcoxon."""
    r = load(run, tag, model)
    if r is None:
        return None
    out = {}
    for f in r.get("cv_folds", []):
        blocks = f.get("per_drug")
        if blocks:
            for d, m in blocks.items():
                if FEASIBLE.get(d, True):
                    out[(f["fold"], d)] = m.get("auc", np.nan)
        elif r.get("drug") and FEASIBLE.get(r["drug"], True):
            out[(f["fold"], r["drug"])] = f.get("auc", np.nan)   # single-drug run
    return out or None

def family_map(fn, runf, tagf, model, drugs):
    """One {(fold, drug): ...} map for a family that stores a run per drug.
    `fn` is fold_cells, cell_sizes or cell_hashes."""
    out = {}
    for d in drugs:
        c = fn(runf(d), tagf(d), model)
        if c:
            out.update({k: v for k, v in c.items() if k[1] == d})
    return out

def family_cells(runf, tagf, model, drugs):
    return family_map(fold_cells, runf, tagf, model, drugs) or None

def bars(ax, labels, values, errs=None, colour=None, ref=None, ref_label=None,
         ylim=None, ylabel=None, fmt="{:.4f}", tick_fs=8.2):
    """One bar per setting. The value sits above the top of its error bar, and
    a reference line is labelled in a gutter to the right of the last bar, so
    nothing is drawn on top of anything else. Limits follow the data unless
    `ylim` is given."""
    x = np.arange(len(labels))
    v = np.asarray(values, float)
    e = (np.nan_to_num(np.asarray(errs, float)) if errs is not None
         else np.zeros_like(v))
    # errs may be 1-D (symmetric) or the 2 x N [down, up] matplotlib wants
    down, up = (e[0], e[1]) if e.ndim == 2 else (e, e)
    ax.bar(x, v, 0.62, yerr=(e if errs is not None else None), capsize=2.5,
           color=colour or C_DF, error_kw=dict(lw=.9, ecolor=N["ink2"]))
    has_ref = ref is not None and np.isfinite(ref)
    lo, hi = ylim or span(np.concatenate(
        [v - down, v + up, [ref] if has_ref else []]))
    ax.set_ylim(lo, hi)
    ax.set_xlim(-.7, len(labels) - 1 + .7 + (1.6 if has_ref else 0.0))
    if has_ref:
        # a segment, not an axhline: the label then sits in clear space to its
        # right instead of being struck through by the line
        ax.plot([-.7, len(labels) - 1 + .7], [ref, ref], color=N["ink"],
                lw=1.0, ls=(0, (4, 2)), zorder=2)
        ax.text(len(labels) - 1 + .85, ref, f"{ref_label} {ref:.4f}",
                va="center", ha="left", fontsize=7.6, color=N["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=tick_fs)
    ax.set_ylabel(ylabel or macro_label("CV"))
    tidy(ax)
    for xi, val, err in zip(x, v, up):
        if np.isfinite(val):
            ax.text(xi, val + err + (hi - lo) * .022, fmt.format(val),
                    ha="center", va="bottom", fontsize=7.2, color=N["ink2"])

def title(ax, text):
    ax.set_title(text, fontsize=11, color=N["ink"], loc="left", pad=14)

print(f"{len(RUNNING)} jobs in the queue"
      if RUNNING else "no jobs in the queue")
'''

COMPLETION = '''
rows = []
for stage, run, tag, model in EXPECTED:
    r = load(run, tag, model)
    short = f"{run}/{tag}" if tag == "MULTIDRUG" else f"{run}/{tag[:4]}"
    started = ((DF_DIR if model == "drugfusion" else LF_DIR) / run).exists()
    if r is None:
        rows.append({"stage": stage, "cell": short,
                     "status": "running" if started else "not submitted",
                     "cv_auc": np.nan, "cv_sd": np.nan, "test_auc": np.nan,
                     "folds": 0, "minutes": np.nan})
        continue
    rows.append({"stage": stage, "cell": short, "status": "done",
                 "cv_auc": r.get("cv_auc_mean", np.nan),
                 "cv_sd": r.get("cv_auc_std", np.nan),
                 "test_auc": r.get("test_macro_auc", np.nan),
                 "folds": len(r.get("cv_folds", [])),
                 "minutes": round((r.get("seconds") or 0) / 60, 1)})

completion = pd.DataFrame(rows)
done = int((completion.status == "done").sum())
print(f"{done} of {len(completion)} cells complete")
if INFEASIBLE:
    print(f"not scorable in lineage {LINEAGE}, dropped from every per-drug table: "
          f"{', '.join(INFEASIBLE)}")
display(completion.set_index(["stage", "cell"]).style.format(
    {"cv_auc": "{:.4f}", "cv_sd": "{:.4f}", "test_auc": "{:.4f}", "minutes": "{:.1f}"},
    na_rep="-"))
'''

HEADLINE = '''
# every finished DrugFusion cell, against the LocusFusion 11-drug baseline
LF_RUN = f"v5_fixed_multi_L{LINEAGE}"
LF_MULTI = macro(LF_RUN, "MULTIDRUG", "locusfusion")

MODELS = [("A3 lean, canonical", f"df_Z_LEAN_L{LINEAGE}"),
          ("A0 drug as a one-hot query", f"df_I_A0_L{LINEAGE}"),
          ("A1 drug vector concatenated", f"df_I_A1_L{LINEAGE}"),
          ("A2 drug as the attention query", f"df_I_A2_L{LINEAGE}"),
          ("A3 drug FiLMs the locus stage", f"df_I_A3_L{LINEAGE}"),
          ("A4 + genetic-interaction bias", f"df_A4_gi1_L{LINEAGE}"),
          ("A5 + locus prior from EC class", f"df_A5_ec_L{LINEAGE}"),
          ("A2 with shuffled drug features", f"df_I_SHUF_A2_L{LINEAGE}"),
          ("A3 without the drug encoder", f"df_X_NOENC_A3_L{LINEAGE}"),
          ("A3 minimal drug tower, d=32", f"df_X_MIN32_A3_L{LINEAGE}"),
          ("A3 without the keyed summary norm", f"df_Z_NOKEYNORM_L{LINEAGE}"),
          ("A3 with one shared locus encoder", f"df_Z_SHAREDENC_L{LINEAGE}"),
          ("A3 with a codebook null token", f"df_Z_CODEBOOK_L{LINEAGE}"),
          ("A3 without the distance channels", f"df_Z_NODIST_L{LINEAGE}"),
          ("A3 with one distance channel", f"df_A3_1dist_L{LINEAGE}")]

got = [(lab, run, *macro(run)) for lab, run in MODELS]
got = [g for g in got if np.isfinite(g[2])]

if got:
    got.sort(key=lambda g: -g[2])
    labs = [g[0] for g in got]
    cv = np.array([g[2] for g in got])
    sd = np.array([g[3] for g in got])
    ci = [macro_test_ci(g[1]) for g in got]
    te = np.array([c[0] for c in ci])
    te_e = yerr([c[1] for c in ci], [c[2] for c in ci], te)

    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    y = np.arange(len(labs))[::-1]
    # the baseline's two lines go in the legend, not as text beside the line:
    # at this scale the two labels would sit on top of each other
    ref_handles = []
    for ref, ls, lab in [(LF_MULTI[0], "-", "CV"), (LF_MULTI[2], (0, (4, 2)), "TEST")]:
        if np.isfinite(ref):
            ref_handles.append(ax.axvline(
                ref, color=C_LF, lw=1.3, ls=ls, zorder=1,
                label=f"LocusFusion, {lab} {ref:.4f}"))
    ax.errorbar(cv, y + .16, xerr=sd, fmt="o", ms=5.6, color=C_DF,
                ecolor=C_DF, elinewidth=1.1, capsize=2.4, zorder=3,
                label="cross-validation")
    ax.errorbar(te, y - .16, xerr=te_e, fmt="D", ms=4.6, color=N["ink"],
                ecolor=N["ink2"], elinewidth=1.0, capsize=2.4, zorder=3,
                label=f"held-out lineage {LINEAGE}")
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=9)
    ax.set_ylim(-.9, len(labs) - .1)
    ax.set_xlabel(macro_label("test"))
    lo, hi = span(np.concatenate([cv - sd, cv + sd, te - te_e[0], te + te_e[1],
                                  [LF_MULTI[0], LF_MULTI[2]]]),
                  pad=.10, headroom=.04)
    ax.set_xlim(lo, hi)
    ax.grid(axis="x", color=N["grid"], lw=.7)
    ax.set_axisbelow(True)
    tidy(ax)
    # legend under the axis label, where it cannot sit on a point or a line
    ax.legend(frameon=False, fontsize=8.6, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, -0.17), borderaxespad=0)
    title(ax, f"DrugFusion settings and the LocusFusion 11-drug baseline, "
              f"lineage {LINEAGE} held out")
    fig.tight_layout()
    savefig(fig, "fig_results_headline")
    plt.show()

    tbl = pd.DataFrame({"setting": labs, "CV": cv, "CV sd": sd, "TEST": te})
    if np.isfinite(LF_MULTI[0]):
        tbl["CV - baseline"] = tbl["CV"] - LF_MULTI[0]
    display(tbl.set_index("setting").style.format("{:.4f}", na_rep="-"))
else:
    print("no finished multi-drug cell yet")

if not np.isfinite(LF_MULTI[0]):
    print("\\nThe 11-drug LocusFusion baseline has not finished, so the reference "
          "lines are absent\\nand no DrugFusion-vs-LocusFusion claim can be made "
          "from this figure yet.")
'''

GATE = '''
gate = []
for d in by_n(["PYRAZINAMIDE", "ETHIONAMIDE"]):
    lf = load(f"v5_fixed_L{LINEAGE}", d, "locusfusion")
    df = load(f"df_S1_A2_L{LINEAGE}", d, "drugfusion")
    if lf is None and df is None:
        continue
    row = {"drug": d, "n (train)": N_TRAIN.get(d),
           "LocusFusion CV": (lf or {}).get("cv_auc_mean", np.nan),
           "DrugFusion CV": (df or {}).get("cv_auc_mean", np.nan),
           "LocusFusion TEST": (lf or {}).get("test_macro_auc", np.nan),
           "DrugFusion TEST": (df or {}).get("test_macro_auc", np.nan)}
    row["CV delta"] = row["DrugFusion CV"] - row["LocusFusion CV"]
    lf_h = [f.get("val_ids_sha1") for f in (lf or {}).get("cv_folds", [])]
    df_h = [f.get("val_ids_sha1") for f in (df or {}).get("cv_folds", [])]
    row["folds paired"] = bool(lf_h) and lf_h == df_h
    gate.append(row)

if gate:
    G = pd.DataFrame(gate).set_index("drug")
    _g = G.copy()
    _g.index = [dlab(d) for d in G.index]
    display(_g.style.format(
        {c: "{:.4f}" for c in G.columns if c not in ("folds paired", "n (train)")}
        | {"n (train)": "{:,.0f}"}, na_rep="-"))
    from scipy.stats import wilcoxon
    for d in G.index:
        lf = load(f"v5_fixed_L{LINEAGE}", d, "locusfusion")
        df = load(f"df_S1_A2_L{LINEAGE}", d, "drugfusion")
        if not (lf and df):
            continue
        a = [f.get("auc", f.get("macro_auc")) for f in lf["cv_folds"]]
        b = [f.get("auc", f.get("macro_auc")) for f in df["cv_folds"]]
        if len(a) == len(b) and len(a) > 1:
            p = wilcoxon(b, a, alternative="two-sided", method="exact").pvalue
            print(f"{d}: paired over {len(a)} folds, p = {p:.4g}")
    for r in gate:
        if not r["folds paired"]:
            print(f"  {r['drug']}: fold hashes differ - the pairing above assumes "
                  "the same fold order, not the same isolates")
else:
    print("gate not run yet")
'''

ARMS = '''
arm_runs = {"A0\\none-hot": f"df_I_A0_L{LINEAGE}",
            "A1\\nconcat": f"df_I_A1_L{LINEAGE}",
            "A2\\ndrug query": f"df_I_A2_L{LINEAGE}",
            "A3\\nFiLM": f"df_I_A3_L{LINEAGE}",
            "A4\\n+ GI bias": f"df_A4_gi1_L{LINEAGE}",
            "A5\\n+ locus prior": f"df_A5_ec_L{LINEAGE}",
            "A2\\nshuffled": f"df_I_SHUF_A2_L{LINEAGE}"}
vals = {k: macro(v) for k, v in arm_runs.items()}
have = {k: v for k, v in vals.items() if np.isfinite(v[0])}
A0_KEY = "A0\\none-hot"

if have:
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    bars(ax, list(have), [v[0] for v in have.values()],
         errs=[v[1] for v in have.values()],
         ref=vals[A0_KEY][0] if np.isfinite(vals[A0_KEY][0]) else None,
         ref_label="A0, drug identity only")
    title(ax, f"CV macro AUC by insertion arm, lineage {LINEAGE} held out")
    fig.tight_layout()
    savefig(fig, "fig_sel_arm")
    plt.show()

    pd_arm = {k.replace("\\n", " "): per_drug_cv(v) for k, v in arm_runs.items()}
    pd_arm = {k: v for k, v in pd_arm.items() if v is not None}
    if pd_arm:
        T = pd.DataFrame(pd_arm)
        T = T.reindex(by_n(list(T.index)))
        T.loc["macro"] = T.mean()
        T.index = [dlab(i) if i != "macro" else "macro" for i in T.index]
        display(T.style.format("{:.4f}", na_rep="-"))
else:
    print("no arm finished yet")
'''

REPR = '''
repr_runs = {"one dense token\\nper target gene": f"df_I_A2_L{LINEAGE}",
             "dense tokens\\n+ gene identity": f"df_R_genes_dense_id_A2_L{LINEAGE}",
             "gene-identity\\ntokens only": f"df_R_genes_A2_L{LINEAGE}",
             "flat 64-dim\\nfeature vector": f"df_R_vector_A2_L{LINEAGE}"}
vals = {k: macro(v) for k, v in repr_runs.items()}
have = {k: v for k, v in vals.items() if np.isfinite(v[0])}
DENSE_KEY = "one dense token\\nper target gene"

if have:
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    bars(ax, list(have), [v[0] for v in have.values()],
         errs=[v[1] for v in have.values()],
         ref=vals[DENSE_KEY][0] if np.isfinite(vals[DENSE_KEY][0]) else None,
         ref_label="genes_dense, the default")
    title(ax, f"CV macro AUC by drug representation at arm A2, lineage {LINEAGE}")
    fig.tight_layout()
    savefig(fig, "fig_sel_repr")
    plt.show()
else:
    print("no representation cell finished yet")
'''

SIZE = '''
size_runs = {"full tower\\ngenes_dense": f"df_I_A3_L{LINEAGE}",
             "no drug\\nencoder": f"df_X_NOENC_A3_L{LINEAGE}",
             "genes_min\\nfewer fields": f"df_X_MIN_A3_L{LINEAGE}",
             "genes_min\\nd=32, no enc": f"df_X_MIN32_A3_L{LINEAGE}",
             "genes_min_frac\\nd=32, no enc": f"df_X_MINF_A3_L{LINEAGE}"}
vals = {k: macro(v) for k, v in size_runs.items()}
have = {k: v for k, v in vals.items() if np.isfinite(v[0])}
FULL_KEY = "full tower\\ngenes_dense"

if have:
    params = {}
    for k, run in size_runs.items():
        r = load(run)
        if r:
            params[k] = r.get("n_params")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0),
                             gridspec_kw=dict(width_ratios=[1.45, 1]))
    bars(axes[0], list(have), [v[0] for v in have.values()],
         errs=[v[1] for v in have.values()],
         ref=vals[FULL_KEY][0], ref_label="full tower", tick_fs=7.8)
    title(axes[0], "CV macro AUC by drug-tower size")
    ks = [k for k in have if k in params]
    kp = np.array([params[k] for k in ks], float) / 1000
    axes[1].bar(np.arange(len(ks)), kp, .62, color=N["muted"])
    axes[1].set_xticks(np.arange(len(ks)))
    axes[1].set_xticklabels(ks, fontsize=7.8)
    axes[1].set_ylabel("parameters in the whole model (thousands)")
    axes[1].set_ylim(0, kp.max() * 1.18)
    for xi, v in zip(np.arange(len(ks)), kp):
        axes[1].text(xi, v + kp.max() * .025, f"{v:,.0f}k", ha="center",
                     va="bottom", fontsize=7.6, color=N["ink2"])
    tidy(axes[1])
    title(axes[1], "Parameter count")
    fig.tight_layout()
    savefig(fig, "fig_sel_size")
    plt.show()
else:
    print("no simplification cell finished yet")
'''

SIMPLIFY = '''
A3_KEY = "A3\\n(full)"
simp_runs = {A3_KEY: f"df_I_A3_L{LINEAGE}",
             "no keyed\\nsummary norm": f"df_Z_NOKEYNORM_L{LINEAGE}",
             "shared locus\\nencoder": f"df_Z_SHAREDENC_L{LINEAGE}",
             "codebook\\nnull token": f"df_Z_CODEBOOK_L{LINEAGE}",
             "one distance\\nchannel": f"df_A3_1dist_L{LINEAGE}",
             "no distance\\nchannels": f"df_Z_NODIST_L{LINEAGE}",
             "lean\\nthree removed": f"df_Z_LEAN_L{LINEAGE}"}
vals = {k: macro(v) for k, v in simp_runs.items()}
have = {k: v for k, v in vals.items() if np.isfinite(v[0])}

if len(have) >= 2:
    params = {k: r.get("n_params") for k, run in simp_runs.items()
              if (r := load(run)) and k in have}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.0),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
    # A3 is the first bar, so no reference line: it would sit on every label.
    bars(axes[0], list(have), [v[0] for v in have.values()],
         errs=[v[1] for v in have.values()], tick_fs=7.8)
    title(axes[0], "CV macro AUC by architectural simplification")

    # Absolute counts differ by ~5k in 880k and read as four equal bars, so
    # this panel is the change against A3.
    base_p = params.get(A3_KEY)
    ks = [k for k in have if k in params and k != A3_KEY]
    dp = [params[k] - base_p for k in ks]
    axes[1].bar(np.arange(len(ks)), dp, .62, color=N["muted"])
    axes[1].axhline(0, color=N["ink"], lw=1.0)
    axes[1].set_xticks(np.arange(len(ks)))
    axes[1].set_xticklabels(ks, fontsize=7.2)
    axes[1].set_ylabel("parameters, change from A3")
    pad = max(abs(min(dp)), 1) * 0.16
    axes[1].set_ylim(min(dp) - pad * 2.6, pad * 2.0)
    for k_i, v in zip(np.arange(len(ks)), dp):
        axes[1].text(k_i, v - pad * .45, f"{v:+,d}", ha="center", va="top",
                     fontsize=8.0, color=N["ink2"])
    tidy(axes[1])
    title(axes[1], f"Parameter count against A3 ({base_p:,d} parameters)")
    fig.tight_layout()
    savefig(fig, "fig_sel_simplify")
    plt.show()
else:
    print("no simplification cell finished yet")
'''

SIMPLIFY_SIG = '''
from scipy.stats import wilcoxon

base = f"df_I_A3_L{LINEAGE}"
A = fold_cells(base)
fam = {"no keyed summary norm": f"df_Z_NOKEYNORM_L{LINEAGE}",
       "shared locus encoder": f"df_Z_SHAREDENC_L{LINEAGE}",
       "codebook null token": f"df_Z_CODEBOOK_L{LINEAGE}",
       "one distance channel": f"df_A3_1dist_L{LINEAGE}",
       "no distance channels": f"df_Z_NODIST_L{LINEAGE}",
       "lean: no dist + shared enc + no keyed norm": f"df_Z_LEAN_L{LINEAGE}"}

rows = []
if A:
    for name, run in fam.items():
        B = fold_cells(run)
        if not B:
            continue
        ks = sorted(set(A) & set(B))
        if len(ks) < 6:
            continue
        xa = np.array([A[k] for k in ks]); xb = np.array([B[k] for k in ks])
        d = xb - xa
        p = wilcoxon(xb, xa, alternative="two-sided",
                     zero_method="wilcox").pvalue
        walsh = sorted((d[i] + d[j]) / 2 for i in range(len(d))
                       for j in range(i, len(d)))
        r = load(run)
        rows.append({"simplification": name, "n_cells": len(ks),
                     "CV": r["cv_auc_mean"], "delta": d.mean(),
                     "HL": float(np.median(walsh)), "p": float(p),
                     "d_params": r["n_params"] - load(base)["n_params"]})

if rows:
    # one shared Holm, which enforces monotonicity down the sorted p-values
    S = pd.DataFrame(rows).sort_values("p")
    S["p_holm"] = holm(S.p.values)
    display(S.set_index("simplification").style.format(
        {"CV": "{:.4f}", "delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
         "p_holm": "{:.4g}", "d_params": "{:+,d}"}))
else:
    print("no simplification cell finished yet")
'''

GI = '''
gi = {"A4\\nKresse GI matrix": f"df_A4_gi1_L{LINEAGE}",
      "A4\\nbias zeroed": f"df_A4_zero_L{LINEAGE}",
      "A3\\nno bias term": f"df_I_A3_L{LINEAGE}"}
vals = {k: macro(v) for k, v in gi.items()}
have = {k: v for k, v in vals.items() if np.isfinite(v[0])}

if have:
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    bars(ax, list(have), [v[0] for v in have.values()],
         errs=[v[1] for v in have.values()])
    title(ax, f"CV macro AUC with and without the genetic-interaction bias, "
              f"lineage {LINEAGE}")
    fig.tight_layout()
    savefig(fig, "fig_sel_gi")
    plt.show()

    g = load(f"df_A4_gi1_L{LINEAGE}")
    if g and g.get("gi_bias"):
        b = g["gi_bias"]
        print(f"GI bias: {b['experiment']}, {b['stats']} stats "
              f"(mean {b['mean']:+.4f}, sd {b['sd']:.4f} over {b['n_stat']:,} pairs), "
              f"{b['scale']} scaling")
        print(f"loci absent from the screen: {b['absent_loci']}")
else:
    print("no A4 cell finished yet")
'''

PRIOR = '''
a5 = load(f"df_A5_ec_L{LINEAGE}")
if a5:
    tm = a5.get("target_mask") or {}
    print(f"scope {tm.get('scope')}, floor {tm.get('floor')}, "
          f"mean {tm.get('mean_allowed', float('nan')):.1f} of 19 loci allowed")
    allowed = pd.Series(tm.get("allowed_per_drug") or {}, name="loci allowed")

    base = per_drug_cv(f"df_I_A3_L{LINEAGE}")
    mine = per_drug_cv(f"df_A5_ec_L{LINEAGE}")
    if base is not None and mine is not None:
        cmp = pd.DataFrame({"A3": base, "A5": mine})
        cmp["delta"] = cmp.A5 - cmp.A3
        cmp = cmp.join(allowed).reindex(by_n(list(cmp.index)))
        cmp["n (train)"] = [N_TRAIN.get(d) for d in cmp.index]
        cmp.index = [dlab(d) for d in cmp.index]
        display(cmp.style.format({"A3": "{:.4f}", "A5": "{:.4f}",
                                  "delta": "{:+.4f}", "n (train)": "{:,.0f}"},
                                 na_rep="-"))
else:
    print("A5 not run yet")
'''

HELDOUT = '''
# The "drug was in training" comparator has to be the SAME architecture as the
# held-out runs. df_H_<DRUG>_A3 is full A3 -- per-locus encoder adapter, keyed
# summary norm, 60 channels, 881,537 parameters -- so the comparator is
# df_I_A3, not the canonical lean run, which is a different model.
TRAINED_RUN = f"df_I_A3_L{LINEAGE}"
trained = load(TRAINED_RUN)

held = []
for d in HELDOUT_DRUGS:
    r = load(f"df_H_{d}_A3_L{LINEAGE}")
    h = (r or {}).get("held_out")
    if not h:
        continue
    blk = ((trained or {}).get("per_drug") or {}).get(d) or {}
    held.append({"held out": d,
                 "in training": (blk.get("test") or {}).get("auc", np.nan),
                 "own features": h["own_features"].get("auc", np.nan),
                 "substitute": h["nearest_classmate_baseline"].get("auc", np.nan),
                 "nearest trained": h["nearest_trained_drug"],
                 "cosine": h["nearest_cosine"],
                 "n test": h["own_features"].get("n", 0),
                 "R": h["own_features"].get("n_R", 0)})

if held:
    # THE ONE FIGURE THAT OPTS OUT OF by_n. The substituted-classmate bar is
    # only readable against how close that classmate is, so these drugs run in
    # cosine order and every column carries its own cosine and substitute.
    # Do not "fix" this back to the shared by_n order.
    H = pd.DataFrame(held).set_index("held out").sort_values("cosine",
                                                             ascending=False)
    H["cost of holding out"] = H["own features"] - H["in training"]
    H["own - substitute"] = H["own features"] - H["substitute"]
    if trained is None:
        print(f"{TRAINED_RUN} has not finished: the in-training comparator is "
              "absent from the table and the figure")
    disp = H.copy()
    disp.index = [dlab(d) for d in H.index]
    disp["nearest trained"] = [dlab(d) for d in H["nearest trained"]]
    display(disp.style.format(
        {"in training": "{:.4f}", "own features": "{:.4f}",
         "substitute": "{:.4f}", "cosine": "{:.3f}", "n test": "{:,.0f}",
         "R": "{:,.0f}", "cost of holding out": "{:+.4f}",
         "own - substitute": "{:+.4f}"},
        na_rep="-"))

    # three conditions of one model: one hue, dark (most information) to pale
    SHADE = ps.ramp(C_DF, 3, light=0.80)
    series = [("in training", SHADE[0], "in training",
               lambda d: test_ci(TRAINED_RUN, d)),
              ("own features", C_DF, "held out, own features",
               lambda d: test_ci(f"df_H_{d}_A3_L{LINEAGE}", d)),
              ("substitute", SHADE[2], "held out, classmate substituted",
               None)]

    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    x = np.arange(len(H))
    w = 0.26
    ends = []
    for k, (col, colour, legend, cif) in enumerate(series):
        v = H[col].values.astype(float)
        e = None
        if cif is not None:
            ci = [cif(d) for d in H.index]
            e = yerr([c[1] for c in ci], [c[2] for c in ci], v)
            ends += [v - e[0], v + e[1]]
        else:
            ends.append(v)
        ax.bar(x + (k - 1) * w, v, w, color=colour, label=legend, zorder=3,
               yerr=e, error_kw=dict(lw=.85, ecolor=N["ink2"], capsize=1.8,
                                     zorder=4))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{ntick(d, 'test')}\\n{H.loc[d, 'cosine']:.3f} "
         f"{dlab(H.loc[d, 'nearest trained'])}" for d in H.index],
        fontsize=7.0)
    ax.set_ylabel(f"TEST AUC, lineage {LINEAGE}")
    ax.set_ylim(*span(np.concatenate(ends), pad=.22, headroom=.0))
    ax.set_xlim(-.6, len(H) - .4)
    ax.grid(axis="y", color=N["grid"], lw=.7, zorder=1)
    ax.set_axisbelow(True)
    tidy(ax)
    # legend and title above the axes, where neither can sit on a bar
    hs, ls = ax.get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=8.8, ncol=3,
               loc="upper left", bbox_to_anchor=(0.055, 0.955))
    fig.suptitle(f"Held-out drug TEST AUC by what the model was given for it, "
                 f"lineage {LINEAGE} held out",
                 fontsize=11, color=N["ink"], x=0.055, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    savefig(fig, "fig_sel_heldout")
    plt.show()

    beat = int((H["own - substitute"] > 0).sum())
    print(f"{beat} of {len(H)} held-out drugs score above their substituted "
          f"classmate")
    if trained is not None:
        print(f"cost of holding a drug out, against the same architecture "
              f"trained on all 11: median {H['cost of holding out'].median():+.4f} "
              f"TEST AUC, worst {H['cost of holding out'].min():+.4f} "
              f"({dlab(H['cost of holding out'].idxmin())})")
else:
    print("held-out stage not finished yet")
'''


NEWDRUGS_LEAD = """
### Six new drugs, never in training

Six drugs from the updated phenotype table that have at least 100 labelled
isolates in the lineage-2 test split, all held out of one run and scored from
their drug fields. Both bars carry a 95% bootstrap over isolates; the table adds
the paired interval of their difference and the co-resistance control. Columns
run by cosine to the nearest trained drug.
"""

NEWDRUGS_READ = """
**Early: this is the canary** (`df_TESTDRUGS_canary_L2`, fold 0 only, 8-epoch
cap) until `df_TESTDRUGS_L2` finishes; the cell switches to the full run by
itself. In the canary no drug separates from its substitute: the paired 95%
interval of own − substitute contains 0 for all six, including amoxicillin
(+0.078 [−0.049, +0.227], 10 resistant isolates). Ofloxacin scores 0.791 and
rifabutin 0.891 from fields that nearly duplicate a trained drug's. PAS,
cycloserine and amoxicillin have no target gene inside the 19 loci, so whatever
they score is co-resistance. The control column is empty or rests on at most 4
resistant isolates for every drug.
"""


NEWDRUGS = '''
# Six drugs from the updated phenotype table (models/drugfusion/extra_drugs.py),
# all held out of ONE run: masked from the loss on every row and excluded from
# early stopping. Reads the full run when it exists, the canary until then.
NEW_FULL, NEW_CANARY = f"df_TESTDRUGS_L{LINEAGE}", f"df_TESTDRUGS_canary_L{LINEAGE}"
NEW_RUN = NEW_FULL if load(NEW_FULL) else NEW_CANARY
new = load(NEW_RUN)
NEW_LABEL = {"PARA-AMINOSALICYLIC_ACID": "PAS"}

def nlab(d):
    return NEW_LABEL.get(d) or dlab(d)

def diff_ci(y, pa, pb, n_boot=N_BOOT, seed=0):
    # (lo, hi) of AUC(pa) - AUC(pb), paired bootstrap over the same isolates
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    k = y >= 0
    y, pa, pb = y[k].astype(int), pa[k], pb[k]
    rng = np.random.default_rng(seed)
    dr = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        dr.append(_auc_fast(y[i], pa[i]) - _auc_fast(y[i], pb[i]))
    dr = np.asarray(dr)
    dr = dr[np.isfinite(dr)]
    if dr.size < n_boot // 2:
        return np.nan, np.nan
    return float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))

_pf = mdir("drugfusion") / NEW_RUN / "MULTIDRUG_test_predictions.csv"
if new and new.get("held_out_all") and _pf.exists():
    _folds = new.get("cv_folds", [])
    print(f"{NEW_RUN}: arm {new.get('arm')}, {new.get('n_params'):,} parameters, "
          f"{len(_folds)} CV fold(s), epoch cap {new['protocol']['epochs']}, "
          f"best epoch {[f.get('best_epoch') for f in _folds]}; "
          f"trained on {len(new['trained_drugs'])} drugs, "
          f"{len(new['held_out_drugs'])} held out")
    P = pd.read_csv(_pf, dtype={"New_ID": str})
    rows = []
    for h in new["held_out_all"]:
        d, s = h["drug"], h["nearest_trained_drug"]
        y = P[f"y_{d}"].values
        # the substitute is the held-out drug's labels scored with the nearest
        # trained drug's vector, which is that drug's own prediction column
        own = auc_ci(y, P[f"P_S_{d}"].values)
        sub = auc_ci(y, P[f"P_S_{s}"].values)
        if abs(sub[0] - h["nearest_classmate_baseline"]["auc"]) > 1e-6:
            sub = (h["nearest_classmate_baseline"]["auc"], np.nan, np.nan)
        dlo, dhi = diff_ci(y, P[f"P_S_{d}"].values, P[f"P_S_{s}"].values)
        ctl = h["own_features"].get("control") or {}
        rows.append({"held out": d, "own features": own[0], "own lo": own[1],
                     "own hi": own[2], "substitute": sub[0], "sub lo": sub[1],
                     "sub hi": sub[2], "own - substitute": own[0] - sub[0],
                     "diff lo": dlo, "diff hi": dhi,
                     "nearest trained": s, "cosine": h["nearest_cosine"],
                     "n test": h["own_features"].get("n", 0),
                     "R": h["own_features"].get("n_R", 0),
                     "control AUC": ctl.get("auc", np.nan),
                     "control n": ctl.get("n", np.nan),
                     "control R": ctl.get("n_R", np.nan)})
    # cosine order, as in the held-out figure above
    ND = pd.DataFrame(rows).set_index("held out").sort_values("cosine",
                                                              ascending=False)
    disp = ND.copy()
    disp.index = [nlab(d) for d in ND.index]
    disp["nearest trained"] = [dlab(d) for d in ND["nearest trained"]]
    display(disp.style.format(
        {c: "{:.4f}" for c in ("own features", "own lo", "own hi", "substitute",
                               "sub lo", "sub hi", "control AUC")}
        | {c: "{:+.4f}" for c in ("own - substitute", "diff lo", "diff hi")}
        | {"cosine": "{:.3f}", "n test": "{:,.0f}", "R": "{:,.0f}",
           "control n": "{:,.0f}", "control R": "{:,.0f}"}, na_rep="-"))

    SHADE = ps.ramp(C_DF, 3, light=0.80)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(ND))
    w = 0.36
    ends = []
    for k, (col, lo, hi, colour, legend) in enumerate([
            ("own features", "own lo", "own hi", C_DF, "held out, own features"),
            ("substitute", "sub lo", "sub hi", SHADE[2],
             "held out, classmate substituted")]):
        v = ND[col].values.astype(float)
        e = yerr(ND[lo].values, ND[hi].values, v)
        ends += [v - e[0], v + e[1]]
        ax.bar(x + (k - .5) * w, v, w, color=colour, label=legend, zorder=3,
               yerr=e, error_kw=dict(lw=.85, ecolor=N["ink2"], capsize=1.8,
                                     zorder=4))
        for xi, val, up in zip(x + (k - .5) * w, v, e[1]):
            ax.text(xi, val + up + .006, f"{val:.3f}", ha="center", va="bottom",
                    fontsize=7.0, color=N["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{nlab(d)}\\n{ND.loc[d, 'n test']:,.0f} ({ND.loc[d, 'R']:,.0f} R)\\n"
         f"{ND.loc[d, 'cosine']:.3f} {dlab(ND.loc[d, 'nearest trained'])}"
         for d in ND.index], fontsize=7.4)
    ax.set_ylabel(f"TEST AUC, lineage {LINEAGE}")
    ax.set_ylim(*span(np.concatenate(ends), pad=.22, headroom=.10))
    ax.set_xlim(-.6, len(ND) - .4)
    ax.grid(axis="y", color=N["grid"], lw=.7, zorder=1)
    ax.set_axisbelow(True)
    tidy(ax)
    hs, ls = ax.get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=8.8, ncol=2,
               loc="upper left", bbox_to_anchor=(0.065, 0.955))
    fig.suptitle(f"New-drug TEST AUC by what the model was given for it, "
                 f"lineage {LINEAGE} held out",
                 fontsize=11, color=N["ink"], x=0.065, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    savefig(fig, "fig_new_drugs_heldout")
    plt.show()

    above = int((ND["own - substitute"] > 0).sum())
    clear = int(((ND["diff lo"] > 0) | (ND["diff hi"] < 0)).sum())
    print(f"{above} of {len(ND)} new drugs score above their substituted "
          f"classmate; the paired 95% interval of the difference excludes 0 "
          f"for {clear}")
else:
    print("no new-drug run has finished")
'''


PERDRUG = '''
# The base match-up, on every drug. Every family on the same 19 loci, the same
# modalities and the same split file, so fold k is the same isolates throughout.
#   1. eleven specialist LocusFusion models, one trained per drug
#   2. one LocusFusion model trained on all eleven drugs (11 output columns)
#   3. one DrugFusion model, the drug as an INPUT  (canonical: A3 lean)
#   4. LASSO, the linear baseline on the identical one-hot alignment
#   5. the stacked CNN (MD-CNN topology), loci stacked as channels
# A family with no finished run is dropped from the table and the figure rather
# than drawn empty, so this cell is re-runnable as baselines land.
# A3 with three pieces removed at once: no distance channels (token width 49,
# not 60), one locus encoder shared across loci instead of a per-locus FiLM
# adapter, and no keyed norm on the locus summaries. 870,401 parameters.
CANONICAL = f"df_Z_LEAN_L{LINEAGE}"           # A3 lean
FALLBACK = f"df_I_A3_L{LINEAGE}"              # full A3: all three pieces present
ALL_DRUGS = by_n(["ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE",
                  "STREPTOMYCIN", "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN",
                  "LEVOFLOXACIN", "MOXIFLOXACIN", "ETHIONAMIDE"])

df = load(CANONICAL) or load(FALLBACK)
df_name = ("DrugFusion (A3 lean)" if load(CANONICAL)
           else "DrugFusion (A3, full)")
lf_multi = load(f"v5_fixed_multi_L{LINEAGE}", "MULTIDRUG", "locusfusion")

#: key -> (legend, colour, how to reach one drug's result)
#  "per_drug" families store one run per drug; "multi" families store one run
#  with a per_drug block. Add a family here and it joins table and figure.
def _spec_run(d):
    return (f"v5_fixed_match_L{LINEAGE}"
            if load(f"v5_fixed_match_L{LINEAGE}", d, "locusfusion")
            else f"v5_fixed_L{LINEAGE}")

#: the stacked CNN writes its modality list into the file name, so its tag is
#: "<DRUG>__dna+protein+biophysical+regulatory", not "<DRUG>__dna".
CNN_TAG = "dna+protein+biophysical+regulatory"

def _cnn_run():
    """The input-matched all-modalities run, else the dna-only first attempt.
    The test is for a per-drug result file, not for any .json: cnn19_L2 is an
    empty older directory, and the run folder also holds summary.csv and
    weights_location.json, which are not drugs."""
    for run in (f"cnn19all_L{LINEAGE}", f"cnn19_L{LINEAGE}"):
        if list(mdir("stacked_cnn").glob(f"{run}/*__*.json")):
            return run
    return f"cnn19all_L{LINEAGE}"

def _tag_like(run, d, model, prefer):
    """This run's JSON tag for drug d: `prefer` when it exists, else the file
    beginning '<DRUG>__'. The CNN encodes its modality list in the tag, so the
    exact name is not known until the run has written something."""
    if load(run, prefer, model) is not None:
        return prefer
    hits = sorted(mdir(model).glob(f"{run}/{d}__*.json"))
    return hits[0].stem if hits else prefer

CNN_RUN = _cnn_run()
CNN_LABEL = ("stacked CNN" if CNN_RUN.startswith("cnn19all")
             else "stacked CNN, DNA only")

FAMILIES = [
    ("LF per-drug", "LocusFusion, per drug", C_LF,
     "per_drug", _spec_run, (lambda d: d), "locusfusion"),
    ("LF 11-drug", "LocusFusion, all 11 drugs", N["muted"],
     "multi", (lambda d: f"v5_fixed_multi_L{LINEAGE}"), (lambda d: "MULTIDRUG"),
     "locusfusion"),
    ("DrugFusion", df_name, C_DF,
     "multi", (lambda d: (CANONICAL if load(CANONICAL) else FALLBACK)),
     (lambda d: "MULTIDRUG"), "drugfusion"),
    # LASSO names its JSON "<DRUG>__dna-onehot-<locus_set>"; the CNN uses
    # "<DRUG>__<modalities joined by +>". Neither is just "<DRUG>".
    ("LASSO", "LASSO", ps.MODEL["lasso"],
     "per_drug", (lambda d: f"lasso_19_L{LINEAGE}"),
     (lambda d: f"{d}__dna-onehot-all"), "lasso"),
    ("stacked CNN", CNN_LABEL, ps.MODEL["cnn"],
     "per_drug", (lambda d: CNN_RUN),
     (lambda d: _tag_like(CNN_RUN, d, "stacked_cnn", f"{d}__{CNN_TAG}")),
     "stacked_cnn"),
]

def _cell(fam, d):
    """(cv_mean, test) for one family and drug, however that family stores it."""
    _, _, _, kind, runf, tagf, model = fam
    r = load(runf(d), tagf(d), model)
    if r is None:
        return np.nan, np.nan
    blk = (r.get("per_drug") or {}).get(d)
    if blk:                                   # a multi-drug run's per-drug block
        return (blk.get("cv_auc_mean", np.nan),
                (blk.get("test") or {}).get("auc", np.nan))
    if kind == "multi":                       # asked for a drug it did not train
        return np.nan, np.nan
    # a single-drug run: the top-level numbers ARE that drug's
    test = r.get("test_macro_auc", r.get("test_auc", np.nan))
    if not np.isfinite(test):
        test = (r.get("test") or {}).get("auc", np.nan)
    return r.get("cv_auc_mean", np.nan), test

rows = []
for d in ALL_DRUGS:
    row = {"drug": d}
    for fam in FAMILIES:
        cv, te = _cell(fam, d)
        row[f"{fam[0]} CV"], row[f"{fam[0]} TEST"] = cv, te
    rows.append(row)
P = pd.DataFrame(rows).set_index("drug")
# drop a family with nothing finished, so the figure never draws an empty series
PRESENT = [f for f in FAMILIES
           if P[[f"{f[0]} CV", f"{f[0]} TEST"]].notna().any().any()]
ABSENT = [f[0] for f in FAMILIES if f not in PRESENT]
P = P[[c for f in PRESENT for c in (f"{f[0]} CV", f"{f[0]} TEST")]]
if "DrugFusion CV" in P and "LF per-drug CV" in P:
    P["DF - LF per-drug (CV)"] = P["DrugFusion CV"] - P["LF per-drug CV"]

# uncertainty: fold spread for CV, a bootstrap over test isolates for TEST
ERR = {}
for d in ALL_DRUGS:
    for fam in PRESENT:
        key, _, _, kind, runf, tagf, model = fam
        run, tag = runf(d), tagf(d)
        _, sd = fold_sd(run, d, tag, model)
        pt, lo, hi = test_ci(run, d, tag, model)
        ERR[(key, d)] = dict(cv_sd=sd, test_lo=lo, test_hi=hi, test=pt)
_disp = P.copy()
_disp.index = [dlab(d) for d in P.index]
display(_disp.style.format("{:.4f}", na_rep="-"))

SERIES = [(f[0], f[1], f[2]) for f in PRESENT]

# a cell with too few resistant isolates is not scorable: blank it rather than
# draw it. LEVOFLOXACIN is the one in lineage 2.
for col in P.columns:
    if col.endswith("TEST"):
        P.loc[[not FEASIBLE.get(d, True) for d in P.index], col] = np.nan

drawn = [(k, lab, col) for k, lab, col in SERIES
         if P[[c for c in (f"{k} CV", f"{k} TEST") if c in P]].notna().any().any()]

if drawn:
    # not sharex: the two panels carry different n, so each needs its own
    # tick labels, and sharex would force one shared formatter
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 9.0))
    x = np.arange(len(P))
    n_ser = max(len(SERIES), 1)
    w = 0.82 / n_ser                      # bars fill the slot whatever n is
    for ax, suffix, lab, which in [
            (axes[0], "CV", "cross-validated AUC", "train"),
            (axes[1], "TEST", f"TEST AUC, lineage {LINEAGE}", "test")]:
        # alternating bands make the per-drug groups readable when a series is absent
        for i in range(0, len(P), 2):
            ax.axvspan(i - .5, i + .5, color="#f7f7f7", zorder=0)
        for i in range(len(P) - 1):
            ax.axvline(i + .5, color=N["grid"], lw=.8, zorder=1)
        ends = []
        for k, (key, legend, colour) in enumerate(SERIES):
            col = f"{key} {suffix}"
            if col not in P:
                continue
            v = P[col].values
            if suffix == "CV":
                e = np.nan_to_num(np.array(
                    [ERR.get((key, d), {}).get("cv_sd", np.nan) for d in P.index],
                    float))
                ends += [v - e, v + e]
            else:
                e = yerr([ERR.get((key, d), {}).get("test_lo", np.nan) for d in P.index],
                         [ERR.get((key, d), {}).get("test_hi", np.nan) for d in P.index],
                         v)
                ends += [v - e[0], v + e[1]]
            ax.bar(x + (k - (n_ser - 1) / 2) * w, v, w, color=colour, zorder=3, yerr=e,
                   error_kw=dict(lw=.85, ecolor=N["ink2"], capsize=1.8, zorder=4),
                   label=legend if suffix == "CV" else None)
        ax.set_ylabel(lab)
        ax.set_ylim(*span(np.concatenate(ends) if ends else [.7, 1.0],
                          pad=.16, headroom=.0, cap=1.005))
        ax.grid(axis="y", color=N["grid"], lw=.7, zorder=1)
        ax.set_axisbelow(True)
        ax.set_xlim(-.6, len(P) - .4)
        ax.set_xticks(x)
        ax.set_xticklabels([ntick(d, which) for d in P.index], fontsize=8.0)
        tidy(ax)
    # the legend goes ABOVE the axes, where it cannot sit on a bar
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.2,
               ncol=min(3, max(1, len(labels))),
               loc="upper left", bbox_to_anchor=(0.065, 0.945))
    fig.suptitle(f"Per-drug AUC by model family, lineage {LINEAGE} held out",
                 fontsize=11.5, color=N["ink"], x=0.065, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    savefig(fig, "fig_three_way")
    plt.show()

if ABSENT:
    print(f"no finished run, so absent from the table and figure: {ABSENT}")
if "LF per-drug CV" in P:
    n_spec = int(P["LF per-drug CV"].notna().sum())
    if n_spec < len(ALL_DRUGS):
        print(f"{len(ALL_DRUGS) - n_spec} of {len(ALL_DRUGS)} specialist models "
              "have not finished.")

# model size, since the match-up is partly about what each family costs
SIZES = {}
for key, run, tag, model in [
        ("DrugFusion", (CANONICAL if load(CANONICAL) else FALLBACK), "MULTIDRUG",
         "drugfusion"),
        ("stacked CNN", CNN_RUN, _tag_like(CNN_RUN, "ISONIAZID", "stacked_cnn",
                                           f"ISONIAZID__{CNN_TAG}"), "stacked_cnn"),
        ("LF per-drug", _spec_run("ISONIAZID"), "ISONIAZID", "locusfusion"),
        ("LF 11-drug", f"v5_fixed_multi_L{LINEAGE}", "MULTIDRUG", "locusfusion")]:
    r = load(run, tag, model)
    if r and r.get("n_params"):
        SIZES[key] = int(r["n_params"])
if "DrugFusion" in SIZES and "stacked CNN" in SIZES:
    print(f"parameters: DrugFusion {SIZES['DrugFusion']:,}, stacked CNN "
          f"{SIZES['stacked CNN']:,} "
          f"({SIZES['stacked CNN'] / SIZES['DrugFusion']:.1f}x)")

# The macro over all 11 drugs and the macro over the scorable 10 are different
# numbers, and families can swap order between them: LEVOFLOXACIN has 52
# resistant training isolates and is the cell the models disagree most about,
# yet it is the one cell whose result may not be read. The paired tests below
# use the scorable cells only.
if PRESENT:
    _ok = [FEASIBLE.get(d, True) for d in P.index]
    MAC = pd.DataFrame({
        "macro, all 11 drugs": {f[1]: P[f"{f[0]} CV"].mean() for f in PRESENT},
        f"macro, {sum(_ok)} scorable drugs":
            {f[1]: P.loc[_ok, f"{f[0]} CV"].mean() for f in PRESENT}})
    MAC["difference"] = MAC.iloc[:, 1] - MAC.iloc[:, 0]
    display(MAC.style.format({MAC.columns[0]: "{:.4f}", MAC.columns[1]: "{:.4f}",
                              "difference": "{:+.4f}"}, na_rep="-"))

# the paired tests, over the (fold, drug) cells the repo uses. Holm corrects
# across the comparisons drawn here, and each row says how its folds were
# verified to pair.
AUC_CELLS, HASHES, NCELLS = {}, {}, {}
for key, fam in [
        ("DrugFusion", (lambda d: (CANONICAL if load(CANONICAL) else FALLBACK),
                        lambda d: "MULTIDRUG", "drugfusion")),
        ("LF 11-drug", (lambda d: f"v5_fixed_multi_L{LINEAGE}",
                        lambda d: "MULTIDRUG", "locusfusion")),
        ("LF per-drug", (_spec_run, lambda d: d, "locusfusion")),
        ("stacked CNN", (lambda d: CNN_RUN,
                         lambda d: _tag_like(CNN_RUN, d, "stacked_cnn",
                                             f"{d}__{CNN_TAG}"), "stacked_cnn"))]:
    runf, tagf, model = fam
    AUC_CELLS[key] = family_map(fold_cells, runf, tagf, model, ALL_DRUGS) or None
    HASHES[key] = family_map(cell_hashes, runf, tagf, model, ALL_DRUGS)
    NCELLS[key] = family_map(cell_sizes, runf, tagf, model, ALL_DRUGS)

COMPARE = [("DrugFusion", "LF per-drug"), ("DrugFusion", "LF 11-drug"),
           ("DrugFusion", "stacked CNN"), ("LF per-drug", "stacked CNN"),
           ("LF 11-drug", "stacked CNN")]
rows = []
for a, b in COMPARE:
    res = wilcoxon_pair(AUC_CELLS.get(a), AUC_CELLS.get(b))
    if res is None:
        continue
    n, md, hl, pv = res
    rows.append({"A": a, "B": b, "n_cells": n, "mean delta": md, "HL": hl,
                 "p": pv,
                 "folds": pairing_evidence(HASHES[a], HASHES[b],
                                           NCELLS[a], NCELLS[b])})
if rows:
    W = pd.DataFrame(rows)
    W["p_holm"] = holm(W.p.values)
    print("")
    display(W.set_index(["A", "B"]).style.format(
        {"mean delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
         "p_holm": "{:.4g}"}))
else:
    print("")
    print("not enough paired (fold, drug) cells for a test yet")
'''

CONTROL = '''
def control_frame(run, tag="MULTIDRUG"):
    r = load(run, tag)
    if r is None:
        return None
    rows = {}
    for f in r.get("cv_folds", []):
        for d, m in f.get("per_drug", {}).items():
            c = m.get("control") or {}
            rows.setdefault(d, {"auc": [], "control_auc": [], "n": [],
                                "n_all": [], "n_all_R": []})
            rows[d]["auc"].append(m.get("auc", np.nan))
            rows[d]["control_auc"].append(c.get("auc", np.nan))
            rows[d]["n"].append(c.get("n", 0))
            # the folds partition the CV pool, so these sum to the drug's n
            rows[d]["n_all"].append(m.get("n", 0))
            rows[d]["n_all_R"].append(m.get("n_R", 0))
    if not rows:
        return None
    def _sd(v):
        v = [x for x in v if np.isfinite(x)]
        return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
    return pd.DataFrame({d: {"auc": np.nanmean(v["auc"]),
                             "auc_sd": _sd(v["auc"]),
                             "control_auc": np.nanmean(v["control_auc"]),
                             "control_sd": _sd(v["control_auc"]),
                             "n": int(np.nansum(v["n_all"])),
                             "n_R": int(np.nansum(v["n_all_R"])),
                             "control_n": int(np.nansum(v["n"]))}
                         for d, v in rows.items()}).T

for run in (f"df_A5_ec_L{LINEAGE}", f"df_I_A3_L{LINEAGE}", f"df_I_A2_L{LINEAGE}"):
    C = control_frame(run)
    if C is None:
        continue
    C = C[[FEASIBLE.get(d, True) for d in C.index]]
    C = C.reindex(by_n(list(C.index)))      # the notebook's one drug order
    C["drop"] = C.control_auc - C.auc
    print(f"co-resistance control, {run}")
    _c = C.copy()
    _c.index = [dlab(d) for d in C.index]
    display(_c.style.format(
        {"auc": "{:.4f}", "auc_sd": "{:.4f}", "control_auc": "{:.4f}",
         "control_sd": "{:.4f}", "drop": "{:+.4f}", "control_n": "{:,.0f}",
         "n": "{:,.0f}", "n_R": "{:,.0f}"},
        na_rep="-"))

    fig, ax = plt.subplots(figsize=(11.6, 4.2))
    x = np.arange(len(C))
    ekw = dict(lw=.85, ecolor=N["ink2"], capsize=2, zorder=4)
    ax.bar(x - .19, C.auc, .38, color=C_DF, zorder=3,
           yerr=np.nan_to_num(C.auc_sd.values.astype(float)), error_kw=ekw,
           label="all isolates")
    ax.bar(x + .19, C.control_auc, .38, color=N["muted"], zorder=3,
           yerr=np.nan_to_num(C.control_sd.values.astype(float)), error_kw=ekw,
           label="classmate-susceptible only")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{dlab(d)}\\n{int(r.n):,} ({int(r.n_R):,} R)\\n"
         f"restricted {int(r.control_n):,}" for d, r in C.iterrows()],
        fontsize=7.0)
    ax.set_ylabel("cross-validated AUC")
    ends = np.concatenate([C.auc.values - np.nan_to_num(C.auc_sd.values),
                           C.auc.values + np.nan_to_num(C.auc_sd.values),
                           C.control_auc.values - np.nan_to_num(C.control_sd.values),
                           C.control_auc.values + np.nan_to_num(C.control_sd.values)]
                          ).astype(float)
    ax.set_ylim(*span(ends, pad=.14, headroom=.0))
    ax.set_xlim(-.6, len(C) - .4)
    if ax.get_ylim()[0] < 0.5:
        ax.axhline(0.5, color=N["ink2"], lw=1.0, ls=(0, (4, 2)), zorder=2)
        ax.text(-.56, 0.5, "chance", va="bottom", ha="left", fontsize=7.4,
                color=N["ink2"])
    ax.grid(axis="y", color=N["grid"], lw=.7, zorder=1)
    ax.set_axisbelow(True)
    tidy(ax)
    hs, ls = ax.get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=8.8, ncol=2,
               loc="upper left", bbox_to_anchor=(0.06, 0.93))
    fig.suptitle(f"Per-drug AUC with and without the co-resistance "
                 f"restriction, lineage {LINEAGE} held out",
                 fontsize=11, color=N["ink"], x=0.06, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    savefig(fig, "fig_results_control")
    plt.show()
    break
else:
    print("no run with a co-resistance control yet")
'''

SIG = '''
from itertools import combinations
from scipy.stats import wilcoxon

cands = {"A0": f"df_I_A0_L{LINEAGE}", "A1": f"df_I_A1_L{LINEAGE}",
         "A2": f"df_I_A2_L{LINEAGE}", "A3": f"df_I_A3_L{LINEAGE}",
         "A4gi": f"df_A4_gi1_L{LINEAGE}", "A4zero": f"df_A4_zero_L{LINEAGE}",
         "A5": f"df_A5_ec_L{LINEAGE}", "SHUF": f"df_I_SHUF_A2_L{LINEAGE}",
         "NOENC": f"df_X_NOENC_A3_L{LINEAGE}", "MIN32": f"df_X_MIN32_A3_L{LINEAGE}",
         "MINF": f"df_X_MINF_A3_L{LINEAGE}", "1DIST": f"df_A3_1dist_L{LINEAGE}",
         "LEAN": f"df_Z_LEAN_L{LINEAGE}"}
have = {k: fold_cells(v) for k, v in cands.items()}
have = {k: v for k, v in have.items() if v}

if len(have) >= 2:
    out = []
    for a, b in combinations(have, 2):
        ks = sorted(set(have[a]) & set(have[b]))
        if len(ks) < 6:
            continue
        xa = np.array([have[a][k] for k in ks])
        xb = np.array([have[b][k] for k in ks])
        d = xa - xb
        p = wilcoxon(xa, xb, alternative="two-sided",
                     zero_method="wilcox").pvalue
        walsh = sorted((d[i] + d[j]) / 2 for i in range(len(d))
                       for j in range(i, len(d)))
        out.append({"a": a, "b": b, "n_cells": len(ks), "mean_delta": d.mean(),
                    "HL": float(np.median(walsh)), "p": float(p)})
    W = pd.DataFrame(out).sort_values("p")
    W["p_holm"] = holm(W.p.values)
    display(W.set_index(["a", "b"]).style.format(
        {"mean_delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
         "p_holm": "{:.4g}"}))
else:
    print("need two finished arms to compare")
'''


SHUFFLE_GATE = '''
ABS = "experiments/abstract_models"
GATE_FAMILIES = [
    ("DrugFusion A2", f"df_I_A2_L{LINEAGE}", f"df_I_SHUF_A2_L{LINEAGE}",
     "drugfusion"),
    ("effect field", f"effectfield_L{LINEAGE}", f"shuffle_effectfield_L{LINEAGE}",
     ABS),
    ("mechanism graph", f"graph_L{LINEAGE}", f"shuffle_graph_L{LINEAGE}", ABS)]

got = [(nm, a, b, m) for nm, a, b, m in GATE_FAMILIES
       if load(a, "MULTIDRUG", m) and load(b, "MULTIDRUG", m)]

if got:
    lab = []
    for nm, real, _, model in got:
        n = (load(real, "MULTIDRUG", model) or {}).get("n_params")
        lab.append(f"{nm}\\n{n:,} params" if n else nm)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    x = np.arange(len(got))
    w = 0.34
    for ax, kind in [(axes[0], "CV"), (axes[1], "TEST")]:
        ends = []
        for k, (col, colour, legend) in enumerate(
                [(1, C_DF, "drug features"),
                 (2, N["muted"], "shuffled drug features")]):
            v, e = [], [[], []]
            for nm, real, shuf, model in got:
                run = real if k == 0 else shuf
                r = load(run, "MULTIDRUG", model) or {}
                if kind == "CV":
                    v.append(r.get("cv_auc_mean", np.nan))
                    e[0].append(r.get("cv_auc_std", 0.0) or 0.0)
                    e[1].append(r.get("cv_auc_std", 0.0) or 0.0)
                else:
                    pt, lo, hi = macro_test_ci(run, "MULTIDRUG", model)
                    v.append(pt)
                    e[0].append(max(pt - lo, 0) if np.isfinite(lo) else 0.0)
                    e[1].append(max(hi - pt, 0) if np.isfinite(hi) else 0.0)
            v = np.array(v, float)
            e = np.array(e, float)
            ends += [v - e[0], v + e[1]]
            ax.bar(x + (k - .5) * w, v, w, color=colour, zorder=3, yerr=e,
                   error_kw=dict(lw=.85, ecolor=N["ink2"], capsize=2, zorder=4),
                   label=legend if kind == "CV" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(lab, fontsize=8.0)
        ax.set_ylabel(macro_label("CV") if kind == "CV" else macro_label("test"))
        ax.set_ylim(*span(np.concatenate(ends), pad=.30, headroom=.0))
        ax.set_xlim(-.6, len(got) - .4)
        ax.grid(axis="y", color=N["grid"], lw=.7, zorder=1)
        ax.set_axisbelow(True)
        tidy(ax)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=8.8, ncol=2, loc="upper left",
               bbox_to_anchor=(0.06, 0.95))
    fig.suptitle(f"Each model against its own shuffled drug features, "
                 f"lineage {LINEAGE} held out",
                 fontsize=11, color=N["ink"], x=0.06, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    savefig(fig, "fig_shuffle_gate")
    plt.show()

    rows = []
    for nm, real, shuf, model in got:
        res = wilcoxon_pair(fold_cells(real, "MULTIDRUG", model),
                            fold_cells(shuf, "MULTIDRUG", model))
        if res is None:
            continue
        n, md, hl, pv = res
        rows.append({"model": nm, "n_cells": n, "CV delta": md, "HL": hl,
                     "p": pv,
                     "folds": pairing_evidence(
                         cell_hashes(real, "MULTIDRUG", model),
                         cell_hashes(shuf, "MULTIDRUG", model),
                         cell_sizes(real, "MULTIDRUG", model),
                         cell_sizes(shuf, "MULTIDRUG", model))})
    if rows:
        S = pd.DataFrame(rows)
        S["p_holm"] = holm(S.p.values)
        display(S.set_index("model").style.format(
            {"CV delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
             "p_holm": "{:.4g}"}))
else:
    print("no model with a finished shuffled-feature control yet")
'''

LATENT = '''
LAT = "experiments/drug_latent_read"
# TWO references, because they answer different questions and disagree.
#
#   df_Z_NODIST_L2 is the ONE-CHANGE baseline, and what the experiment
#   pre-registered. Every arm in drug_latent_read was built on its tower
#   configuration -- locus_encoder "adapter", summary_norm "keyed", and
#   --no-distance (submit.sh puts that flag in the shared lf() helper) -- so an
#   arm differs from it by the across-locus stage and nothing else. The
#   parameter counts confirm it: 880,129 - 615,169 = 264,960, which is exactly
#   two transformer encoder layers at d_model 128, dim_ff 256.
#
#   df_Z_LEAN_L2 is the CURRENT canonical model. It is NODIST plus two further
#   changes (shared locus encoder, no keyed summary norm), so a delta measured
#   against it confounds three changes at once and cannot be attributed to the
#   stage this experiment is about. It is reported because canonical is what
#   the rest of this notebook compares against, not because it isolates
#   anything.
#
# The two tie each other (HL -0.0003, p = 0.69 over 50 cells), so the numbers
# are close; the attribution is what differs.
REF_PRE = f"df_Z_NODIST_L{LINEAGE}"
REF_CANON = CANONICAL if load(CANONICAL) else FALLBACK
REFS = [(lab, r) for lab, r in (("vs NODIST (one change)", REF_PRE),
                                ("vs canonical", REF_CANON)) if load(r)]
# the drawn reference line is the one-change baseline: it is the comparison the
# experiment is for. The canonical model appears in the tables.
ref_cv, _, ref_te = macro(REF_PRE) if load(REF_PRE) else (np.nan, np.nan, np.nan)

cells, skipped = [], []
for d in sorted(mdir(LAT).glob(f"*_L{LINEAGE}")):
    r = load(d.name, "MULTIDRUG", LAT)
    if r is None:
        continue
    n_folds = len(r.get("cv_folds", []))
    if d.name.startswith("canary_") or n_folds < 5:
        skipped.append((d.name, n_folds))
        continue
    cells.append((d.name, r))

if cells:
    cells.sort(key=lambda c: -c[1].get("cv_auc_mean", 0))
    lab = [f"{n.replace(f'_L{LINEAGE}', '').replace('_', ' ')}\\n"
           f"{r['n_params'] / 1000:,.0f}k params" for n, r in cells]
    cv = np.array([r.get("cv_auc_mean", np.nan) for _, r in cells], float)
    sd = np.array([r.get("cv_auc_std", np.nan) for _, r in cells], float)
    ci = [macro_test_ci(n, "MULTIDRUG", LAT) for n, _ in cells]
    te = np.array([c[0] for c in ci], float)
    te_e = yerr([c[1] for c in ci], [c[2] for c in ci], te)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))
    bars(axes[0], lab, cv, errs=sd, ref=ref_cv, ref_label="no-distance A3, CV",
         tick_fs=7.6)
    title(axes[0], "CV macro AUC")
    bars(axes[1], lab, te, errs=te_e, ref=ref_te,
         ref_label="no-distance A3, TEST", ylabel=macro_label("test"),
         tick_fs=7.6)
    title(axes[1], f"TEST macro AUC, lineage {LINEAGE}")
    fig.tight_layout()
    savefig(fig, "fig_drug_latent_read")
    plt.show()

    T = pd.DataFrame({"cell": [n for n, _ in cells],
                      "params": [r["n_params"] for _, r in cells],
                      "CV": cv, "CV sd": sd, "TEST": te})
    fmt = {"params": "{:,.0f}", "CV": "{:.4f}", "CV sd": "{:.4f}", "TEST": "{:.4f}"}
    for rlab, rrun in REFS:
        rcv, _, _ = macro(rrun)
        T[f"CV {rlab}"] = T.CV - rcv
        fmt[f"CV {rlab}"] = "{:+.4f}"
    display(T.set_index("cell").style.format(fmt, na_rep="-"))

    # the paired tests, one block per reference. Holm corrects within a
    # reference, not across the two: the same arm appears once per reference,
    # so pooling them would correct a family that contains each arm twice.
    for rlab, rrun in REFS:
        rows = []
        for n, _ in cells:
            res = wilcoxon_pair(fold_cells(n, "MULTIDRUG", LAT), fold_cells(rrun))
            if res is None:
                continue
            k, md, hl, pv = res
            rows.append({"cell": n, "reference": rrun, "n_cells": k,
                         "CV delta": md, "HL": hl, "p": pv,
                         "folds": pairing_evidence(cell_hashes(n, "MULTIDRUG", LAT),
                                                   cell_hashes(rrun),
                                                   cell_sizes(n, "MULTIDRUG", LAT),
                                                   cell_sizes(rrun))})
        if rows:
            R = pd.DataFrame(rows)
            R["p_holm"] = holm(R.p.values)
            print(f"\\n{rlab}: {rrun}")
            display(R.set_index("cell").style.format(
                {"CV delta": "{:+.4f}", "HL": "{:+.4f}", "p": "{:.4g}",
                 "p_holm": "{:.4g}"}))
if skipped:
    print("not shown, fewer than 5 folds: "
          + ", ".join(f"{n} ({k} fold)" for n, k in skipped))
if not cells:
    print("no finished drug-latent-read cell yet")
'''

CELLS = [
    md("""
# DrugFusion results

Re-run this as results land. Every cell tolerates a missing run: an unfinished
cell shows as `running` or `not submitted` and its plot is skipped.

The completion table is first, then the base match-up against the other model
families, then the held-out drugs, then one section per setting we are choosing
— arm, representation, model size, which parts are load-bearing,
genetic-interaction bias, locus prior — each with a plot and what it says.
Nothing here trains anything.

Two conventions hold throughout. Drugs always appear in the same order, by
number of labelled **training** isolates, descending; that key exists for every
drug, including the one with no scorable test cell. And every per-drug axis
carries its own n: a CV panel is labelled with training isolates and their
resistant count, a TEST panel with the held-out lineage's isolates and theirs.
"""),
    code(SETUP),

    md("""
## Completion

One row per cell the sweep defines, with its macro CV AUC over the trained drugs.
"""),
    code(COMPLETION),

    md("""
## The base match-up: every model family, on every drug

The comparison the design is for, in one place. Up to five families, whichever
have finished:

1. **LocusFusion, per drug** — eleven models, one trained per drug,
2. **LocusFusion, all 11 drugs** — one model with eleven output columns,
3. **DrugFusion (A3 lean)** — one model with the drug as an input: no distance
   channels, a shared locus encoder, no keyed summary norm,
4. **LASSO** — L1-logistic on the identical one-hot alignment,
5. **stacked CNN** — MD-CNN topology, loci stacked as channels.

All of them read the same 19 loci, the same modalities and the same split file,
so fold *k* is the same isolates in every model and the comparison is of models
rather than of inputs. Each panel's tick labels carry that panel's n: CV the
isolates in the CV pool for that drug, TEST the isolates in the held-out
lineage, each with its resistant count.

Error bars are sd over the 5 folds on CV, for every family. On TEST they are a
95% bootstrap over isolates, and only for the families that saved per-isolate
predictions — LocusFusion and DrugFusion. LASSO and the stacked CNN record only
a summary AUC, so their TEST bars have no interval; that is missing
uncertainty, not small uncertainty.

The paired table under the figure is the comparison proper. `folds` says how
each row's pairing was checked: `val_ids_sha1` where both runs record a
comparable hash, and otherwise the weaker check that the two scored the same
number of isolates, with the same resistant count, in every shared cell — a
multi-drug run hashes the union of all drugs' validation ids, so its hash never
equals a per-drug run's even when the isolates are identical. Holm corrects
across the rows drawn there.
"""),
    code(PERDRUG),

    md("""
A positive delta means the single pair model beat the specialist trained on that
drug alone. Drugs with few resistant isolates are where a multi-task model is
expected to gain, since it borrows structure from the drugs that have labels.
Levofloxacin's CV is readable but its TEST is not: it has no feasible test cell
in this lineage, so that slot is blank.

Read the two tables together, because they disagree. On the macro over all 11
drugs DrugFusion leads the stacked CNN by about 0.010 at an eighth of the
parameters; on the 50 scorable (fold, drug) cells the same two tie (Holm-
corrected p above 0.3), and nearly the whole macro gap is Levofloxacin, the one
cell whose number may not be read. What survives the paired test is that the
eleven LocusFusion specialists beat both, and that DrugFusion beats the
11-drug LocusFusion model. The parameter counts printed above the tables are
not in dispute either way.

The stacked CNN is in this figure but not in the DrugFusion-settings figure
below, which is a DrugFusion-against-LocusFusion comparison on a macro axis
that includes the unscorable cell.
"""),

    md("""
## Held-out drugs

Each drug is removed from training entirely, then scored on the held-out
lineage three ways: by the model that *did* train on it, by its own drug
features alone, and with its nearest trained drug's vector substituted. The
last two come from the held-out run itself; the first is a separate run. Tick
labels carry the test n and its resistant count, then the cosine to the nearest
trained drug and which drug that is; all three bars for a drug are on the same
isolates.

This is the one figure that does not use the notebook's shared drug order: the
columns run by cosine, descending, because the substituted bar means nothing
without it.

The in-training comparator is **`df_I_A3`, not the canonical lean model**: the
held-out runs are full A3 (881,537 parameters, per-locus encoder adapter, keyed
summary norm, 60 channels), so A3 is the only run that answers "what did
holding this drug out cost" without also changing the architecture.
"""),
    code(HELDOUT),

    md("""
Read the three bars together. The first is the ceiling the other two are
reaching for, and the third line of each tick label is what the middle and
right bars have to be read against: a drug whose nearest trained drug is almost
itself should tie its substitute, and one sharing no target with any trained
drug should score worse but has a weak substitute to beat.
"""),

    md(NEWDRUGS_LEAD),
    code(NEWDRUGS),
    md(NEWDRUGS_READ),

    md("""
## Every setting against the baseline

Each DrugFusion setting's macro AUC over all 11 drugs, against LocusFusion
v5_fixed trained on the same 11 drugs and the same folds. Circles are
cross-validation (± 1 sd over the 5 folds), diamonds the held-out lineage (95%
bootstrap over isolates); the two vertical lines are that baseline's own CV and
TEST. The axis label carries the n behind both: the macro averages 11 drugs
over the whole CV pool and over the whole held-out lineage, so unlike the
per-drug figures there is one n for every bar here.
"""),
    code(HEADLINE),

    md("""
The reference line is the thing to read against. A setting at or above it does
in one model, with the drug as an input, what the conventional multi-drug model
does with 11 output columns — which is the claim the whole design rests on.
"""),

    md("""
## Selection 0: does the pair model reproduce the single-drug model?

The gate. The identical architecture restricted to one drug's rows, against
LocusFusion v5_fixed on the same folds. This has to tie before any multi-drug
number means anything.
"""),
    code(GATE),

    md("""
## Selection 1: where the drug vector joins

A0 is the one-hot control and cannot score an unseen drug. `SHUF` hands every
drug another drug's features — an arm that does not beat it is reading drug
identity, not drug biology.
"""),
    code(ARMS),

    md("""
## Selection 2: the drug representation

Gene tokens, gene tokens plus a gene-identity embedding, and the flat 64-dim
vector, all at arm A2. On trained drugs these are expected to tie; the
representation is load-bearing only for a drug absent from training.
"""),
    code(REPR),

    md("""
## Selection 3: how small the drug tower can be

The drug tower is 173,824 parameters, 76% of it one transformer layer attending
over 1–3 tokens. These cells remove it, remove feature fields, and narrow the
token width, each a strict simplification of the one before so a loss can be
attributed.
"""),
    code(SIZE),

    md("""
## Selection 4: which parts of the architecture are load-bearing

Each of the first four cells removes one piece from A3 and changes nothing else,
so a tie means the piece can go. `no distance channels` is the one that changes
the model's cost rather than its size: with no channel indexed by the drug set,
the 323-token stage 1 is drug-independent and runs once per isolate instead of
once per (isolate, drug), and a drug absent from training needs no new channel.

`lean` is the only cell that stacks: it removes the distance channels, the
per-locus encoder adapter and the keyed summary norm together, which is why
three ties in the single-piece cells do not on their own license it. It is the
canonical DrugFusion model from here on, at 870,401 parameters.

The distance ablation now has three measured points rather than two: A3 with a
site-proximity channel per drug, `one distance channel` with a single shared
one, and `no distance channels`. One channel is the best DrugFusion cell on
this split, and it is not free — that channel is indexed by the drug, so stage
1 stops being drug-independent and runs once per (isolate, drug) instead of
once per isolate. `lean` is still the canonical model.
"""),
    code(SIMPLIFY),

    md("""
Each simplification against A3 over the same (fold, drug) cells. These are
tested against the one baseline rather than against each other, so Holm here
corrects across this family only — folding them into the all-pairwise table
below would spend the correction on comparisons nobody is making.

`lean` is canonical because it is simpler at equal accuracy, not because it is
better. Against A3 it is +0.0004, p = 0.47; against `no distance channels`,
which it replaces, +0.0014 with HL −0.0003 and p = 0.69 over the 50 (fold, drug)
cells — a tie either way. It is also 0.0050 *worse* on TEST than `no distance
channels` (0.9048 vs 0.9098) and its fold spread is 2.4× wider (sd 0.0066 vs
0.0027). What it buys is three fewer mechanisms for 11,136 fewer parameters
(9,728 of them against `no distance channels`).
"""),
    code(SIMPLIFY_SIG),

    md("""
## Selection 5: does the genetic-interaction matrix help?

Arm A4 with the Kresse matrix in its drug-by-locus bias, against the same arm
with the bias zeroed. The pair is what separates "the GI data helps" from "the
extra architecture helps".
"""),
    code(GI),

    md("""
## Selection 6: restricting which loci a drug may read

Arm A5 masks out every locus outside the drug's own biology (its targets,
widened by shared EC class) at both fusion and the readout. It adds no
parameters. The per-drug table shows what each drug gave up or gained.
"""),
    code(PRIOR),

    md("""
## Other model families on the same folds

Two experiments finished on this split and pair with the runs above cell for
cell. Each has its own notebook — `experiments/abstract_models/results.ipynb`
and `experiments/drug_latent_read/results.ipynb` — so what follows is one
figure and one table each, enough to place them beside DrugFusion.

The first is the gate: every model against **its own** shuffled drug features,
submitted in the same batch so the pair never straddles a code change. A model
that ties its own shuffle is reading the drug as an identifier, whatever its
leaderboard position.
"""),
    code(SHUFFLE_GATE),

    md("""
Three architectures that share no components give the same answer, so this is a
property of the data as it is posed here, not of one design. The effect field
is 7,719 parameters and the graph 20,577, against DrugFusion's 880k — two
orders of magnitude apart, same verdict.

## Drug-latent read

Whether the across-locus transformer can be removed. A3 re-runs that stage
once per drug: free on 19 loci, the dominant cost on the whole genome. Each
bar is one 11-drug model, named `<tower>_<arm>`:

| cell | tower, loci | what the drug does |
|---|---|---|
| `lf nofuse A3` | LocusFusion, 19 | A3 with the across-locus stage deleted (`--fusion-layers 0`) and nothing in its place: the drug FiLMs the locus vectors, then the readout |
| `lf A6` | LocusFusion, 19 | A6: drug FiLM, then 8 drug queries cross-attend the locus vectors, then 1 layer of self-attention over those 8 latents. No across-locus stage |
| `gf19r A2` | GenomeFusion, 19r (44 loci) | A2: the across-locus stage runs once per isolate; the drug enters only as the readout query |
| `gf19r A3` | GenomeFusion, 19r | A3: the drug FiLMs the locus vectors and the across-locus stage runs once per drug |
| `gf19r A6` | GenomeFusion, 19r | A6, as above |

The towers differ in input as well as code: `lf` reads the 19-locus MSA
tokens, `gf19r` reads VCF tokens over the 19 loci plus their regulatory
neighbours. So compare arms within a tower. The reference line is
`df_Z_NODIST_L2`, A3 on the LocusFusion tower without distance channels, which
is the configuration every `lf` cell was built on; the canonical lean model
appears in the tables only. All five cells share its folds exactly. The two
whole-genome cells (`gf_genome_A2`, `gf_genome_A6`) have one fold each and are
listed under the tables, not drawn.
"""),
    code(LATENT),

    md("""
## Co-resistance control

Per-drug CV AUC restricted to isolates susceptible to the other drugs of the
same class, or to non-MDR isolates for a drug with no classmate. This is the
main threat to every number above. Tick labels carry both n: the drug's whole
CV pool with its resistant count, then how many of those isolates survive the
restriction.
"""),
    code(CONTROL),

    md("""
## Significance

Exact paired Wilcoxon over the (fold, drug) cells, with a Hodges–Lehmann
estimate and Holm correction across the comparisons made — the repo's
convention.
"""),
    code(SIG),

    md("""
## Caveats

- **The stacked CNN is matched on everything except promoter windows.** Same
  split file, same 5 folds (`val_ids_sha1` identical in all 55 cells), same
  test isolates, same protocol (300 epochs, patience 30, min_epochs 50, batch
  128, same learning rate) and the same 19 loci of DNA, protein and biophysical
  input. But `modalities/loader.py` gives a **single-drug** run only that drug's
  WHO regulatory set -- 1-3 promoter regions -- while a **multi-drug** run gets
  the union over its drugs, 17. So each per-drug CNN here saw 1-3 promoters
  against LocusFusion's and DrugFusion's 17. That handicaps the CNN, so it does
  not threaten the measured tie; it does mean no claim that DrugFusion *beats*
  the CNN can be made from these runs. `cnn19reg_L2`, re-run with
  `--regulatory-union`, closes the gap.
- Nothing here is a paper number: one held-out lineage, 5 CV folds.
- Run-to-run drift is ~0.002 (AGENTS.md). Differences at that scale are noise,
  and one run per cell gives no estimate of it.
- Co-resistance inflates every per-drug AUC. The control mitigates it; for
  several drugs it leaves too few resistant isolates to be conclusive, and for
  one it has previously fallen below chance.
- `LEVOFLOXACIN` has no feasible test cell in any lineage: it trains but is
  never scored, and it is excluded from the held-out stage. The per-drug
  figures blank that cell; the macro AUCs reported by the runners still average
  it in, so the macro TEST is not a clean average over scorable cells.
- The substituted-classmate bar in the held-out figure has no error bar: that
  scoring is reported as a single AUC, with no per-isolate predictions saved to
  bootstrap.
- Ethionamide rides on the known MSA insertion bug in Sai's `ethA` (AGENTS.md),
  so an ETO result is partly an input artefact.
- The GI matrix covers 15 of the 19 loci; AMIKACIN and KANAMYCIN get an
  all-zero GI row, so A4 reduces to A3 for them.
- Any A4 result produced before 2026-11-18 is invalid: torch read the float
  attention mask as boolean on its native fast path and the logits were NaN.
- The held-out stage is ten single numbers, not a significance test.
- The six new drugs are read from a canary (fold 0 only, 8-epoch cap) until
  `df_TESTDRUGS_L2` finishes.
"""),
]

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    out = HERE / "results.ipynb"
    out.write_text(json.dumps(NB, indent=1) + "\n")
    print(f"wrote {out} ({len(CELLS)} cells)")
