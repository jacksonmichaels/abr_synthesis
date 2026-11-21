"""What each DrugFusion variant removes, and what the removal cost.

The data layer behind `fig_variants.py`. Two jobs:

1. **Structure, from the checkpoint only.** For every run, token width,
   parameter count and the presence or absence of each mechanism are read out
   of `ck["state_dict"]` and `ck["config"]`, never out of the results JSON. Result
   JSONs written before 2026-11-20 misreport a `--no-distance` run's
   `token_width` as 60 with eleven `site_proximity:*` channels it never used
   (the trainer then wrote `C_BASE + len(drugs)` unconditionally; it now reads
   the width off the model, `layout.describe_input`), so for every run drawn
   here the JSON is wrong about exactly the thing these figures are about. `token_width()` reads
   `geno.tok_proj.weight.shape[1]`, which is the real input width.

2. **Accuracy, paired.** The JSON is used for AUC and nothing else. The delta
   against `df_I_A3_L2` is the mean over the 50 paired (fold, drug) cells with
   LEVOFLOXACIN excluded (it has no feasible cell in lineage 2), which is the
   quantity the Wilcoxon p-value tests. The macro `cv_auc_mean` in the same
   JSON averages over all eleven trained drugs *including* LEVOFLOXACIN, so the
   two can disagree in sign; both are carried, named apart.

Method follows `models/drugfusion/make_results.py`: `load`, per-fold cells from
`cv_folds`, exact paired Wilcoxon with a Hodges-Lehmann estimate and Holm
correction, fold sd with ddof=1 (the estimator every error bar in the repo
uses; the JSON's own `cv_auc_std` is ddof=0).

Nothing here loads the token cache or runs a forward pass, so it is cheap; the
figures that use it are still rendered through `job.sbatch`.
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import multiplicity as mc                                    # noqa: E402

RESULTS = ROOT / "outputs" / "results"
WEIGHTS = ROOT / "outputs" / "model_weights_df"
LINEAGE = 2
TAG = "MULTIDRUG"

#: the 60-channel A3 run every Z/X variant is one change away from
BASE = "df_I_A3_L2"

#: run -> short label for an axis. Order is the order the figures draw.
RUNS = {
    "df_I_A3_L2": "A3 baseline",
    "df_Z_NODIST_L2": "no distance channels",
    "df_Z_SHAREDENC_L2": "shared locus encoder",
    "df_Z_NOKEYNORM_L2": "no keyed summary norm",
    "df_Z_CODEBOOK_L2": "codebook [NULL] token",
    "df_Z_LEAN_L2": "lean: the three stacked",
    "df_X_NOENC_A3_L2": "no drug-tower transformer",
    "df_X_MIN_A3_L2": "genes_min drug fields",
    # both MINF and MIN32 also drop the transformer and narrow the tower to 32:
    # neither is a single change from A3, whatever its name suggests.
    "df_X_MINF_A3_L2": "genes_min_frac, no enc., tower 32",
    "df_X_MIN32_A3_L2": "genes_min, no enc., tower 32",
}

#: which sub-family a run belongs to, for the within-family Holm correction
#: the results notebook reports (`Z` = the genotype-tower simplifications,
#: `X` = the drug-tower ones).
FAMILY = {r: ("Z" if "_Z_" in r else "X") for r in RUNS if r != BASE}

#: the mechanisms the matrix figure draws, in column order.
#: key -> (label, side) where side is "geno" or "drug".
MECHANISMS = {
    "distance": ("binding-site\ndistance channels", "geno"),
    "adapter": ("per-locus\nFiLM adapter", "geno"),
    "keynorm": ("keyed\nsummary norm", "geno"),
    "projected_null": ("projected\n[NULL] token", "geno"),
    "drug_encoder": ("drug-tower\ntransformer", "drug"),
    "drug_fields": ("full drug\nfield set", "drug"),
    "drug_width": ("drug tower\nat d_model", "drug"),
}


# ---- checkpoints -------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def checkpoint(run, tag=TAG):
    """`{"config", "state_dict", ...}` for one run, on the CPU. Memoised."""
    import torch
    p = WEIGHTS / run / tag / "best.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


#: tensors in a state_dict that are registered buffers, not parameters. Counting
#: `state_dict` naively over-counts: the proximity table alone is 11x19x3139.
_BUFFER_SUFFIX = ("running_mean", "running_var", "num_batches_tracked")
_BUFFER_KEYS = ("geno.prox", "geno.kept", "U", "cat", "cont", "tok_mask",
                "ctx_cat", "ctx_cont", "locus_feat", "target_mask")


def _is_buffer(key):
    return key in _BUFFER_KEYS or key.endswith(_BUFFER_SUFFIX)


def n_params(run):
    """Trainable parameter count, summed over the state_dict with the
    registered buffers excluded. Reproduces the run's recorded `n_params`."""
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    return int(sum(v.numel() for k, v in ck["state_dict"].items()
                   if not _is_buffer(k)))


def token_width(run):
    """The real genotype-token width: the input projection's in-features."""
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    return int(ck["state_dict"]["geno.tok_proj.weight"].shape[1])


def n_distance_channels(run):
    """How many proximity channels the token actually carried, from the shape
    of the `geno.prox` lookup table (0 under `--no-distance`)."""
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    prox = ck["state_dict"].get("geno.prox")
    return 0 if prox is None else int(prox.shape[0])


def drug_tower_width(run):
    """`d_tower`, the width the drug tokens live at: `drug_tower.out` reads it
    and writes `d_model`."""
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    w = ck["state_dict"].get("drug_tower.out.weight")
    return np.nan if w is None else int(w.shape[1])


def d_model(run):
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    return int(ck["state_dict"]["geno.tok_proj.weight"].shape[0])


def n_drug_fields(run):
    """How many annotation fields a drug's gene token is built from: the
    categorical embeddings plus the continuous projection's in-features."""
    ck = checkpoint(run)
    if ck is None:
        return np.nan
    sd = ck["state_dict"]
    n_cat = len({k.split(".")[2] for k in sd if k.startswith("drug_tower.cat_emb.")})
    cont = sd.get("drug_tower.cont_proj.weight")
    return int(n_cat + (0 if cont is None else cont.shape[1]))


def mechanisms(run):
    """{mechanism key: True if the run keeps it}. Read from the state_dict,
    except the [NULL] construction, which is parameter-neutral and so can only
    come from the config (`--null-token codebook` re-uses the same tensors)."""
    ck = checkpoint(run)
    if ck is None:
        return {k: np.nan for k in MECHANISMS}
    sd, cfg = ck["state_dict"], ck["config"]
    base = checkpoint(BASE)
    full_fields = n_drug_fields(BASE) if base is not None else n_drug_fields(run)
    return {
        "distance": n_distance_channels(run) > 0,
        "adapter": "geno.film_scale" in sd,
        "keynorm": any(k.startswith("geno.summ_norm.") for k in sd),
        # the config stops recording `null_token` on the oldest runs; the flag's
        # default is "projected", which is what those runs were trained with.
        "projected_null": (cfg.get("null_token") or "projected") == "projected",
        "drug_encoder": any(k.startswith("drug_tower.encoder.") for k in sd),
        "drug_fields": n_drug_fields(run) == full_fields,
        "drug_width": drug_tower_width(run) == d_model(run),
    }


def repr_name(run):
    ck = checkpoint(run)
    if ck is None:
        return ""
    return (ck["config"].get("drug_repr") or {}).get("repr", "")


# ---- accuracy, from the JSON and nothing else --------------------------------
@functools.lru_cache(maxsize=None)
def load(run, tag=TAG, model="drugfusion"):
    """The run's results JSON, or None. Accuracy only -- never structure."""
    p = RESULTS / model / run / f"{tag}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


@functools.lru_cache(maxsize=None)
def feasible():
    """{drug: is a (drug, lineage) test cell feasible}. LEVOFLOXACIN is False
    in lineage 2 (24 resistant isolates): it trains and is never scored."""
    s = pd.read_csv(RESULTS / "splits" / "summary.csv")
    s = s[s.heldout_lineage == LINEAGE]
    return {r.drug: bool(r.feasible) for r in s.itertuples()}


def infeasible_drugs():
    return sorted(d for d, ok in feasible().items() if not ok)


def fold_cells(run, tag=TAG):
    """{(fold, drug): AUC} over the scorable drugs -- the repo's pairing unit."""
    r = load(run, tag)
    if r is None:
        return None
    ok = feasible()
    out = {}
    for f in r.get("cv_folds", []):
        for d, m in (f.get("per_drug") or {}).items():
            if ok.get(d, True):
                out[(f["fold"], d)] = m.get("auc", np.nan)
    return out or None


def fold_hashes(run, tag=TAG):
    """`val_ids_sha1` per fold -- two runs are only paired if these match."""
    r = load(run, tag)
    return [] if r is None else [f.get("val_ids_sha1") for f in r.get("cv_folds", [])]


def macro_fold_sd(run, tag=TAG):
    """sd over the 5 folds of the fold macro AUC, ddof=1. The JSON records the
    same quantity at ddof=0; every error bar in this repo is ddof=1."""
    r = load(run, tag)
    if r is None:
        return np.nan
    v = [f.get("macro_auc") for f in r.get("cv_folds", [])]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan


def _hodges_lehmann(d):
    """Median of the Walsh averages -- the estimate that goes with a signed-rank
    test, as `make_results.py` computes it."""
    d = np.asarray(d, float)
    walsh = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    return float(np.median(sorted(walsh)))


def paired(run, base=BASE, tag=TAG):
    """Paired-cell comparison of one run against `base`.

    Returns a dict with the mean delta over the shared (fold, drug) cells, the
    Hodges-Lehmann estimate, the exact two-sided Wilcoxon p, how many cells the
    run wins, and the fold sd of the per-fold mean delta -- a spread over the
    five folds, so it never mixes with a TEST bootstrap.
    """
    from scipy.stats import wilcoxon
    A, B = fold_cells(base, tag), fold_cells(run, tag)
    nan = dict(n_cells=0, delta=np.nan, hl=np.nan, p=np.nan, wins=np.nan,
               delta_fold_sd=np.nan, folds_paired=False)
    if not A or not B:
        return nan
    keys = sorted(set(A) & set(B))
    if len(keys) < 6:
        return nan
    xa = np.array([A[k] for k in keys], float)
    xb = np.array([B[k] for k in keys], float)
    d = xb - xa
    try:
        p = float(wilcoxon(xb, xa, alternative="two-sided", method="exact",
                           zero_method="wilcox").pvalue)
    except ValueError:
        # exact is refused when zeros survive into a tie-heavy sample
        p = float(wilcoxon(xb, xa, alternative="two-sided",
                           zero_method="wilcox").pvalue)
    per_fold = pd.Series(d, index=[k[0] for k in keys]).groupby(level=0).mean()
    ha, hb = fold_hashes(base, tag), fold_hashes(run, tag)
    return dict(n_cells=len(keys), delta=float(d.mean()),
                hl=_hodges_lehmann(d), p=p, wins=int((d > 0).sum()),
                delta_fold_sd=(float(per_fold.std(ddof=1)) if len(per_fold) > 1
                               else np.nan),
                folds_paired=bool(ha) and ha == hb)


#: Holm step-down adjusted p-values, order preserved. Shared with every other
#: read-out: common/multiplicity.py also carries Hochberg, BH, BY, Bonferroni
#: and unadjusted, should this table ever want to show them side by side.
_holm = mc.holm


#: run-to-run drift of an identical configuration, documented in AGENTS.md
#: (LF PZA CV 0.9109 vs 0.9124 on identical token caches).
DRIFT = 0.002


@functools.lru_cache(maxsize=None)
def table(base=BASE):
    """One row per run: structure from the checkpoint, accuracy from the JSON.

    Columns
    -------
    `width`, `n_params`, `d_params`, `n_dist`, `d_tower`, `n_fields`, `repr`
        checkpoint-derived structure, plus one boolean column per mechanism.
    `cv_macro`, `cv_fold_sd`, `test_macro`
        the run's own macro numbers. **`cv_macro` includes LEVOFLOXACIN.**
    `delta`, `hl`, `p`, `p_holm`, `p_holm_family`, `wins`, `n_cells`,
    `delta_fold_sd`
        the paired comparison against `base` over the 50 scorable cells,
        LEVOFLOXACIN **excluded**. `p_holm` corrects over every variant drawn;
        `p_holm_family` corrects within the Z or X sub-family only, which is
        what `make_results.py` reports.
    `json_width`, `json_params`
        what the JSON claims, kept so the figure can show the disagreement.
    """
    base_p = n_params(base)
    rows = []
    for run, label in RUNS.items():
        r = load(run) or {}
        pr = paired(run, base) if run != base else dict(
            n_cells=len(fold_cells(run) or {}), delta=0.0, hl=0.0, p=np.nan,
            wins=np.nan, delta_fold_sd=np.nan, folds_paired=True)
        row = dict(run=run, label=label, family=FAMILY.get(run, "base"),
                   width=token_width(run), n_params=n_params(run),
                   d_params=n_params(run) - base_p,
                   n_dist=n_distance_channels(run),
                   d_tower=drug_tower_width(run), n_fields=n_drug_fields(run),
                   repr=repr_name(run),
                   cv_macro=r.get("cv_auc_mean", np.nan),
                   cv_fold_sd=macro_fold_sd(run),
                   test_macro=r.get("test_macro_auc", np.nan),
                   json_width=r.get("token_width", np.nan),
                   json_params=r.get("n_params", np.nan),
                   **mechanisms(run), **pr)
        rows.append(row)
    T = pd.DataFrame(rows).set_index("run")
    T["p_holm"] = np.nan
    v = T.index != base
    T.loc[v, "p_holm"] = _holm(T.loc[v, "p"].values)
    T["p_holm_family"] = np.nan
    for fam in ("Z", "X"):
        m = T.family == fam
        T.loc[m, "p_holm_family"] = _holm(T.loc[m, "p"].values)
    return T


def audit(base=BASE):
    """Every place the checkpoint and the JSON disagree about structure, and
    every run whose folds do not pair with the baseline's."""
    T = table(base)
    out = []
    for run, r in T.iterrows():
        if np.isfinite(r.json_width) and int(r.json_width) != int(r.width):
            out.append(f"{run}: JSON token_width {int(r.json_width)}, "
                       f"checkpoint {int(r.width)}")
        if np.isfinite(r.json_params) and int(r.json_params) != int(r.n_params):
            out.append(f"{run}: JSON n_params {int(r.json_params):,}, "
                       f"checkpoint {int(r.n_params):,}")
        if run != base and not r.folds_paired:
            out.append(f"{run}: val_ids_sha1 differs from {base} -- cells not paired")
    return out


def main():
    """Print the table and the audit. Cheap enough for a login node."""
    T = table()
    cols = ["label", "width", "n_params", "d_params", *MECHANISMS,
            "cv_macro", "cv_fold_sd", "test_macro", "n_cells", "delta", "hl",
            "delta_fold_sd", "p", "p_holm", "p_holm_family", "wins"]
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(T[cols].to_string())
    print("\ninfeasible, never scored:", ", ".join(infeasible_drugs()))
    print("audit:")
    for line in audit() or ["  (checkpoint and JSON agree everywhere)"]:
        print(" ", line)


if __name__ == "__main__":
    main()
