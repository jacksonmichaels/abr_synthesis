"""Load the drug-latent-read runs and pair them.

Kept out of the notebook so the statistics are testable and the notebook stays a
read-out. Significance follows the repo's rule: exact paired Wilcoxon over
(drug, fold) cells, Hodges-Lehmann estimate with a distribution-free CI, Holm
across the family. LEVOFLOXACIN has no feasible test cell in lineage 2 and is
left out of every paired comparison, as in the DrugFusion read-outs.

Self-contained on purpose: the Wilcoxon is the same few functions as
experiments/abstract_models/readout.py, copied so this folder can be read,
re-run or thrown away as one unit. The multiple-comparison adjustment is the
exception and is shared (`common.multiplicity`): the family is a property of
the table, so there is one implementation of it for the whole repo.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
#: the model every arm here is read against: DrugFusion A3, no distance channels
CANONICAL = ROOT / "outputs" / "results" / "drugfusion" / "df_Z_NODIST_L2" / "MULTIDRUG.json"
UNTESTED = ("LEVOFLOXACIN",)

#: run folder -> (tower, locus set, arm label, what it is). The order is the
#: order of every table and figure.
RUNS = {
    "lf_nofuse_A3_L2": ("LocusFusion", "19", "A3, no stage 2",
                        "canonical A3 with the across-locus stage removed"),
    "lf_A6_L2": ("LocusFusion", "19", "A6",
                 "drug-latent read, 8 latents, 1 mixing layer"),
    "gf19r_A2_L2": ("GenomeFusion", "19r", "A2", "drug vector as the readout query"),
    "gf19r_A3_L2": ("GenomeFusion", "19r", "A3", "FiLM, stage 2 re-run per drug"),
    "gf19r_A6_L2": ("GenomeFusion", "19r", "A6", "drug-latent read"),
    "gf_genome_A2_L2": ("GenomeFusion", "genome", "A2", "fold 0 only"),
    "gf_genome_A6_L2": ("GenomeFusion", "genome", "A6", "fold 0 only"),
}

RUN_COLUMNS = ("run", "tower", "locus_set", "arm", "n_loci", "n_params", "folds", "complete",
               "cv_auc", "cv_std", "test_auc", "epochs", "epoch_s", "hours", "slurm_job",
               "path")


def _row(name, path):
    j = json.loads(Path(path).read_text())
    tower, locus_set, arm, _ = RUNS.get(name, ("LocusFusion", "19", j.get("arm"), ""))
    folds = j.get("cv_folds", [])
    n_ep = sum(len(f["history"]["val_auc"]) for f in folds)
    secs = j.get("seconds") or 0.0
    return {"run": name, "tower": tower, "locus_set": locus_set, "arm": arm,
            "n_loci": j.get("n_loci", 19), "n_params": j.get("n_params"),
            "folds": len(folds), "complete": j.get("complete", True),
            "cv_auc": j.get("cv_auc_mean"), "cv_std": j.get("cv_auc_std"),
            "test_auc": j.get("test_macro_auc"), "epochs": n_ep,
            # wall-clock per epoch, validation pass included; the run total over
            # every epoch trained, so it is comparable across the two runners
            "epoch_s": secs / n_ep if n_ep else float("nan"),
            "hours": secs / 3600, "slurm_job": j.get("slurm_job"), "path": str(path)}


def load_runs(results_dir=RESULTS, with_canonical=True):
    """One row per finished run, the canonical model first."""
    rows = []
    if with_canonical and CANONICAL.exists():
        r = _row("canonical", CANONICAL)
        r.update(tower="LocusFusion", locus_set="19", arm="A3 (canonical)")
        rows.append(r)
    # a canary is a does-it-run check (one fold, a few epochs), never a result
    found = {p.parent.name: p for p in Path(results_dir).glob("*/MULTIDRUG.json")
             if not p.parent.name.startswith("canary_")}
    for name in [*RUNS, *sorted(set(found) - set(RUNS))]:
        if name in found:
            try:
                rows.append(_row(name, found[name]))
            except (json.JSONDecodeError, KeyError):
                continue
    return pd.DataFrame(rows, columns=list(RUN_COLUMNS))


def cells(path):
    """(drug, fold) -> validation AUC and the co-resistance control AUC."""
    j = json.loads(Path(path).read_text())
    out = []
    for f in j.get("cv_folds", []):
        for drug, m in f["per_drug"].items():
            c = m.get("control", {})
            out.append({"drug": drug, "fold": f["fold"], "auc": m.get("auc"),
                        "control_auc": c.get("auc"),
                        "val_ids_sha1": f.get("val_ids_sha1")})
    return pd.DataFrame(out, columns=["drug", "fold", "auc", "control_auc", "val_ids_sha1"])


def paired(path_a, path_b, drop=UNTESTED):
    """Cells of two runs, inner-joined on (drug, fold).

    Refuses to pair folds whose validation sets differ: `val_ids_sha1` is
    recorded per fold so a comparison cannot silently straddle two cohorts. The
    two towers read different token stores, so this is the check that decides
    whether a LocusFusion-tower run and a GenomeFusion-tower run may be paired.
    """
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


#: (run, reference run): each arm against the model it is a change to
COMPARISONS = (
    ("lf_nofuse_A3_L2", "canonical"),
    ("lf_A6_L2", "canonical"),
    ("lf_A6_L2", "lf_nofuse_A3_L2"),
    ("gf19r_A3_L2", "canonical"),
    ("gf19r_A6_L2", "gf19r_A3_L2"),
    ("gf19r_A6_L2", "gf19r_A2_L2"),
    ("gf_genome_A6_L2", "gf_genome_A2_L2"),
)

COMPARE_COLUMNS = ("run", "reference", "n", "mean_run", "mean_ref", "delta", "hl", "lo", "hi",
                   "wins", "p", "p_holm", "note")


def compare_table(runs, comparisons=COMPARISONS, methods=(mc.DEFAULT,)):
    """One row per comparison whose two runs have both finished.

    `p_holm` is always present and is what the notebook reports. `methods` adds
    one `p_<method>` column per extra adjustment from `common.multiplicity`
    (`methods=mc.METHODS` for all six). The family is the rows of this table: a
    comparison that could not be paired carries a NaN p and does not count
    toward it.
    """
    path = dict(zip(runs.run, runs.path))
    rows = []
    for a, b in comparisons:
        if a not in path or b not in path:
            continue
        try:
            m = paired(path[a], path[b])
        except ValueError as e:
            rows.append({"run": a, "reference": b, "n": 0, "note": str(e)})
            continue
        d = (m.auc_a - m.auc_b).to_numpy()
        w = wilcoxon_hl(d)
        rows.append({"run": a, "reference": b, "n": w["n"],
                     "mean_run": float(m.auc_a.mean()), "mean_ref": float(m.auc_b.mean()),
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
    g = m.groupby("drug").d.agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"mean": "delta", "std": "sd", "count": "folds"})


# ---- the cost model the experiment is about -----------------------------------
def attention_pairs(n_loci, n_drugs=11, n_latents=8):
    """Query-key pairs per isolate and per attention layer, after stage 1.

    A2  one across-locus pass, then one readout query per drug
    A3  the across-locus pass re-run for every drug, then its readout query
    A6  n_latents queries per drug over the loci, then those latents among
        themselves
    `n_loci` counts the slots stage 2 sees: the active loci plus the reference
    token on the GenomeFusion tower, the fixed 19 on the LocusFusion tower.
    """
    L = np.asarray(n_loci, float)
    return {"A2": L ** 2 + n_drugs * L,
            "A3": n_drugs * (L ** 2 + L),
            "A6": n_drugs * (n_latents * L + n_latents ** 2)}
