"""Read-out statistics for experiments/drug_arbitrary.

Kept out of the notebook so the numbers are testable. The gate is the one the
README fixed before running:

  * the arm is `da_dist_only_L2`, whose ONLY drug input is the genotype token's
    binding-site proximity channel (`--prox-mode single` with all three drug
    blocks ablated, so `u_d` is constant);
  * it is judged against its own SHUFFLED distance table (`da_dist_shuf_L2`)
    and against the drug-blind floor (`da_blind_floor_L2`), by exact paired
    Wilcoxon over the 50 scorable (fold, drug) cells -- LEVOFLOXACIN excluded,
    Hodges-Lehmann CI, Holm across this family, |HL| under ~0.002 a tie;
  * never-trained drugs are NOT the criterion here, and the README says why:
    on today's drug set a distance-only input gives three of the six their
    trained classmate's row bit-identically and the other three no distance at
    all, so every one of them is pinned to a gate reference with difference
    exactly zero. `heldout_table` reads the 17-drug runs if they exist and
    checks that equality rather than scoring it as a result.

Two kinds of uncertainty, never mixed: CV = sd across the five folds (ddof=1,
the repo's error-bar estimator); TEST = a bootstrap over lineage-2 isolates,
reusing `experiments/drug_generalisation/readout.DrugBootstrap` through its
`loader` hook rather than resampling again here.

Traps this module handles explicitly:
  * under distance alone LEVOFLOXACIN and MOXIFLOXACIN are ONE score (they
    share the fluoroquinolone QRDR row), so `score_groups` is reported, not
    assumed, and at `tol=1e-6` -- an exact-equality grouping splits a
    drug-blind run's identical columns on a 2.1e-7 float artefact;
  * `test_macro_auc` in the JSON is an ELEVEN-drug macro including
    LEVOFLOXACIN; every TEST number here is recomputed over the ten testable
    trained drugs;
  * `drug_input_table` is the integrity check that has to be read FIRST: a run
    whose `conditioned_by` is empty is a drug-blind floor whatever it is named,
    and `--prox-mode per_drug` with distance channels is exactly that.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import multiplicity as mc                                    # noqa: E402


def _sibling(folder, name="readout"):
    """Another experiment folder's read-out, loaded by PATH under its own
    module name. `import readout` would pick up whichever `readout.py` sits
    first on sys.path -- which, running this file as a script, is this one."""
    p = ROOT / "experiments" / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"experiments.{folder}.{name}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


#: the paired-bootstrap machinery and the Wilcoxon are reused, not re-written
dg = _sibling("drug_generalisation")

RESULTS = HERE / "results"
SHARED = ROOT / "outputs" / "results" / "drugfusion"
#: runs that live in outputs/, not in this folder -- read by name, never copied
SHARED_RUNS = ("df_A3_1dist_L2", "df_Z_LEAN_L2")
#: the 17-drug floor already exists in the other experiment folder
FOREIGN = {"dg_blind_L2": ROOT / "experiments" / "drug_generalisation" / "results"}

ARM = "da_dist_only_L2"
SHUFFLED = "da_dist_shuf_L2"
FLOOR = "da_blind_floor_L2"
UNTESTED = ("LEVOFLOXACIN",)
ELEVEN = ("ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN",
          "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN",
          "ETHIONAMIDE")
N_BOOT = 2000
#: |HL| below this is run-to-run drift (AGENTS.md), not a difference
DRIFT = 0.002
#: identical score columns: 0.0 splits a drug-blind run on float noise
GROUP_TOL = 1e-6

#: run -> (label, flags beyond the common set, role). Order = every table.
#: "arm" is judged; "reference" runs are what it is judged against or compared
#: to and get no verdict of their own.
RUNS = {
    ARM:        ("distance only", "--prox-mode single", "arm"),
    SHUFFLED:   ("distance only, rows shuffled",
                 "--prox-mode single --shuffle-distance 0", "reference"),
    FLOOR:      ("drug-blind floor", "--no-distance", "reference"),
    "df_A3_1dist_L2": ("single distance + full drug vector", "(shared run)", "reference"),
    "df_Z_LEAN_L2":   ("no distance + full drug vector", "(shared run, canonical)",
                       "reference"),
}
#: the 17-drug verification runs, read only if they exist (README section 4)
HELDOUT_RUNS = {
    "da_dist_only_17_L2": ("distance only, 17 drugs",
                           "--extra-drugs --extra-drug-sites --prox-mode single"),
    "da_dist_shuf_17_L2": ("distance only, 17 drugs, rows shuffled",
                           "--extra-drugs --extra-drug-sites --prox-mode single "
                           "--shuffle-distance 0"),
}
#: the never-trained drug -> the trained drug whose distance row it reads
#: bit-identically under --extra-drug-sites (models/drugfusion/extra_drugs.py)
SAME_ROW_AS = {"OFLOXACIN": "LEVOFLOXACIN", "RIFABUTIN": "RIFAMPICIN",
               "PROTHIONAMIDE": "ETHIONAMIDE"}
#: never-trained drugs with no target inside the 19 loci, hence no distance
NO_SITE = ("PARA-AMINOSALICYLIC_ACID", "CYCLOSERINE", "AMOXICILLIN")

short = dg.short


# ---------------------------------------------------------------- paths

def run_path(name):
    base = SHARED if name in SHARED_RUNS else FOREIGN.get(name, RESULTS)
    return Path(base) / name / "MULTIDRUG.json"


def _json(name):
    return json.loads(run_path(name).read_text())


def pred_path(name):
    return run_path(name).with_name("MULTIDRUG_test_predictions.csv")


_PRED = {}


def preds(name):
    if name not in _PRED:
        _PRED[name] = pd.read_csv(pred_path(name)).set_index("New_ID")
    return _PRED[name]


def all_runs():
    """RUNS plus whichever 17-drug verification runs are on disk."""
    out = dict(RUNS)
    for name, (label, flags) in HELDOUT_RUNS.items():
        if run_path(name).exists():
            out[name] = (label, flags, "verification")
    return out


# ---------------------------------------------------------------- completion

def load_runs(queue=None):
    """One row per EXPECTED run, finished or not. `queue` is an optional
    {job name: state} from squeue, shown for runs with no JSON yet."""
    rows = []
    for name, (label, flags, role) in all_runs().items():
        p = run_path(name)
        row = {"run": name, "label": label, "role": role, "flags": flags,
               "state": "not finished", "folds": 0, "n_trained": np.nan,
               "cv_trained": np.nan, "cv_sd": np.nan, "token_width": np.nan,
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
            # macro over the ORIGINAL eleven in every run, LEVOFLOXACIN
            # included, as the runner's own trained-drug macro does
            m = [float(np.nanmean([f["per_drug"][d]["auc"] for d in ELEVEN]))
                 for f in folds]
            row.update(state="finished" if len(folds) == 5 else f"partial ({len(folds)} folds)",
                       folds=len(folds), n_trained=len(j["trained_drugs"]),
                       cv_trained=float(np.mean(m)) if m else np.nan,
                       cv_sd=float(np.std(m, ddof=1)) if len(m) > 1 else np.nan,
                       token_width=j.get("token_width"), n_params=j.get("n_params"),
                       hours=(j.get("seconds") or 0) / 3600,
                       slurm_job=j.get("slurm_job"), predictions=pred_path(name).exists())
        rows.append(row)
    return pd.DataFrame(rows)


def finished(runs, roles=("arm", "reference", "verification")):
    r = runs[(runs.state == "finished") & runs.predictions & runs.role.isin(roles)]
    return list(r.run)


# ---------------------------------------------------------------- integrity

def drug_input_table(runs):
    """What each run's drug input ACTUALLY was, from the JSON's `drug_input`
    block (written off the trained model, not off the command line).

    Read this first. `conditioned_by == []` is a drug-blind floor whatever the
    run is called, and that is the specific way a distance-only arm fails
    silently: with `--prox-mode per_drug` every drug's channel sits in every
    token, so the token does not depend on which drug is asked about. Runs from
    before 2026-11-20 have no `drug_input` block and report `legacy`.
    """
    rows = []
    for name in finished(runs):
        j = _json(name)
        di = j.get("drug_input")
        dist = (j.get("distance") or {})
        if di is None:
            rows.append({"run": name, "drug_input": "legacy (pre-2026-11-20 JSON)",
                         "prox_mode": dist.get("prox_mode"),
                         "token_width": j.get("token_width"),
                         "note": "token_width and channels are misreported in this file"})
            continue
        tab = di.get("distance_table") or {}
        rows.append({"run": name,
                     "drug_input": ", ".join(di["conditioned_by"]) or "NOTHING (drug-blind)",
                     "blocks_live": " ".join(di["blocks_live"]) or "-",
                     "prox_mode": di.get("prox_mode"),
                     "distance_is_a_drug_input": di.get("distance_is_a_drug_input"),
                     "token_width": j.get("token_width"),
                     "n_distinct_rows": tab.get("n_distinct_rows"),
                     "shuffle_seed": tab.get("shuffle_seed"),
                     "extra_drug_sites": tab.get("extra_drug_sites"),
                     "no_distance_drugs": " ".join(short(d) for d in
                                                   (tab.get("no_distance_drugs") or [])),
                     "note": ""})
    return pd.DataFrame(rows)


def score_groups(name, tol=GROUP_TOL):
    """Sets of drugs whose TEST score columns agree to `tol` -- i.e. drugs the
    model cannot tell apart. Read from the predictions, not assumed."""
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


def group_table(runs):
    """Score groups per run: which drugs share one logit column, and how far
    apart the columns within a group actually are."""
    rows = []
    for name in finished(runs):
        P = preds(name)
        gs = score_groups(name)
        for g in gs:
            spread = max(float(np.max(np.abs(P["P_S_" + d].values - P["P_S_" + g[0]].values)))
                         for d in g)
            rows.append({"run": name, "group": " ".join(short(d) for d in g),
                         "n_drugs": len(g), "max_abs_diff": spread})
        if not gs:
            rows.append({"run": name, "group": "(every drug has its own column)",
                         "n_drugs": 1, "max_abs_diff": np.nan})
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
    whose validation sets differ, so a pairing is never silently wrong."""
    both = set(_json(a)["trained_drugs"]) & set(_json(b)["trained_drugs"])
    m = cells(a).merge(cells(b), on=["drug", "fold"], suffixes=("_a", "_b"))
    if (m.val_ids_sha1_a != m.val_ids_sha1_b).any():
        raise ValueError(f"{a} vs {b}: validation sets differ")
    m = m[m.drug.isin(both) & ~m.drug.isin(drop)]
    return m.dropna(subset=["auc_a", "auc_b"])


wilcoxon_hl = dg.wilcoxon_hl


def _comparison(a, b, label):
    try:
        m = paired(a, b)
    except ValueError as e:
        return {"comparison": label, "a": a, "b": b, "n": 0, "note": str(e)}
    d = (m.auc_a - m.auc_b).values
    s = wilcoxon_hl(d)
    return {"comparison": label, "a": a, "b": b, "n": s["n"],
            "mean_a": m.auc_a.mean(), "mean_b": m.auc_b.mean(), "delta": d.mean(),
            "hl": s["hl"], "lo": s["lo"], "hi": s["hi"], "p": s["p"],
            "wins": int((d > 0).sum()), "note": ""}


#: the comparisons the README fixed, in the order they are read
COMPARISONS = [
    (ARM, SHUFFLED, "arm vs its own shuffled distance rows"),
    (ARM, FLOOR, "arm vs the drug-blind floor"),
    (SHUFFLED, FLOOR, "shuffled vs the drug-blind floor"),
    (ARM, "df_A3_1dist_L2", "arm vs single distance + the full drug vector"),
    (ARM, "df_Z_LEAN_L2", "arm vs the canonical model"),
]


def gate_table(runs, comparisons=None):
    """The fixed comparisons, exact paired Wilcoxon over the scorable
    (fold, drug) cells, Holm across the family."""
    done = set(finished(runs))
    rows = [_comparison(a, b, label) for a, b, label in (comparisons or COMPARISONS)
            if a in done and b in done]
    out = pd.DataFrame(rows)
    if len(out) and "p" in out:
        ok = out.p.notna()
        out.loc[ok, "p_holm"] = mc.adjust(out.loc[ok, "p"].values, "holm")
    return out


def verdict(gate):
    """The README's gate, applied: the arm must beat BOTH its shuffled control
    and the drug-blind floor, with |HL| outside the ~0.002 drift band and
    Holm-adjusted p < 0.05. Returns one row per required comparison plus the
    overall call, and says which reading a tie supports."""
    need = {"arm vs its own shuffled distance rows": "distance is read as GEOMETRY",
            "arm vs the drug-blind floor": "the distance channel is read at all"}
    rows = []
    for label, claim in need.items():
        g = (gate[gate.comparison == label] if "comparison" in getattr(gate, "columns", [])
             else gate)
        if not len(g) or "p" not in g or not np.isfinite(g.p.iloc[0]):
            rows.append({"comparison": label, "claim": claim, "verdict": "not available"})
            continue
        r = g.iloc[0]
        p = r.get("p_holm", np.nan)
        beats = bool(r.hl > DRIFT and np.isfinite(p) and p < 0.05)
        ties = bool(abs(r.hl) <= DRIFT)
        rows.append({"comparison": label, "claim": claim, "hl": r.hl, "p_holm": p,
                     "verdict": "supported" if beats else ("tie" if ties else "not supported")})
    out = pd.DataFrame(rows)
    if not len(out) or (out.verdict == "not available").any():
        return out, "no call: a run the gate needs has not finished"
    if bool((out.verdict == "supported").all()):
        call = ("distance is read as geometry: the architecture is sound and the blocker "
                "is structure coverage")
    elif out.loc[out.comparison.str.contains("floor"), "verdict"].eq("supported").all():
        call = ("the distance channel is read, but not as geometry -- it is an identifier "
                "like every other drug feature, so 'arbitrary drug input' is not "
                "reachable from this representation")
    else:
        call = ("the distance channel is not read at all: the arm does not even beat the "
                "drug-blind floor, so it says nothing about geometry either way")
    return out, call


def cv_table(runs):
    """Per-drug CV AUC with the fold sd (ddof=1), per run."""
    rows = []
    for name in finished(runs):
        j = _json(name)
        for d in ELEVEN:
            a = [f["per_drug"][d]["auc"] for f in j["cv_folds"]]
            a = np.asarray([x for x in a if x == x], float)
            rows.append({"run": name, "drug": short(d), "cv": a.mean() if len(a) else np.nan,
                         "sd": float(np.std(a, ddof=1)) if len(a) > 1 else np.nan,
                         "folds": len(a)})
    return pd.DataFrame(rows)


def test_table(runs, n_boot=1000, seed=0):
    """Macro TEST AUC over the ten testable TRAINED drugs (the eleven minus
    LEVOFLOXACIN), bootstrap over lineage-2 isolates, and the paired difference
    to the FLOOR on the same resampled isolates. Recomputed from the
    predictions: the JSON's `test_macro_auc` is an eleven-drug macro."""
    done = finished(runs)
    if FLOOR not in done:
        return pd.DataFrame()
    drugs = [d for d in ELEVEN if d not in UNTESTED]
    ids = list(preds(FLOOR).index)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    label = {k: v[0] for k, v in all_runs().items()}

    def macro(name):
        P = preds(name).loc[ids]
        pt, bt = [], []
        for d in drugs:
            y, p = P["y_" + d].values, P["P_S_" + d].values
            keep = np.isin(y, (0.0, 1.0))
            pt.append(float(dg._rank_auc(y[keep].astype(int), p[keep])))
            yb, pb = y[idx], p[idx]
            a = np.full(n_boot, np.nan)
            for b in range(n_boot):
                k = np.isin(yb[b], (0.0, 1.0))
                a[b] = dg._rank_auc(yb[b][k].astype(int), pb[b][k])
            bt.append(a)
        return float(np.mean(pt)), np.nanmean(np.vstack(bt), axis=0)

    base = macro(FLOOR)
    rows = []
    for name in done:
        m = base if name == FLOOR else macro(name)
        lo, hi = dg._ci(m[1])
        d, dl, dh = (0.0, np.nan, np.nan) if name == FLOOR else dg._diff(m, base)
        rows.append({"run": name, "label": label.get(name, name), "test_trained": m[0],
                     "lo": lo, "hi": hi, "vs_floor": d, "vs_floor_lo": dl,
                     "vs_floor_hi": dh})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- never trained

def bootstrap(drug, label_run, n_boot=N_BOOT, seed=0):
    """`drug_generalisation`'s DrugBootstrap over THIS folder's runs: one set of
    resampled isolates, so every column scored through it is paired."""
    P = preds(label_run)
    y = P["y_" + drug]
    keep = y.isin([0.0, 1.0])
    return dg.DrugBootstrap(drug, list(P.index[keep]), y[keep].values,
                            n_boot, seed, loader=preds)


def heldout_table(runs, n_boot=N_BOOT, seed=0):
    """The 17-drug verification, if those runs exist. NOT a gate -- the README
    explains that each never-trained drug is pinned to a reference with
    difference exactly zero, so this table's job is to confirm the equality.

    `d_substitute` is own-vector AUC minus the AUC of the drug whose distance
    row this drug reads bit-identically; `predicted` is 0.0 for the three with
    a site and the column is only there to catch a wiring bug.
    """
    done = [r for r in finished(runs, roles=("verification",))]
    rows = []
    for name in done:
        j = _json(name)
        trained = set(j["trained_drugs"])
        groups = score_groups(name)
        same = {d: " ".join(short(x) for x in g if x != d) for g in groups for d in g}
        for drug in [d for d in j["drugs"] if d not in trained]:
            B = bootstrap(drug, name, n_boot, seed)
            own = B.score(name, drug)
            lo, hi = dg._ci(own[1])
            row = {"run": name, "drug": short(drug), "n": len(B.y),
                   "n_R": int((B.y == 0).sum()), "own": own[0], "own_lo": lo, "own_hi": hi,
                   "same_scores_as": same.get(drug, ""),
                   "reads_row_of": short(SAME_ROW_AS.get(drug, "")) or
                                  ("(no site in the 19 loci)" if drug in NO_SITE else ""),
                   "predicted_d": 0.0 if drug in SAME_ROW_AS else np.nan}
            if drug in SAME_ROW_AS:
                d, dl, dh = dg._diff(own, B.score(name, SAME_ROW_AS[drug]))
                row.update(d_substitute=d, d_substitute_lo=dl, d_substitute_hi=dh,
                           exact_match=bool(abs(d) == 0.0))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    runs = load_runs()
    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("== completion ==\n", runs.to_string(index=False), "\n")
    if not finished(runs):
        print("nothing finished yet")
        return
    print("== what the drug input actually was ==\n",
          drug_input_table(runs).to_string(index=False), "\n")
    print("== score groups ==\n", group_table(runs).to_string(index=False), "\n")
    gate = gate_table(runs)
    print("== trained-drug comparisons ==\n", gate.to_string(index=False), "\n")
    v, call = verdict(gate)
    print("== the gate ==\n", v.to_string(index=False), "\n", call, "\n")
    print("== TEST, ten trained drugs ==\n", test_table(runs).to_string(index=False), "\n")
    ht = heldout_table(runs)
    if len(ht):
        print("== 17-drug verification ==\n", ht.to_string(index=False))


if __name__ == "__main__":
    main()
