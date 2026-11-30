"""Collect admitted runs into the frozen paper scores.

    python paper/build.py            # from the slim root, as a CPU job (bootstrap + hashing)

Writes, next to this file:
    scores_long.csv    one row per (run, drug, split, metric)
    MANIFEST.csv       one row per admitted run
    build_report.txt   admitted / REJECTED runs, gate details, sanity reconciliation

Nothing outside paper/ is written. See README.md for the scoring rule and the gate.
"""
import datetime as dt
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # slim/
PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

RES = ROOT / "outputs" / "results"
LOGS = ROOT / "outputs" / "logs"
SPLITS = RES / "splits"
EXP = ROOT / "experiments"

DROPPED = {"LEVOFLOXACIN"}       # dropped everywhere (user decision 2026-11-30)
N_FOLDS = 5
N_BOOT = 2000
BOOT_SEED = 0
GIT_FALLBACK = "pre-526cb89"     # no runner records its commit yet
LOG_BAD = re.compile(r"FAILED|Traceback|CANCELLED", re.I)
PROTOCOL = {"epochs": 300, "patience": 30, "min_epochs": 50}

# --------------------------------------------------------------------------
# Candidate runs. `expect` = JSON flags that must hold in every source JSON
# (dotted keys reach into dicts); `{h}` is the holdout number.
# --------------------------------------------------------------------------
LF_FLAGS = {"arch": "locusfusion_v4", "drop_synonymous": True, "keep_residue": True,
            "split_file": "outputs/results/splits/heldout_{h}/MULTIDRUG.csv",
            **{f"protocol.{k}": v for k, v in PROTOCOL.items()}}
RUNS = [
    dict(run="v5_fixed_match_L2", model="LF", role="main", family="per_drug_json",
         dir=RES / "locusfusion" / "v5_fixed_match_L2", pattern="{drug}.json",
         expect={**LF_FLAGS, "multidrug": False},
         desc="LocusFusion v5_fixed, one specialist per drug, shared MULTIDRUG folds"),
    dict(run="v5_fixed_L2", model="LF", role="main", family="per_drug_json",
         dir=RES / "locusfusion" / "v5_fixed_L2", pattern="{drug}.json",
         expect={**LF_FLAGS, "multidrug": False,
                 "split_file": "outputs/results/splits/heldout_{h}/{drug}.csv"},
         superseded="subset (7 drugs, per-drug split files), superseded by v5_fixed_match_L2",
         desc="LocusFusion v5_fixed specialists on per-drug split files (older run)"),
    dict(run="v5_fixed_multi_L2", model="LF-multi", role="ablation", family="multi_json",
         dir=RES / "locusfusion" / "v5_fixed_multi_L2", pattern="MULTIDRUG.json",
         expect={**LF_FLAGS, "multidrug": True},
         desc="LocusFusion v5_fixed, one model with 11 output columns"),
    dict(run="df_Z_LEAN_L2", model="DF", role="ablation", family="multi_json",
         dir=RES / "drugfusion" / "df_Z_LEAN_L2", pattern="MULTIDRUG.json",
         expect={"arch": "drugfusion", "arm": "A3", "held_out_drug": None,
                 "single_task": False, "frozen_tower": False, "target_mask": None,
                 "gi_bias": None, "drug_features.shuffle_seed": None,
                 "capacity.locus_encoder": "shared", "capacity.summary_norm": "none",
                 "n_params": 870401,
                 "split_file": "outputs/results/splits/heldout_{h}/MULTIDRUG.csv",
                 **{f"protocol.{k}": v for k, v in PROTOCOL.items()}},
         note="JSON predates 2026-11-20: token_width/channels misreported (60); "
              "the trained model reads 49 channels (no distance), audit via n_params=870401",
         desc="DrugFusion A3 lean (canonical): drug as input, one logit per (isolate, drug)"),
    dict(run="gf19r_L2", model="GF-19r", role="ablation", family="per_drug_json",
         dir=EXP / "confound_mask" / "results" / "gf19r_L2", pattern="{drug}.json",
         expect={"arch": "genomefusion", "locus_set": "19r", "mask_confounders": False,
                 "complete": True, "folds_skipped": [],
                 "split_file": "outputs/results/splits/heldout_{h}/MULTIDRUG.csv",
                 **{f"protocol.{k}": v for k, v in PROTOCOL.items()}},
         gf=True, desc="GenomeFusion on the 19 loci + regulated loci, unmasked"),
    dict(run="gf_genome_L2", model="GF-genome", role="ablation", family="per_drug_json",
         dir=EXP / "confound_mask" / "results" / "gf_genome_L2", pattern="{drug}.json",
         expect={"arch": "genomefusion", "locus_set": "genome", "mask_confounders": False,
                 "complete": True, "folds_skipped": [],
                 "split_file": "outputs/results/splits/heldout_{h}/MULTIDRUG.csv",
                 **{f"protocol.{k}": v for k, v in PROTOCOL.items()}},
         gf=True, desc="GenomeFusion whole genome (6,776 loci), unmasked"),
    dict(run="cnn19all_L2", model="CNN-19", role="baseline", family="per_drug_json",
         dir=RES / "stacked_cnn" / "cnn19all_L2",
         pattern="{drug}__dna+protein+biophysical+regulatory.json",
         expect={"arch": "mdcnn", "epochs": 300, "patience": 30, "min_epochs": 50,
                 "split_file": "outputs/results/splits/heldout_{h}_match/{drug}.csv"},
         log_cmd=("--run-name stacked_cnn/cnn19all_L2",),
         desc="Stacked CNN, 19 loci, all modalities"),
    dict(run="cnn19reg_L2", model="CNN-19reg", role="baseline", family="per_drug_json",
         dir=RES / "stacked_cnn" / "cnn19reg_L2",
         pattern="{drug}__dna+protein+biophysical+regulatory.json",
         expect={"arch": "mdcnn", "epochs": 300, "patience": 30, "min_epochs": 50,
                 "split_file": "outputs/results/splits/heldout_{h}_match/{drug}.csv"},
         log_cmd=("--run-name stacked_cnn/cnn19reg_L2",),
         desc="Stacked CNN, 19 loci, all modalities, union of promoter windows"),
    dict(run="lasso_19_L2", model="LASSO-19", role="baseline", family="lasso",
         dir=RES / "lasso" / "lasso_19_L2", pattern="{drug}__dna-onehot-all.json",
         expect={"arch": "lasso_wholeseq", "locus_set": "all", "encoding": "onehot",
                 "split.split_dir": "outputs/results/splits/heldout_{h}_match"},
         log_cmd=("--out outputs/results/lasso/lasso_19_L2",),
         desc="L1-logistic on the one-hot alignment of the 19 loci"),
]


# --------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def dget(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return "<absent>"
        d = d[k]
    return d


def expected_drugs(h):
    s = pd.read_csv(SPLITS / "summary.csv")
    s = s[(s.heldout_lineage == h) & (s.feasible)]
    return sorted(set(s.drug) - DROPPED), s.set_index("drug")


def holdout_of(split_path):
    m = re.search(r"heldout_(\d)", str(split_path))
    return int(m.group(1)) if m else None


def auc_fast(y, p):
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = int(y.size - n1)
    if n0 == 0 or n1 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


# ---------------------------------------------------------------- logs -----
_LOG_CMDS = None


def _log_cmds():
    """{log path: '+ python ...' command line} for every log (one small dir)."""
    global _LOG_CMDS
    if _LOG_CMDS is None:
        _LOG_CMDS = {}
        for f in sorted(LOGS.glob("*.out")):
            try:
                with open(f, errors="replace") as fh:
                    head = [next(fh, "") for _ in range(12)]
            except OSError:
                continue
            cmd = next((l.strip() for l in head if l.startswith("+ ")), "")
            _LOG_CMDS[f] = (cmd, head[0] if head else "")
    return _LOG_CMDS


def _start(header):
    m = re.search(r"host \S+\s+(.+?)\s+job", header)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1).strip(), "%a %b %d %I:%M:%S %p %Z %Y")
    except ValueError:
        return None


def _jobid(path):
    m = re.search(r"-(\d+)\.out$", str(path))
    return int(m.group(1)) if m else -1


def logs_for(src_json, j, spec, drug):
    """(writer log or None, superseded logs, how found, matched command)."""
    job = j.get("slurm_job") or j.get("slurm_job_id")
    if job:
        hits = sorted(LOGS.glob(f"*-{job}.out"))
        cmd = _log_cmds().get(hits[0], ("", ""))[0] if hits else ""
        return (hits[0] if hits else None), [], f"slurm_job {job}", cmd
    needles = spec.get("log_cmd")
    if not needles:
        return None, [], "no slurm_job in JSON and no command pattern", ""
    hits = []
    for f, (cmd, head) in _log_cmds().items():
        toks = cmd.split()
        if all(n in cmd for n in needles) and "--drugs" in toks:
            i = toks.index("--drugs")
            if i + 1 < len(toks) and toks[i + 1] == drug:
                hits.append((f, cmd, head))
    if not hits:
        return None, [], "command-line match: none", ""
    mtime = dt.datetime.fromtimestamp(Path(src_json).stat().st_mtime, dt.timezone.utc).replace(tzinfo=None)
    before = [h for h in hits if (_start(h[2]) or dt.datetime.min) <= mtime]
    writer = max(before or hits, key=lambda h: _jobid(h[0]))
    sup = [h[0] for h in hits if h[0] != writer[0]]
    return writer[0], sup, "command-line match", writer[1]


def check_log(path):
    """(status, bad lines). status: clean | dirty | log_missing | no_done_line."""
    if path is None:
        return "log_missing", []
    txt = Path(path).read_text(errors="replace").splitlines()
    bad = [l.strip()[:160] for l in txt if LOG_BAD.search(l)]
    if bad:
        return "dirty", bad[:5]
    if not any(l.startswith("done ") for l in txt[-5:]):
        return "no_done_line", txt[-2:]
    return "clean", []


# ------------------------------------------------------------- loaders -----
def per_drug_cells(j, drug, family, legacy_gf):
    """CV cells [(fold, auc, n_R, n_S)], TEST (auc, n_R, n_S)."""
    cells = []
    if family == "lasso":
        best = j.get("best_C")
        entry = next((e for e in j.get("c_path", []) if e.get("C") == best), None)
        for k, a in enumerate((entry or {}).get("fold_aucs") or []):
            cells.append((k, a, np.nan, np.nan))
        t = j.get("test", {})
    else:
        for f in j.get("cv_folds", []):
            m = (f.get("per_drug") or {}).get(drug) or f
            cells.append((f["fold"], m.get("auc"), m.get("n_R", np.nan), m.get("n_S", np.nan)))
        t = (j.get("per_drug", {}).get(drug, {}) or {}).get("test") or j.get("test", {})
    tR, tS = t.get("n_R", np.nan), t.get("n_S", np.nan)
    if legacy_gf:      # GF wrote R=1/S=0 until 2026-11-22: counts are swapped, AUC is not
        cells = [(k, a, s, r) for k, a, r, s in cells]
        tR, tS = tS, tR
    return cells, (t.get("auc"), tR, tS)


def load_predictions(pred_csv, drugs, legacy_gf):
    D = pd.read_csv(pred_csv, dtype={"New_ID": str})
    if legacy_gf:
        from models.genomefusion import data as gfdata
        D = gfdata.to_repo_convention(D, drugs, gfdata.predictions_convention(pred_csv))
    return D


def collect(spec):
    """Read one candidate run. Returns a dict with everything the gate needs."""
    out = dict(spec=spec, problems=[], warnings=[], sources=[], preds={}, jsons={},
               logs=[], weights=[], drugs={})
    m = re.search(r"_L(\d)$", spec["run"])
    h_name = int(m.group(1)) if m else None
    out["holdout"] = h_name
    drugs, summ = expected_drugs(h_name)
    out["expected"] = drugs
    d = spec["dir"]
    if not d.exists():
        out["problems"].append(f"run dir missing: {rel(d)}")
        return out
    multi = spec["family"] == "multi_json"
    if multi:
        f = d / spec["pattern"]
        if not f.exists():
            out["problems"].append(f"missing {rel(f)}")
            return out
        j = json.load(open(f))
        jsons = {dr: (f, j) for dr in drugs}
        out["sources"].append(f)
        missing = [dr for dr in drugs if dr not in j.get("drugs", [])]
    else:
        jsons, missing = {}, []
        for dr in drugs:
            f = d / spec["pattern"].format(drug=dr)
            if f.exists():
                jsons[dr] = (f, json.load(open(f)))
                out["sources"].append(f)
            else:
                missing.append(dr)
    out["jsons"] = jsons
    if missing:
        out["problems"].append(f"missing drugs: {', '.join(missing)} "
                               f"({len(drugs) - len(missing)}/{len(drugs)} present)")

    for dr, (f, j) in jsons.items():
        h_split = holdout_of(j.get("split_file") or dget(j, "split.split_dir"))
        if h_split != h_name:
            out["problems"].append(f"{dr}: split holdout {h_split} != run suffix L{h_name}")
        for key, want in spec["expect"].items():
            w = want.format(h=h_name, drug=dr) if isinstance(want, str) else want
            got = dget(j, key)
            if got != w:
                out["problems"].append(f"{dr}: flag {key}={got!r}, expected {w!r}")
        legacy_this = bool(spec.get("gf")) and "label_convention" not in j
        cells, test = per_drug_cells(j, dr, spec["family"], legacy_this)
        folds = sorted(c[0] for c in cells)
        if folds != list(range(N_FOLDS)):
            out["problems"].append(f"{dr}: folds {folds}, expected 0..{N_FOLDS - 1}")
        if any(c[1] is None or not np.isfinite(c[1]) for c in cells):
            out["problems"].append(f"{dr}: non-finite CV AUC")
        if test[0] is None or not np.isfinite(test[0]):
            out["problems"].append(f"{dr}: no TEST AUC")
        # TEST class counts must equal the split's test set
        if dr in summ.index and np.isfinite(test[1]):
            if (int(test[1]), int(test[2])) != (int(summ.loc[dr, "test_R"]), int(summ.loc[dr, "test_S"])):
                out["problems"].append(f"{dr}: TEST n_R/n_S {test[1]}/{test[2]} != split "
                                       f"{summ.loc[dr, 'test_R']}/{summ.loc[dr, 'test_S']}")
        out["drugs"][dr] = dict(cells=cells, test=test, legacy_gf=legacy_this,
                                split=j.get("split_file") or dget(j, "split.split_dir"))

    # flag consistency across a run's per-drug JSONs
    if not multi and len(jsons) > 1:
        def sig(j):
            return json.dumps({k: j.get(k) for k in ("protocol", "capacity", "tokens_keys",
                               "epochs", "patience", "min_epochs", "lr", "arch",
                               "drop_synonymous", "keep_residue", "max_variants",
                               "locus_set", "genes", "modalities", "encoders")},
                              sort_keys=True, default=str)
        sigs = {dr: json.loads(sig(j)) for dr, (f, j) in jsons.items()}
        ref = next(iter(sigs.values()))
        diff = sorted({k for s in sigs.values() for k in ref if s.get(k) != ref.get(k)})
        if diff:
            out["problems"].append("flags differ across the run's per-drug JSONs: "
                                   + ", ".join(diff))

    # predictions
    for dr, (f, j) in jsons.items():
        stem = f.name[:-5]
        pf = f.parent / f"{stem}_test_predictions.csv"
        if pf.exists():
            out["preds"][dr] = pf
    if multi and out["preds"]:
        pf = next(iter(out["preds"].values()))
        out["preds"] = {dr: pf for dr in drugs}

    # logs
    seen = set()
    for dr, (f, j) in jsons.items():
        if f in seen:
            continue
        seen.add(f)
        lg, sup, how, cmd = logs_for(f, j, spec, None if multi else dr)
        status, bad = check_log(lg)
        out["logs"].append(dict(drug="ALL" if multi else dr, log=lg, superseded=sup,
                                how=how, cmd=cmd, status=status, bad=bad,
                                job=_jobid(lg) if lg else (j.get("slurm_job") or "")))
        if status in ("dirty", "no_done_line"):
            out["problems"].append(f"{dr if not multi else 'run'}: log {rel(lg)} {status}: {bad}")
        elif status == "log_missing":
            out["warnings"].append(f"{dr if not multi else 'run'}: log_missing ({how})")

    # weights
    seen = set()
    for dr, (f, j) in jsons.items():
        w = j.get("weights") or j.get("weights_dir")
        if not w or w in seen:
            continue
        seen.add(w)
        wp = Path(w)
        files = sorted(p for p in wp.iterdir() if p.is_file()) if wp.is_dir() else [wp]
        for p in files:
            if p.exists():
                out["weights"].append(p)
            else:
                out["warnings"].append(f"{dr}: weights file missing {p}")
    if spec["family"] == "lasso":
        out["warnings"].append("LASSO saves no weights; coefficients only via top_features")
    if spec.get("note"):
        out["warnings"].append(spec["note"])
    return out


# ----------------------------------------------------------- bootstrap -----
def test_bootstrap(run, drugs):
    """Per-drug and macro TEST AUC from predictions, one joint bootstrap over
    isolates (union of New_IDs across drugs; a drug absent for an isolate is
    skipped for that drug). Returns {drug: (point, lo, hi)}, plus 'MACRO'."""
    cols, ids = {}, None
    for dr in drugs:
        D = load_predictions(run["preds"][dr], [dr], run["drugs"][dr]["legacy_gf"])
        s = D.set_index("New_ID")[[f"y_{dr}", f"P_S_{dr}"]]
        cols[dr] = s
        ids = s.index if ids is None else ids.union(s.index)
    Y = np.full((len(ids), len(drugs)), -1.0)
    P = np.full((len(ids), len(drugs)), np.nan)
    for k, dr in enumerate(drugs):
        s = cols[dr].reindex(ids)
        y = s[f"y_{dr}"].to_numpy(float)
        Y[:, k] = np.where(np.isfinite(y), y, -1)
        P[:, k] = s[f"P_S_{dr}"].to_numpy(float)
    def aucs(idx):
        a = []
        for k in range(len(drugs)):
            y, p = Y[idx, k], P[idx, k]
            keep = y >= 0
            a.append(auc_fast(y[keep].astype(int), p[keep]))
        return np.array(a)
    point = aucs(np.arange(len(ids)))
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((N_BOOT, len(drugs)))
    for b in range(N_BOOT):
        draws[b] = aucs(rng.integers(0, len(ids), len(ids)))
    out = {}
    for k, dr in enumerate(drugs):
        v = draws[:, k][np.isfinite(draws[:, k])]
        out[dr] = (point[k], np.percentile(v, 2.5), np.percentile(v, 97.5))
    macro = draws.mean(axis=1)
    macro = macro[np.isfinite(macro)]
    out["MACRO"] = (point.mean(), np.percentile(macro, 2.5), np.percentile(macro, 97.5))
    return out, len(ids)


# ---------------------------------------------------------------- main -----
def main():
    today = dt.date.today().isoformat()
    rows, man, report = [], [], []
    admitted, rejected = [], []
    for spec in RUNS:
        r = collect(spec)
        if spec.get("superseded"):
            r["problems"].insert(0, "EXCLUDED: " + spec["superseded"])
        (rejected if r["problems"] else admitted).append(r)

    model_seen = {}
    for r in list(admitted):
        k = (r["spec"]["model"], r["holdout"])
        if k in model_seen:
            r["problems"].append(f"second admitted run for model {k}: {model_seen[k]}")
            admitted.remove(r); rejected.append(r)
        else:
            model_seen[k] = r["spec"]["run"]

    for r in list(admitted):
        spec, drugs, h = r["spec"], r["expected"], r["holdout"]
        have_preds = all(dr in r["preds"] for dr in drugs)
        boot, n_iso = (test_bootstrap(r, drugs) if have_preds else ({}, 0))
        for dr in drugs:
            dd = r["drugs"][dr]
            for k, a, nR, nS in dd["cells"]:
                rows.append(dict(model=spec["model"], run=spec["run"], drug=dr, holdout=h,
                                 split=f"cv_fold{k}", metric="auc", value=a,
                                 n_R=nR, n_S=nS, ci_lo=np.nan, ci_hi=np.nan))
            ta, tR, tS = dd["test"]
            lo = hi = np.nan
            if have_preds:
                pt, lo, hi = boot[dr]
                if abs(pt - ta) > 1e-6:
                    r["problems"].append(f"{dr}: TEST AUC from predictions {pt:.6f} "
                                         f"!= JSON {ta:.6f}")
            rows.append(dict(model=spec["model"], run=spec["run"], drug=dr, holdout=h,
                             split="test", metric="auc", value=ta, n_R=tR, n_S=tS,
                             ci_lo=lo, ci_hi=hi))
        # macro rows: per CV fold the mean over the drugs; TEST the joint bootstrap
        for k in range(N_FOLDS):
            v = [c[1] for dr in drugs for c in r["drugs"][dr]["cells"] if c[0] == k]
            rows.append(dict(model=spec["model"], run=spec["run"], drug="MACRO", holdout=h,
                             split=f"cv_fold{k}", metric="auc", value=float(np.mean(v)),
                             n_R=np.nan, n_S=np.nan, ci_lo=np.nan, ci_hi=np.nan))
        tm = float(np.mean([r["drugs"][dr]["test"][0] for dr in drugs]))
        lo, hi = (boot["MACRO"][1], boot["MACRO"][2]) if have_preds else (np.nan, np.nan)
        rows.append(dict(model=spec["model"], run=spec["run"], drug="MACRO", holdout=h,
                         split="test", metric="auc", value=tm, n_R=np.nan, n_S=np.nan,
                         ci_lo=lo, ci_hi=hi))
        r["test_ci"] = (f"joint bootstrap over {n_iso} test isolates, n_boot={N_BOOT}, "
                        f"seed={BOOT_SEED}" if have_preds else
                        "point estimate only: no *_test_predictions.csv")
        if r["problems"]:       # a prediction/JSON mismatch found during scoring
            rows = [x for x in rows if x["run"] != spec["run"]]
            admitted.remove(r); rejected.append(r)
            continue
        j0 = next(iter(r["jsons"].values()))[1]
        flags = {k: dget(j0, k) for k in spec["expect"]}
        pred_files = sorted({p for p in r["preds"].values()})
        man.append(dict(
            run=spec["run"], model=spec["model"], role=spec["role"], holdout=h,
            description=spec["desc"],
            run_dir=rel(spec["dir"]),
            flags=json.dumps(flags, default=str),
            protocol=json.dumps(j0.get("protocol") or {k: j0.get(k) for k in
                                ("epochs", "patience", "min_epochs", "lr", "batch_size",
                                 "monitor")} if spec["family"] != "lasso" else
                                {"best_C": j0.get("best_C"), "solver": j0.get("solver")},
                                default=str),
            git_commit=j0.get("git_commit") or j0.get("commit") or GIT_FALLBACK,
            slurm_job_ids=";".join(str(l["job"]) for l in r["logs"]),
            log_status=";".join(sorted({l["status"] for l in r["logs"]})),
            log_files=";".join(rel(l["log"]) if l["log"] else "log_missing" for l in r["logs"]),
            n_folds=N_FOLDS, drugs=";".join(drugs), n_drugs=len(drugs),
            test_ci=r["test_ci"],
            source_sha256=json.dumps({rel(p): sha256(p) for p in r["sources"]}),
            predictions_sha256=json.dumps({rel(p): sha256(p) for p in pred_files}),
            weights_path=";".join(rel(p) for p in r["weights"]) or "none",
            weights_sha256=json.dumps({rel(p): sha256(p) for p in r["weights"]}),
            weights_note=("best CV fold only (the runner saves one checkpoint)"
                          if r["weights"] else "no weights saved"),
            notes=" | ".join(r["warnings"]),
            date_admitted=today,
        ))

    cols = ["model", "run", "drug", "holdout", "split", "metric", "value",
            "n_R", "n_S", "ci_lo", "ci_hi"]
    S = pd.DataFrame(rows, columns=cols)
    S["n_R"] = S["n_R"].astype("Int64"); S["n_S"] = S["n_S"].astype("Int64")
    S.to_csv(PAPER / "scores_long.csv", index=False, float_format="%.6f")
    pd.DataFrame(man).to_csv(PAPER / "MANIFEST.csv", index=False)

    # ---------------------------------------------------------- report -----
    R = report.append
    R(f"paper scores build, {dt.datetime.now().isoformat(timespec='seconds')}")
    R(f"scoring: AUC over drugs feasible on the holdout minus {sorted(DROPPED)}; "
      f"CV = 5 folds; TEST CI = joint bootstrap n={N_BOOT} seed={BOOT_SEED}")
    R("")
    R("ADMITTED")
    for r in admitted:
        R(f"  {r['spec']['run']:<20} {r['spec']['model']:<10} {r['spec']['role']:<9} "
          f"L{r['holdout']}  {len(r['expected'])} drugs  TEST CI: {r['test_ci']}")
        for w in r["warnings"]:
            R(f"      warning: {w}")
        for l in r["logs"]:
            R(f"      log {l['drug']:<13} {l['status']:<12} {rel(l['log']) if l['log'] else '-'}"
              f"  ({l['how']})" + (f"  superseded: {[rel(x) for x in l['superseded']]}"
                                   if l["superseded"] else ""))
            if l["how"].startswith("command-line") and l["cmd"]:
                R(f"          matched: {l['cmd'][:200]}")
    R("")
    R("REJECTED")
    for r in rejected:
        R(f"  {r['spec']['run']:<20} {r['spec']['model']:<10} {r['spec']['role']}")
        for p in r["problems"]:
            R(f"      - {p}")
    R("")
    R("RECONCILIATION (runner's own cv_auc_mean is a macro over ALL trained drugs, "
      "LEVOFLOXACIN included; scores here are over the 10 scorable drugs)")
    for r in admitted + rejected:
        spec = r["spec"]
        if not r["jsons"]:
            continue
        js = {dr: j for dr, (f, j) in r["jsons"].items()}
        ten = [np.mean([c[1] for c in r["drugs"][dr]["cells"]]) for dr in r["drugs"]]
        line = f"  {spec['run']:<20} {len(ten)}-drug CV macro {np.mean(ten):.4f}"
        if spec["family"] == "multi_json":
            j = next(iter(js.values()))
            line += (f" | JSON cv_auc_mean (11 drugs) {j.get('cv_auc_mean'):.4f}"
                     f" | JSON test_macro_auc (11 drugs) {j.get('test_macro_auc'):.4f}")
        else:
            lev = spec["dir"] / spec["pattern"].format(drug="LEVOFLOXACIN")
            per = [j.get("cv_auc_mean") for j in js.values()]
            if lev.exists():
                per.append(json.load(open(lev)).get("cv_auc_mean"))
                line += f" | 11-drug mean of JSON cv_auc_mean incl. LEVO {np.mean(per):.4f}"
            else:
                line += f" | mean of JSON cv_auc_mean over {len(per)} present drugs {np.mean(per):.4f}"
        if "ISONIAZID" in js and spec["family"] != "multi_json":
            line += f" | ISONIAZID cv_auc_mean {js['ISONIAZID'].get('cv_auc_mean'):.5f}"
        R(line)
    (PAPER / "build_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nwrote {len(S)} score rows, {len(man)} manifest rows")


if __name__ == "__main__":
    main()
