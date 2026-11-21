"""Load the regularisation runs and pair each with the canonical model.

The statistics are `experiments/capacity/readout.py`'s, imported rather than
copied: exact paired Wilcoxon over (drug, fold) cells, Hodges-Lehmann estimate
with a distribution-free CI, Holm across the rows of the comparison table,
LEVOFLOXACIN left out of every paired comparison, and a TEST bootstrap over
isolates on the same resamples for both runs. What is added here is the thing
this experiment is about: the training curves (`curve_table`, `curves`).

Two kinds of uncertainty, never mixed: CV is +/- 1 sd across folds; TEST is a
percentile bootstrap over test isolates.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import multiplicity as mc
from experiments.capacity import readout as cr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
CANONICAL = cr.CANONICAL
UNTESTED = cr.UNTESTED
#: the canonical model's own values of the three knobs
LEAN = {"dropout": 0.1, "drug_dropout": 0.1, "weight_decay": 0.0}

#: run folder -> (label, what changes, the knob values that differ from LEAN).
#: `submit.sh` passes the same values as flags. The order is the order of
#: every table and figure.
ARMS = {
    "reg_drop0_L2": ("dropout 0", "genotype-tower dropout 0.1 -> 0 (the anchor: "
                     "is the existing dropout doing anything)", {"dropout": 0.0}),
    "reg_drop20_L2": ("dropout 0.2", "genotype-tower dropout 0.1 -> 0.2", {"dropout": 0.2}),
    "reg_drop30_L2": ("dropout 0.3", "genotype-tower dropout 0.1 -> 0.3", {"dropout": 0.3}),
    "reg_ddrop30_L2": ("drug dropout 0.3", "drug-tower dropout 0.1 -> 0.3",
                       {"drug_dropout": 0.3}),
    "reg_wd01_L2": ("weight decay 0.1", "Adam -> AdamW, weight decay 0.1",
                    {"weight_decay": 0.1}),
    "reg_wd1_L2": ("weight decay 1", "Adam -> AdamW, weight decay 1.0",
                   {"weight_decay": 1.0}),
    "reg_drop20_wd1_L2": ("dropout 0.2 + wd 1", "the combined arm: dropout 0.2 and "
                          "weight decay 1.0", {"dropout": 0.2, "weight_decay": 1.0}),
}
LABEL = {"canonical": "lean (canonical)", **{k: v[0] for k, v in ARMS.items()}}


def _knobs(path):
    """The three knobs as the run itself recorded them (not as ARMS claims)."""
    j = json.loads(Path(path).read_text())
    cap, pro = j.get("capacity", {}), j.get("protocol", {})
    return {"dropout": cap.get("dropout"), "drug_dropout": cap.get("drug_dropout"),
            "weight_decay": pro.get("weight_decay")}


def load_runs(results_dir=RESULTS, with_canonical=True):
    """One row per finished 5-fold run, the canonical model first, with the
    regularisation knobs read back from each JSON. Canaries are never loaded."""
    rows = []
    if with_canonical and CANONICAL.exists():
        rows.append({**cr._row("canonical", CANONICAL, label=LABEL["canonical"]),
                     **_knobs(CANONICAL)})
    found = {p.parent.name: p for p in Path(results_dir).glob("*/MULTIDRUG.json")
             if not p.parent.name.startswith("canary_")}
    for name in [*ARMS, *sorted(set(found) - set(ARMS))]:
        if name in found:
            try:
                rows.append({**cr._row(name, found[name], label=LABEL.get(name, name)),
                             **_knobs(found[name])})
            except (json.JSONDecodeError, KeyError):
                continue
    return pd.DataFrame(rows, columns=[*cr.RUN_COLUMNS, *LEAN])


def check_knobs(runs):
    """Rows whose recorded knobs are not what ARMS says the arm is. Empty is
    the only acceptable answer; a non-empty frame means a flag did not arrive."""
    bad = []
    for r in runs.itertuples():
        want = {**LEAN, **(ARMS[r.run][2] if r.run in ARMS else {})}
        for k, v in want.items():
            got = getattr(r, k)
            if got is None or abs(float(got) - v) > 1e-12:
                bad.append({"run": r.run, "knob": k, "expected": v, "recorded": got})
    return pd.DataFrame(bad, columns=["run", "knob", "expected", "recorded"])


def compare_table(runs, methods=(mc.DEFAULT,)):
    """Each finished arm against the lean model over the paired (drug, fold)
    cells. The family for Holm is the rows of this table."""
    out = cr.compare_table(runs, methods=methods)
    if len(out):
        out["label"] = [LABEL.get(r, r) for r in out.run]
    return out


per_drug_delta = cr.per_drug_delta
test_table = cr.test_table
paired = cr.paired
wilcoxon_hl = cr.wilcoxon_hl


# ---- the training curves: what this experiment is about -------------------------
def curves(path):
    """Per fold: epoch, train_loss, val_auc (macro over trained drugs), long."""
    j = json.loads(Path(path).read_text())
    rows = []
    for f in j.get("cv_folds", []):
        h = f.get("history") or {}
        for e, (tl, va) in enumerate(zip(h.get("train_loss", []), h.get("val_auc", [])), 1):
            rows.append({"fold": f["fold"], "epoch": e, "train_loss": tl, "val_auc": va})
    return pd.DataFrame(rows, columns=["fold", "epoch", "train_loss", "val_auc"])


CURVE_COLUMNS = ("run", "label", "fold", "epochs", "best_epoch", "peak", "final", "drop",
                 "loss_first", "loss_best", "loss_final", "hit_ceiling")


def curve_table(runs, ceiling=300):
    """Per run and fold: where validation AUC peaked, where it ended, and what
    the training loss did meanwhile. `drop` = peak - final-epoch validation AUC
    (the over-fitting signal). `hit_ceiling` flags a fold that was still
    training at the epoch limit, i.e. one that early stopping never ended."""
    rows = []
    for r in runs.itertuples():
        c = curves(r.path)
        for fold, g in c.groupby("fold"):
            va, tl = g.val_auc.to_numpy(), g.train_loss.to_numpy()
            b = int(np.nanargmax(va))
            rows.append({"run": r.run, "label": r.label, "fold": int(fold), "epochs": len(g),
                         "best_epoch": b + 1, "peak": float(va[b]), "final": float(va[-1]),
                         "drop": float(va[b] - va[-1]), "loss_first": float(tl[0]),
                         "loss_best": float(tl[b]), "loss_final": float(tl[-1]),
                         "hit_ceiling": len(g) >= ceiling})
    return pd.DataFrame(rows, columns=list(CURVE_COLUMNS))


def curve_summary(runs):
    """`curve_table` averaged over folds (sd across folds for the drop)."""
    t = curve_table(runs)
    if not len(t):
        return t
    g = t.groupby(["run", "label"], sort=False)
    out = g.agg(folds=("fold", "count"), best_epoch=("best_epoch", "mean"),
                epochs=("epochs", "mean"), peak=("peak", "mean"), final=("final", "mean"),
                drop=("drop", "mean"), drop_sd=("drop", "std"),
                loss_best=("loss_best", "mean"), loss_final=("loss_final", "mean"),
                hit_ceiling=("hit_ceiling", "sum")).reset_index()
    return out
