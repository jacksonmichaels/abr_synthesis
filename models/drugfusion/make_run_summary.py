"""Write `models/drugfusion/run_summary.ipynb`: the arms, and what has run.

    python models/drugfusion/make_run_summary.py        # write the notebook
    python -m jupyter nbconvert --to notebook --execute --inplace \
        models/drugfusion/run_summary.ipynb             # then execute it

The notebook is re-runnable: every status is read from the filesystem at run
time, never hard-coded, so re-executing it as jobs land updates the tables.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _lines(src):
    """nbformat wants each source line to KEEP its newline; splitting on "\n"
    without them concatenates the whole cell into one line."""
    return (src.strip("\n") + "\n").splitlines(keepends=True)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}


CELLS = [
    md("""
# DrugFusion: arms, representations and run status

What each arm does, what every drug representation holds, and which cells have
run. Status is read from `outputs/results/` and from `squeue` when this is
executed, so re-running the notebook refreshes it.

Scores live in `results.ipynb`. This notebook is the inventory.
"""),

    code("""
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

RES = ROOT / "outputs" / "results"
DF = RES / "drugfusion"
LINEAGE = 2

def load(run, tag="MULTIDRUG"):
    p = DF / run / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None

def squeue():
    try:
        out = subprocess.run(["squeue", "-u", __import__("getpass").getuser(),
                              "-h", "-o", "%j|%T|%M"], capture_output=True,
                             text=True, timeout=20).stdout
    except Exception:
        return pd.DataFrame(columns=["job", "state", "time"])
    rows = [l.split("|") for l in out.strip().split("\\n") if l.strip()]
    df = pd.DataFrame(rows, columns=["job", "state", "time"]) if rows else \\
        pd.DataFrame(columns=["job", "state", "time"])
    return df[df.job.str.startswith(("df_", "lf_"))]

QUEUE = squeue()
print(f"{len(QUEUE)} DrugFusion/LocusFusion jobs in the queue")
"""),

    md("""
## The arms

Every arm shares the same genotype tower (LocusFusion v5_fixed: per-locus
encoder, cross-locus fusion, attention readout) and the same drug tower. They
differ only in where the drug vector `u_d` joins, and therefore in how much of
the genotype the drug can modify.
"""),

    code("""
ARM_DOC = [
    ("A0", "one-hot drug id as the readout query",
     "attention over loci", "no", "control: about today's multi-drug model"),
    ("A1", "mean-pool fused loci, concat u_d, own MLP head",
     "the final scalar only", "yes", "retired: drug cannot condition extraction"),
    ("A2", "u_d projected replaces the readout query",
     "attention over loci", "yes", "the floor every other arm is measured against"),
    ("A3", "A2 + FiLM scale/shift on locus vectors, before fusion",
     "attention + locus content", "yes", "re-runs stage 2 per drug"),
    ("A4", "A2 + additive drug-by-locus attention bias",
     "attention + which loci interact", "yes", "where the GI matrix enters"),
    ("A5", "A2 + a FIXED locus prior at the readout",
     "which loci may be read at all", "yes", "stated, not learned; no extra parameters"),
]
arms = pd.DataFrame(ARM_DOC, columns=["arm", "where u_d joins", "drug controls",
                                      "held-out drug?", "note"])

# parameter counts, built for real rather than quoted
from modalities.loader import LOCI_19
from models.drugfusion import representations as reps
from models.drugfusion.network import ARMS, DrugFusionNet
from models.drugfusion.target_mask import mask_bias
from models.locusfusion.tokenizer import MAX_VARIANTS
import torch

KEPT = np.full(len(LOCI_19), 100, np.int32)

def build(arm, repr_name="genes_dense", **kw):
    r = reps.build("onehot" if arm == "A0" else repr_name)
    if arm == "A5":
        kw["target_mask"] = mask_bias(r.drugs, LOCI_19)[0]
    torch.manual_seed(0)
    return DrugFusionNet(list(LOCI_19), KEPT, r.drugs, r, arm=arm,
                         prox=np.zeros((len(r.drugs), len(LOCI_19), 51), np.float32),
                         dist_drugs=r.drugs, max_variants=MAX_VARIANTS, **kw)

counts = {}
for a in ARMS:
    m = build(a)
    counts[a] = (sum(p.numel() for p in m.parameters()),
                 sum(p.numel() for p in m.drug_tower.parameters()))
arms["parameters"] = [f"{counts[a][0]:,}" for a in arms.arm]
arms["drug tower"] = [f"{counts[a][1]:,}" for a in arms.arm]
arms
"""),

    md("""
A3, A4 and A5 are strict supersets of A2. A3's FiLM and A4's bias are both
zero-initialised, so all three are bit-identical at step 0 and any difference is
learned; A5's prior is a constant buffer, so it adds no parameters at all.
"""),

    md("""
## The drug representations

`--drug-repr` is read in exactly one place (`DrugFusionNet.drug_vectors`), so
swapping it changes the drug tower and nothing else.
"""),

    code("""
rows = []
for name in sorted(reps.REGISTRY):
    try:
        r = reps.build(name)
    except Exception as exc:                      # a repr that needs extra data
        rows.append((name, f"unavailable: {exc}", "", "", "", ""))
        continue
    tok = "-" if r.mask is None else \\
        f"{int(r.mask.sum(1).min())}-{int(r.mask.sum(1).max())}"
    cat = ", ".join(r.cat_names or []) or "-"
    cont = ", ".join(r.cont_names or []) or "-"
    torch.manual_seed(0)
    tower = sum(p.numel() for p in build("A2", name).drug_tower.parameters())
    # how many of the gene tokens are actually distinct
    if r.cat is not None:
        tk = np.concatenate([r.cat[r.mask].astype(float),
                             r.cont[r.mask].astype(float)], axis=1)
        distinct = f"{np.unique(tk, axis=0).shape[0]} / {tk.shape[0]}"
    else:
        distinct = "-"
    rows.append((name, r.kind, tok, distinct, f"{tower:,}", cat + (" | " + cont if cont != "-" else "")))

pd.DataFrame(rows, columns=["repr", "kind", "tokens/drug", "distinct tokens",
                            "tower params", "fields"])
"""),

    md("""
`distinct tokens` counts how many of the gene tokens differ from one another.
Where it is below the total, two of a drug's target genes are the same input to
the model, and a masked mean over duplicates equals a single token.
"""),

    md("""
## Run status

One row per planned cell. `done` means a result JSON exists; `started` means the
output directory exists but the JSON does not, which is a job still running or
one that died; `not run` means it has never been submitted.
"""),

    code("""
# The planned sweep, named exactly as submit.sh names its runs.
HELDOUT_DRUGS = ["MOXIFLOXACIN", "AMIKACIN", "KANAMYCIN", "CAPREOMYCIN",
                 "ETHIONAMIDE", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE",
                 "ISONIAZID", "STREPTOMYCIN"]
PLAN = []
def add(stage, run, what, tag="MULTIDRUG", where="drugfusion"):
    PLAN.append(dict(stage=stage, run=run, cell=what, tag=tag, where=where))

add("baseline", "v5_fixed_L2", "v5_fixed single-drug PZA", "PYRAZINAMIDE", "locusfusion")
add("baseline", "v5_fixed_L2", "v5_fixed single-drug ETO", "ETHIONAMIDE", "locusfusion")
add("baseline", "v5_fixed_multi_L2", "v5_fixed 11 drugs (the headline comparator)",
    "MULTIDRUG", "locusfusion")
add("canary", "df_canary_A2_L2", "A2, 2 folds, does it train at all")
add("gate", "df_S1_A2_L2", "single-task PZA vs v5_fixed", "PYRAZINAMIDE")
add("gate", "df_S1_A2_L2", "single-task ETO vs v5_fixed", "ETHIONAMIDE")
for a in ["A0", "A1", "A2", "A3", "A4"]:
    add("insertion", f"df_I_{a}_L2", f"arm {a}, 19 loci, end to end")
add("insertion", "df_I_SHUF_A2_L2", "A2 with drug vectors permuted (the control)")
for r in ["genes_dense_id", "genes", "vector"]:
    add("repr", f"df_R_{r}_A2_L2", f"representation {r} at A2")
add("simplify", "df_X_NOENC_A3_L2", "drug tower without its transformer layer")
add("simplify", "df_X_MIN_A3_L2", "genes_min: 5 fields removed")
add("simplify", "df_X_MIN32_A3_L2", "genes_min, no layer, width 32")
add("simplify", "df_X_MINF_A3_L2", "genes_min_frac: keeps frac_within_8A")
# the Z family: the simplifications tested against df_I_A3_L2, and the stacked
# cell that became canonical. These were missing from this inventory, so the
# canonical model itself did not appear in it.
for z, what in (("NOKEYNORM", "no keyed summary norm"),
                ("SHAREDENC", "shared locus encoder, no per-locus FiLM adapter"),
                ("CODEBOOK", "explicit per-locus codebook"),
                ("NODIST", "no distance channels (token width 49)"),
                ("LEAN", "nodist + shared encoder + no keyed norm -- CANONICAL")):
    add("simplify", f"df_Z_{z}_L2", what)
add("simplify", "df_A3_1dist_canary_L2", "A3 one distance channel, 2 folds")
add("simplify", "df_A3_1dist_L2",
    "A3 one distance channel, not eleven -- the third point of the distance ablation")
add("gi", "df_A4_gi1_L2", "A4 with the Kresse GI matrix")
add("gi", "df_A4_zero_L2", "A4 with an all-zero bias (the GI control)")
add("a5", "df_A5_ec_L2", "A5, targets widened by EC class")
add("frozen", "df_T_FROZEN_A3_L2", "frozen v5_fixed tower + drug head")
for d in HELDOUT_DRUGS:
    add("heldout", f"df_H_{d}_A3_L2", f"hold out {d} entirely", "MULTIDRUG")

def status(row):
    base = RES / row["where"] / row["run"]
    if (base / f"{row['tag']}.json").exists():
        return "done"
    return "started" if base.exists() else "not run"

plan = pd.DataFrame(PLAN)
plan["status"] = plan.apply(status, axis=1)
order = {"done": 0, "started": 1, "not run": 2}
counts = plan.status.value_counts()
print(f"{int(counts.get('done', 0))} done, {int(counts.get('started', 0))} started, "
      f"{int(counts.get('not run', 0))} not run, of {len(plan)} planned cells")
plan.groupby("stage").status.value_counts().unstack(fill_value=0)
"""),

    code("""
plan.sort_values(["stage", "run", "tag"])[["stage", "run", "tag", "cell", "status"]] \\
    .reset_index(drop=True)
"""),

    md("""
### In the queue right now
"""),

    code("""
QUEUE if len(QUEUE) else "nothing queued"
"""),

    md("""
## What has finished

CV is the mean over folds of the per-fold macro AUC on trained drugs; TEST is
the held-out lineage. A held-out-drug run reports its own macro over the ten
drugs it trained on, so its CV is not comparable with a full run's.
"""),

    code("""
done = []
for r in PLAN:
    j = None
    p = RES / r["where"] / r["run"] / f"{r['tag']}.json"
    if p.exists():
        j = json.loads(p.read_text())
    if j is None:
        continue
    cfg = j.get("drug_features") or {}
    done.append(dict(stage=r["stage"], run=r["run"], tag=r["tag"],
                     arm=j.get("arm", "-"),
                     repr=(cfg.get("repr") if isinstance(cfg, dict) else cfg) or "-",
                     held_out=j.get("held_out_drug") or "-",
                     params=j.get("n_params"),
                     cv=j.get("cv_auc_mean"), sd=j.get("cv_auc_std"),
                     test=j.get("test_macro_auc"),
                     minutes=(j.get("seconds") or 0) / 60))
res = pd.DataFrame(done)
if len(res):
    res = res.sort_values("cv", ascending=False)
    display(res.style.format({"cv": "{:.4f}", "sd": "{:.4f}", "test": "{:.4f}",
                              "minutes": "{:.0f}", "params": "{:,.0f}"}, na_rep="-"))
else:
    print("no finished runs yet")
"""),

    md("""
## Not yet run

What is left, and why each is or is not worth running.
"""),

    code("""
todo = plan[plan.status == "not run"][["stage", "run", "cell"]]
display(todo.reset_index(drop=True) if len(todo) else "every planned cell has started")

print("\\nSuperseded, deliberately not in the plan above:")
for line in [
    "features (6 cells)  ablates the flat 64-dim `vector` representation, which is not "
    "what we would ship; the shuffled-feature control ties the real features on trained "
    "drugs, so a trained-drug ablation measures memorisation. Use `simplify` and the "
    "held-out cells instead.",
    "A1 in the frozen stage  pools the locus set before the drug is seen, so the drug "
    "cannot condition extraction at all, and it measured worse than the one-hot control "
    "(-0.0064 over 55 cells, p=0.002).",
    "lineages 1 and 3  feasible for only EMB/INH/PZA/RIF/STR, so they are replication "
    "for a chosen arm, not part of arm selection.",
]:
    print(" -", line)
"""),

    md("""
## Caveats

- Status is structural, not semantic: `done` means a JSON exists, not that the
  numbers are sound. A run that finished with a degenerate fold still reads as
  done.
- `started` cannot distinguish a running job from a dead one. Cross-check the
  queue table above and `outputs/logs/`.
- Parameter counts come from freshly built models on synthetic input, so they
  track the current code, not the code a finished run used. A run's own
  `n_params` is in the finished-runs table.
- Arm A4 produced all-NaN logits in jobs 1934122 and 1974804; the cause was
  torch reading a float attention mask as boolean on its native fast path, now
  worked around. Any A4 result predating that fix is invalid.
- The GI matrix covers 15 of the 19 loci: `eis`, `ethR`, `rrl` and `rrs` are
  absent from the screen, so AMIKACIN and KANAMYCIN get an all-zero GI row and
  A4 reduces to A2 for them.
- LEVOFLOXACIN has no feasible test cell in lineage 2 (24 resistant isolates),
  so it trains but is never scored, and it is excluded from the held-out stage.
"""),
]

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    out = HERE / "run_summary.ipynb"
    out.write_text(json.dumps(NB, indent=1) + "\n")
    print(f"wrote {out} ({len(CELLS)} cells)")
