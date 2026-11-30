"""Write `paper/data_analysis/data_analysis.ipynb`: the paper's data-analysis section.

    python paper/data_analysis/make_notebook.py
    sbatch -A pi_annagreen_umass_edu -p cpu -c 4 --mem=16G -t 00:30:00 \
        --job-name=paper_data_nb -o outputs/logs/%x-%j.out job.sbatch \
        python -m jupyter nbconvert --to notebook --execute --inplace \
        paper/data_analysis/data_analysis.ipynb

Five sections, each writing one or two CSVs next to this file and one figure
into figures/:

  1. phenotype counts      phenotype_counts.csv            (11 trained + 6 extra drugs)
  2. holdouts              holdout_counts.csv, split_checks.csv
  3. lineage composition   lineage_composition.csv, lineage_by_drug.csv
  4. modality coverage     modality_coverage.csv, modality_coverage_by_drug.csv
  5. variant landscape     variant_landscape.csv           (reads the 19 MSAs: CPU job)

Nothing here trains or scores a model. Inputs are read only.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n")}


CELLS = []
add = CELLS.append

# ---------------------------------------------------------------------------
add(md("""
# Data analysis

The cohort, the labels and the inputs behind every model in the paper. Drugs are the
eleven the models are trained on plus the six extra drugs from the updated phenotype
table (`models/drugfusion/extra_drugs.py`). Splits are the four leave-one-major-lineage-out
holdouts (`outputs/results/splits/heldout_{1..4}`). Tables are written next to this notebook,
figures to `figures/`.

Two cohorts appear throughout. The **phenotyped** cohort is every row of the phenotype
table (22,170 isolates). The **genotyped** cohort is the 17,942 isolates that have aligned
sequence at all 19 loci; these are the only isolates any model reads.
"""))

add(code(r'''
import sys, json
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from common import paths
from common import paper_style as ps
from common import bigtb as tb
from modalities.loader import LOCI_19
from modalities.regulatory.modality import DRUG_TO_REGULATORY
from models.drugfusion.extra_drugs import TEST_DRUGS as EXTRA, EXTRA_DRUG_TO_LOCI

ps.apply()
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.size": 9,
                     "pdf.fonttype": 42})
N = ps.NEUTRAL
# paper_style has no colour for a class label or a lineage; neutrals only, so no
# model or modality hex takes a second meaning
COL_R, COL_S = N["ink"], N["axis"]
GREYS = LinearSegmentedColormap.from_list("greys", [N["surface"], N["ink"]])

OUT = ROOT / "paper" / "data_analysis"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight")

TRAINED = ["AMIKACIN", "CAPREOMYCIN", "ETHAMBUTOL", "ETHIONAMIDE", "ISONIAZID", "KANAMYCIN",
           "LEVOFLOXACIN", "MOXIFLOXACIN", "PYRAZINAMIDE", "RIFAMPICIN", "STREPTOMYCIN"]
DRUGS = TRAINED + list(EXTRA)
ABBR = {"AMIKACIN": "AMK", "CAPREOMYCIN": "CAP", "ETHAMBUTOL": "EMB", "ETHIONAMIDE": "ETO",
        "ISONIAZID": "INH", "KANAMYCIN": "KAN", "LEVOFLOXACIN": "LEVO", "MOXIFLOXACIN": "MOXI",
        "PYRAZINAMIDE": "PZA", "RIFAMPICIN": "RIF", "STREPTOMYCIN": "STR", "OFLOXACIN": "OFX",
        "PROTHIONAMIDE": "PTO", "PARA-AMINOSALICYLIC_ACID": "PAS", "CYCLOSERINE": "CS",
        "AMOXICILLIN": "AMX", "RIFABUTIN": "RFB"}
MIN_CLASS = 50          # the split builder's per-class rule (common/splits/build_holdout_splits.py)
HOLDOUTS = ["1", "2", "3", "4"]

# inputs ------------------------------------------------------------------
PHENO_CSV = ROOT.parent / "data" / "master_resistance_table_updated.csv"
SNAP = ROOT.parent / "data" / "data_snapshot" / "genomic_data" / "aligned"
GENO_DIR = SNAP if SNAP.exists() else Path(paths.REAL_GENOTYPE_DIR)
SPLITS = Path(paths.SPLIT_DIR)
# the 11-drug multi-drug token cache built on the current regulatory windows; only
# its `meta` and `n_occ` arrays are read (np.load is lazy per key)
CACHE = Path(paths.LF_TOKEN_CACHE) / "tokens_multidrug11_nosyn_res_bc513a11b6.npz"

ph = pd.read_csv(PHENO_CSV, low_memory=False, dtype={"New_ID": str}).set_index("New_ID")
assert not ph.index.duplicated().any()
z = np.load(CACHE)
meta = json.loads(str(z["meta"]))
assert meta["config"]["regulatory_dir"] == paths.REAL_REGULATORY_DIR, meta["config"]["regulatory_dir"]
GENO = pd.Index(meta["isolate_ids"])
lin = (pd.read_csv(paths.LINEAGE_CSV, dtype=str).set_index("ROLLINGDB_ID")["Lineage"].dropna())
print(f"phenotype table   {PHENO_CSV}  {len(ph):,} isolates")
print(f"genotyped cohort  {CACHE.name}  {len(GENO):,} isolates ({GENO.isin(ph.index).mean():.1%} in the phenotype table)")
print(f"lineage calls     {paths.LINEAGE_CSV}  {len(lin):,} isolates "
      f"({lin.index.isin(GENO).sum():,} genotyped)")
print(f"MSAs              {GENO_DIR}")
'''))

# ---------------------------------------------------------------------------
add(md("""
## 1. Phenotype labels per drug

R and S counts for the 17 drugs, in the phenotyped cohort and in the genotyped cohort the
models read. A drug is flagged **label-scarce** when either class has fewer than 50
genotyped isolates, the split builder's per-class minimum.
"""))

add(code(r'''
# columns that look like misspelt duplicates of a modelled drug: do they carry labels?
for c in ["PARA_AMINOSALICYLIC_ACID", "ETHIOMIDE", "OXIFLOXACIN"]:
    if c in ph:
        print(f"{c:26s} non-empty values: {ph[c].notna().sum()}  {ph[c].value_counts().to_dict()}")

rows = []
for d in DRUGS:
    v = ph[d]
    g = v.reindex(GENO)
    r = dict(drug=d, abbr=ABBR[d], set="trained" if d in TRAINED else "extra",
             R=int((v == "R").sum()), S=int((v == "S").sum()),
             R_genotyped=int((g == "R").sum()), S_genotyped=int((g == "S").sum()))
    r["n"] = r["R"] + r["S"]
    r["n_genotyped"] = r["R_genotyped"] + r["S_genotyped"]
    r["pct_R_genotyped"] = round(100 * r["R_genotyped"] / max(r["n_genotyped"], 1), 1)
    r["other_values"] = int(v.notna().sum() - r["n"])
    r["label_scarce"] = min(r["R_genotyped"], r["S_genotyped"]) < MIN_CLASS
    rows.append(r)
counts = pd.DataFrame(rows)[["drug", "abbr", "set", "R", "S", "n", "R_genotyped", "S_genotyped",
                             "n_genotyped", "pct_R_genotyped", "label_scarce", "other_values"]]
counts.to_csv(OUT / "phenotype_counts.csv", index=False)
counts
'''))

add(code(r'''
c = counts.iloc[::-1]
y = np.arange(len(c))
fig, ax = plt.subplots(figsize=(6.4, 5.0))
ax.barh(y + 0.2, c.R_genotyped, height=0.4, color=COL_R, label="resistant")
ax.barh(y - 0.2, c.S_genotyped, height=0.4, color=COL_S, label="susceptible")
for yi, (r, s) in enumerate(zip(c.R_genotyped, c.S_genotyped)):
    ax.text(r * 1.08, yi + 0.2, f"{r:,}", va="center", fontsize=6.5, color=N["ink2"])
    ax.text(s * 1.08, yi - 0.2, f"{s:,}", va="center", fontsize=6.5, color=N["ink2"])
ax.set_xscale("log")
ax.set_xlim(3, 6e4)
ax.set_yticks(y)
ax.set_yticklabels([f"{a} ({s})" for a, s in zip(c.abbr, c.set)])
ax.axhline(len(EXTRA) - 0.5, color=N["grid"], lw=0.8)
ax.axvline(MIN_CLASS, color=N["muted"], lw=0.8, ls="--", label=f"per-class minimum ({MIN_CLASS})")
ax.set_xlabel("isolates (log scale)")
ax.set_title("Phenotype labels per drug, genotyped cohort", loc="left")
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "fig_phenotype_counts")
plt.show()
'''))

add(code(r'''
t = counts.set_index("abbr")
print(f"genotyped cohort: {t.n_genotyped.sum():,} (isolate, drug) labels over 17 drugs")
print("label-scarce:", ", ".join(f"{a} ({r} R / {s} S)" for a, r, s in
      zip(t.index[t.label_scarce], t.R_genotyped[t.label_scarce], t.S_genotyped[t.label_scarce])))
print("largest:", ", ".join(f"{a} {n:,}" for a, n in t.n_genotyped.nlargest(3).items()))
'''))

add(md("""
Read-out: 4,228 phenotyped isolates have no sequence, so every count drops on the genotyped
cohort (INH 21,346 → 17,436 labels). Among the trained drugs LEVO is by far the smallest
(76 R / 193 S genotyped); RIF (17,582) and INH (17,436) are the largest. Among the extras only
OFX (824 R / 2,590 S) and RFB (566 R / 535 S) are comparable to a trained drug. AMX is the one
label-scarce drug (16 R / 215 S); in the L2 training split it has 6 R (section 2), which
is the figure in the paper plan. The three misspelt columns in the table are empty.
"""))

# ---------------------------------------------------------------------------
add(md("""
## 2. The four lineage holdouts

For each holdout L, TEST is every isolate whose top-level lineage is exactly L and train
is every other isolate with a lineage call (the split builder's rule). Counts are recomputed
from the phenotype table and Sai's lineage calls for all 17 drugs, then checked against
`summary.csv`, the per-drug split files and `MULTIDRUG.csv`. The extra drugs have no split
files; their roles follow from lineage alone, so the recomputation is exact for them too.
"""))

add(code(r'''
def roles(ids, L):
    l = lin.reindex(ids)
    return np.where(l.isna(), "excluded", np.where(l == L, "test", "train"))

summary = pd.read_csv(SPLITS / "summary.csv", dtype={"heldout_lineage": str})
rows, checks = [], []
for L in HOLDOUTS:
    md_ = pd.read_csv(SPLITS / f"heldout_{L}" / "MULTIDRUG.csv", dtype={"New_ID": str, "Lineage": str}
                      ).set_index("New_ID")
    for d in DRUGS:
        lab = ph[d][ph[d].isin(["R", "S"])]
        role = pd.Series(roles(lab.index, L), index=lab.index)
        rec = dict(drug=d, abbr=ABBR[d], set="trained" if d in TRAINED else "extra", heldout=L)
        for cohort, mask in (("", np.ones(len(lab), bool)), ("_genotyped", lab.index.isin(GENO))):
            for r_ in ("train", "test"):
                for cl in ("R", "S"):
                    rec[f"{r_}_{cl}{cohort}"] = int(((role == r_) & (lab == cl) & mask).sum())
            rec[f"excluded{cohort}"] = int(((role == "excluded") & mask).sum())
        rec["feasible"] = min(rec[k] for k in ("train_R", "train_S", "test_R", "test_S")) >= MIN_CLASS
        rec["feasible_genotyped"] = min(rec[f"{k}_genotyped"] for k in
                                        ("train_R", "train_S", "test_R", "test_S")) >= MIN_CLASS
        rec["train_or_test_not_genotyped"] = int((role[~lab.index.isin(GENO)] != "excluded").sum())
        rows.append(rec)
        if d not in TRAINED:
            continue
        # (a) summary.csv
        s = summary[(summary.drug == d) & (summary.heldout_lineage == L)].iloc[0]
        ok_sum = all(int(s[k]) == rec[k] for k in ("train_R", "train_S", "test_R", "test_S", "excluded")) \
            and bool(s.feasible) == rec["feasible"]
        # (b) the per-drug split file, when one was written
        f = SPLITS / f"heldout_{L}" / f"{d}.csv"
        ok_file = None
        if f.exists():
            sp = pd.read_csv(f, dtype={"New_ID": str}).set_index("New_ID")
            got = {f"{r_}_{cl}": int(((sp.role == r_) & (sp.R == (cl == "R"))).sum())
                   for r_ in ("train", "test") for cl in ("R", "S")}
            ok_file = bool(all(got[k] == rec[k] for k in got) and
                           (sp.role.reindex(role.index) == role).all())
        # (c) MULTIDRUG.csv: roles and labels for the isolates it holds
        m = md_.reindex(lab.index).dropna(subset=["role"])
        ok_md = (m.role == role.reindex(m.index)).all() and \
            ((m[d] == 1) == (lab.reindex(m.index) == "R")).all() and len(m) == len(lab)
        checks.append(dict(drug=d, heldout=L, summary_matches=ok_sum,
                           split_file=("absent (infeasible)" if ok_file is None else ok_file),
                           multidrug_matches=bool(ok_md)))
hold = pd.DataFrame(rows)
hold.to_csv(OUT / "holdout_counts.csv", index=False)
chk = pd.DataFrame(checks)
chk.to_csv(OUT / "split_checks.csv", index=False)
print("summary.csv matches recomputation:", chk.summary_matches.all(), f"({len(chk)} cells)")
print("per-drug split files match:", chk.split_file.map(lambda v: v is True).sum(), "of",
      (chk.split_file != "absent (infeasible)").sum(), "written")
print("MULTIDRUG.csv matches:", chk.multidrug_matches.all())
print("labelled isolates in train/test with no genotype:", hold.train_or_test_not_genotyped.sum())
print("cells whose feasibility changes on the genotyped cohort:",
      hold[hold.feasible != hold.feasible_genotyped][["abbr", "heldout"]].values.tolist())
'''))

add(code(r'''
# heldout_2_match is a second lineage-2 split written for the stacked-CNN fan-out
# (models/drugfusion/auto/cnn_fanout.sh); compare it with heldout_2
for d in ["ISONIAZID", "LEVOFLOXACIN"]:
    a = pd.read_csv(SPLITS / "heldout_2_match" / f"{d}.csv", dtype={"New_ID": str}).set_index("New_ID")
    b = pd.read_csv(SPLITS / "heldout_2" / "MULTIDRUG.csv", dtype={"New_ID": str}).set_index("New_ID")
    b = b.reindex(a.index)
    print(f"{ABBR[d]:5s} heldout_2_match rows {len(a):,}; roles equal to heldout_2: "
          f"{(a.role == b.role).mean():.4f}; folds equal to MULTIDRUG folds: {(a.fold == b.fold).mean():.4f}")
'''))

add(code(r'''
view = hold[hold.heldout.isin(["2", "4"])].pivot_table(
    index=["set", "abbr"], columns="heldout",
    values=["test_R_genotyped", "test_S_genotyped", "train_R_genotyped", "train_S_genotyped"],
    aggfunc="first")
view = view.reindex(columns=sorted(view.columns, key=lambda c: (c[1], c[0])))
view.columns = [f"L{h} {k.replace('_genotyped', '')}" for k, h in view.columns]
view.loc[[("trained", ABBR[d]) for d in TRAINED] + [("extra", ABBR[d]) for d in EXTRA]]
'''))

add(md("""
The figure shows TEST R and S per drug for each holdout, genotyped cohort. The dashed line is
the per-class minimum a cell must clear in both train and test to be scored.
"""))

add(code(r'''
fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.6), sharey=True, sharex=True)
order = DRUGS[::-1]
y = np.arange(len(order))
for ax, L in zip(axes, HOLDOUTS):
    h = hold[hold.heldout == L].set_index("drug").loc[order]
    ax.barh(y + 0.2, h.test_R_genotyped.clip(lower=0.8), height=0.4, color=COL_R, label="resistant")
    ax.barh(y - 0.2, h.test_S_genotyped.clip(lower=0.8), height=0.4, color=COL_S, label="susceptible")
    ax.axvline(MIN_CLASS, color=N["muted"], lw=0.8, ls="--", label=f"per-class minimum ({MIN_CLASS})")
    for yi, f in enumerate(h.feasible_genotyped):
        if not f:
            ax.text(1.1e4, yi, "infeasible", va="center", ha="right", fontsize=6, color=N["muted"])
    ax.axhline(len(EXTRA) - 0.5, color=N["grid"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1.5e4)
    ax.set_title(f"held-out lineage {L}", loc="left")
    ax.set_xlabel("TEST isolates (log scale)")
axes[0].set_yticks(y)
axes[0].set_yticklabels([ABBR[d] for d in order])
axes[0].legend(loc="lower left", fontsize=6.5, bbox_to_anchor=(0, -0.32), ncol=3)
fig.suptitle("TEST labels per drug and held-out lineage, genotyped cohort", x=0.07, ha="left")
save(fig, "fig_holdout_test_counts")
plt.show()
'''))

add(code(r'''
f = hold[hold.set == "trained"].pivot(index="abbr", columns="heldout", values="feasible_genotyped")
print("feasible trained drugs per holdout:", {L: int(f[L].sum()) for L in HOLDOUTS})
x = hold[(hold.set == "extra")].pivot(index="abbr", columns="heldout", values="feasible_genotyped")
print("feasible extra drugs per holdout:", {L: list(x.index[x[L]]) for L in HOLDOUTS})
for L in ["2", "4"]:
    h = hold[(hold.heldout == L)].set_index("abbr")
    print(f"L{L} TEST R/S:", ", ".join(f"{a} {r}/{s}" for a, r, s in
          zip(h.index, h.test_R_genotyped, h.test_S_genotyped)))
'''))

add(md("""
Read-out: all 44 `summary.csv` cells, all 30 per-drug split files and every `MULTIDRUG.csv`
role and label agree with the recomputation. No labelled isolate without a genotype is in
train or TEST (none has a lineage call), so the train/test counts in `summary.csv` are exactly
what the models read; only its `excluded` column also counts the non-genotyped isolates.
L2 and L4 are feasible for ten trained drugs each and L1 and L3 for five (EMB, INH, PZA, RIF,
STR); LEVO fails everywhere. Of the extras, only OFX and RFB clear the rule, on L2 and L4.
`heldout_2_match` is heldout_2's multi-drug roles and folds written out per drug.
"""))

# ---------------------------------------------------------------------------
add(md("""
## 3. Lineage composition

Isolates per top-level lineage call (Sai's calls, the ones that define the holdouts), then the
resistant fraction per drug and lineage. Calls other than a single major lineage 1-4 (mixed
calls such as `1,4`, lineage 5-7, animal lineages) are pooled as *other*.
"""))

add(code(r'''
def group(v):
    return v if v in HOLDOUTS else ("none" if pd.isna(v) else "other")

lg_all = pd.Series([group(v) for v in lin.reindex(ph.index)], index=ph.index)
lg_geno = lg_all.reindex(GENO).fillna("none")
comp = pd.DataFrame({"phenotyped": lg_all.value_counts(), "genotyped": lg_geno.value_counts()}
                    ).reindex(HOLDOUTS + ["other", "none"]).fillna(0).astype(int)
comp["pct_genotyped"] = (100 * comp.genotyped / comp.genotyped.sum()).round(1)
detail = lin.reindex(GENO).value_counts()
comp.index.name = "lineage"
comp.to_csv(OUT / "lineage_composition.csv")
print(comp)
print("\n'other' breakdown (genotyped):", detail[~detail.index.isin(HOLDOUTS)].to_dict())

# consistency check against the TB-Profiler barcode calls in data_snapshot (a different caller)
snap = pd.read_csv(ROOT.parent / "data" / "data_snapshot" / "lineage" / "lineage_calls.csv",
                   dtype=str).set_index("New_ID")
lvl1 = snap.level1.str.replace("lineage", "", regex=False).where(snap.status == "ok")
both = pd.DataFrame({"sai": lin.reindex(GENO), "tbprofiler": lvl1.reindex(GENO)}).dropna()
maj = both[both.sai.isin(HOLDOUTS)]
print(f"\nagreement with TB-Profiler barcode level 1 on single major calls: "
      f"{(maj.sai == maj.tbprofiler).mean():.4f} of {len(maj):,}")
pd.crosstab(both.sai.map(group), both.tbprofiler.map(lambda v: v if v in HOLDOUTS else "other"))
'''))

add(code(r'''
rows = []
for d in DRUGS:
    lab = ph[d].reindex(GENO)
    for L in HOLDOUTS + ["other", "none"]:
        m = lg_geno == L
        r, s = int(((lab == "R") & m).sum()), int(((lab == "S") & m).sum())
        rows.append(dict(drug=d, abbr=ABBR[d], lineage=L, R=r, S=s,
                         pct_R=round(100 * r / (r + s), 1) if r + s else np.nan))
lbd = pd.DataFrame(rows)
lbd.to_csv(OUT / "lineage_by_drug.csv", index=False)
lbd.pivot(index="abbr", columns="lineage", values="pct_R").reindex(
    [ABBR[d] for d in DRUGS])[HOLDOUTS + ["other"]]
'''))

add(code(r'''
P = lbd.pivot(index="abbr", columns="lineage", values="pct_R").reindex([ABBR[d] for d in DRUGS])[HOLDOUTS]
NN = (lbd.assign(n=lbd.R + lbd.S).pivot(index="abbr", columns="lineage", values="n")
      .reindex([ABBR[d] for d in DRUGS])[HOLDOUTS])
fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
shade = ps.ramp(N["ink"], 5)
a0.bar(range(6), comp.genotyped.values, color=shade[:4] + [N["muted"], N["grid"]])
for i, v in enumerate(comp.genotyped.values):
    a0.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7, color=N["ink2"])
a0.set_xticks(range(6))
a0.set_xticklabels([f"L{L}" for L in HOLDOUTS] + ["other", "no call"])
a0.set_ylabel("genotyped isolates")
a0.set_title("Isolates per lineage call", loc="left")
im = a1.imshow(P.values, cmap=GREYS, vmin=0, vmax=100, aspect="auto")
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        v, n = P.values[i, j], NN.values[i, j]
        if np.isfinite(v):
            a1.text(j, i, f"{v:.0f}% (n={n:,})", ha="center", va="center", fontsize=6,
                    color=N["surface"] if v > 55 else N["ink"])
a1.set_xticks(range(4))
a1.set_xticklabels([f"L{L}" for L in HOLDOUTS])
a1.set_yticks(range(len(P)))
a1.set_yticklabels(P.index)
a1.set_title("Resistant fraction by drug and lineage, genotyped cohort", loc="left")
fig.colorbar(im, ax=a1, label="% resistant", shrink=0.7)
fig.tight_layout()
save(fig, "fig_lineage_composition")
plt.show()
'''))

add(code(r'''
g = comp.genotyped
print(f"lineage 4 {g['4']:,} ({comp.pct_genotyped['4']}%), 2 {g['2']:,}, 3 {g['3']:,}, 1 {g['1']:,}, "
      f"other {g['other']:,}, no call {g['none']:,}")
for d in ["ISONIAZID", "RIFAMPICIN", "MOXIFLOXACIN", "AMIKACIN"]:
    print(ABBR[d], {L: P.loc[ABBR[d], L] for L in HOLDOUTS})
'''))

add(md("""
Read-out: lineage 4 is 9,585 isolates (53.4%), lineage 2 3,619 (20.2%), lineage 3 2,819 (15.7%)
and lineage 1 1,637 (9.1%); 281 carry another or mixed call and one genotyped isolate has
none. Sai's calls agree with the TB-Profiler barcode on 99.98% of 17,657 single major calls.
Lineage 2 has the highest resistant fraction for INH (56.6%), RIF (52.1%), STR (53.9%),
EMB (37.4%) and PZA (30.4%), against 15–31% in lineage 4; AMK (lineage 3, 35.3%) and ETO
(lineage 1, 45.8%) peak elsewhere. Holding out a lineage therefore also moves the class balance
between train and TEST.
"""))

# ---------------------------------------------------------------------------
add(md("""
## 4. Modality coverage

Each input modality, its source, and how much of the 19 loci and the genotyped cohort it
covers. The final model (LocusFusion v5_fixed) is a per-drug specialist, so the per-drug
coverage table below is what each specialist actually reads; the 19-locus union is the
multi-drug view.
"""))

add(code(r'''
from Bio import SeqIO

def fasta_ids(path):
    return pd.Index([r.id for r in SeqIO.parse(str(path), "fasta")])

reg_dir = Path(paths.REAL_REGULATORY_DIR)
reg_loci = [l for l in LOCI_19 if (reg_dir / f"{l}.fasta").exists()]
reg_cov = {l: fasta_ids(reg_dir / f"{l}.fasta").isin(GENO).sum() / 1.0 for l in reg_loci}
# a window listed for a drug but with no FASTA on disk is silently skipped by the tokenizer
reg_listed = sorted({r for d in TRAINED for r in DRUG_TO_REGULATORY.get(d, []) if r in LOCI_19})
reg_used = [r for r in reg_listed if r in reg_loci]
af = json.load(open(ROOT / "modalities" / "structure" / "alphafold" / "manifest.json"))
af_ok = [l for l in LOCI_19 if l in af and af[l]["status"] == "ok"]
dist = np.load(ROOT / "modalities" / "structure" / "binding_sites" / "distances.npz")
pairs = [k.split("|") for k in dist.files]
gi = np.load(paths.GI_PARSED / "gi_loci.npz")
gi_ok = [l for i, l in enumerate(gi["loci"]) if np.isfinite(gi["gi1"][i]).any()]
kinds = dict(zip(meta["loci"], meta["locus_kind"]))
coding = [l for l in LOCI_19 if kinds[l] == "protein"]
n_occ = z["n_occ"]                                      # (isolates, 19) changed columns
print("regulatory windows on disk among the 19:", len(reg_loci), "| read by some drug:", len(reg_used),
      "| on disk, not read:", sorted(set(reg_loci) - set(reg_used)),
      "| listed, no file:", sorted(set(reg_listed) - set(reg_loci)))
assert set(reg_used) == set(meta["regulatory"]), meta["regulatory"]
print("isolates per window file found in the genotyped cohort (min):",
      int(min(reg_cov.values())), "of", len(GENO))
print("AlphaFold ok:", len(af_ok), "| mean pLDDT range:",
      min(af[l]["mean_plddt"] for l in af_ok), "-", max(af[l]["mean_plddt"] for l in af_ok),
      "| mapped fraction min:", min(af[l]["mapped_frac"] for l in af_ok))
print("binding-site distance pairs:", len(pairs), "over", len({d for d, _ in pairs}), "drugs and",
      len({l for _, l in pairs}), "loci")
print("GI loci with a measured row:", len(gi_ok), "missing:", sorted(set(LOCI_19) - set(gi_ok)))
'''))

add(code(r'''
G = len(GENO)
mods = [
    dict(modality="DNA (gene body)", representation="changed base vs H37Rv, A C T G - N one-hot",
         source="Sai's aligned gene MSAs (project_data_curation/genomic_data/aligned)",
         loci_covered=len(LOCI_19), isolates_covered=G, used_by="LF, DF, stacked CNN, LASSO",
         figure="fig_dna_representation, fig_dna_characteristics"),
    dict(modality="regulatory (promoter windows)", representation="changed base in a WHO Table-22 window, start-codon anchored",
         source="built here from the BIG-TB VCFs (modalities/regulatory/msa)",
         loci_covered=len(reg_used), isolates_covered=int(min(reg_cov.values())), used_by="LF, DF, stacked CNN (19reg)",
         figure="fig_regulatory_representation"),
    dict(modality="protein (residue one-hot)", representation="residue the isolate's codon reads, 23-way one-hot",
         source="translated from the DNA on the H37Rv codon grid", loci_covered=len(coding),
         isolates_covered=G, used_by="LF, DF", figure="fig_protein_representation"),
    dict(modality="biophysical", representation="MW / pI / hydrophobicity and the delta from H37Rv",
         source="residue property table (modalities/biochem.py)", loci_covered=len(coding),
         isolates_covered=G, used_by="LF, DF", figure="fig_biophysical_representation, fig_biophysical_distribution"),
    dict(modality="structure / site proximity", representation="exp(-d/10 A) from the token to the drug's binding site",
         source="AlphaFold DB models + literature binding sites (modalities/structure)",
         loci_covered=len({l for _, l in pairs}), isolates_covered=G, used_by="LF (v5_fixed); DF single-distance arm",
         figure="fig_structure_representation"),
    dict(modality="gene interaction", representation="Kresse 2026 GI score per locus pair",
         source="Kresse et al. 2026 Supp. Table 3", loci_covered=len(gi_ok), isolates_covered=G,
         used_by="DF arm A4 only", figure="fig_gi_sample"),
    dict(modality="drug features", representation="64-dim drug vector (targets, class, chemistry)",
         source="WHO Table 21 + PubChem (models/drugfusion/features.py)", loci_covered=np.nan,
         isolates_covered=np.nan, used_by="DF only", figure="(drug notebook)"),
    dict(modality="lineage", representation="top-level lineage call",
         source="Sai's lineage calls (BIG_TB_isolates_with_lineages.csv)", loci_covered=np.nan,
         isolates_covered=int(lin.index.isin(GENO).sum()), used_by="splits only, never a feature",
         figure="fig_phylogenetics_representation"),
]
cov = pd.DataFrame(mods)
cov["loci_of_19"] = cov.loci_covered.map(lambda v: "" if pd.isna(v) else f"{int(v)}/19")
cov["pct_isolates"] = (100 * cov.isolates_covered / G).round(2)
cov.to_csv(OUT / "modality_coverage.csv", index=False)
cov[["modality", "loci_of_19", "pct_isolates", "used_by", "source"]]
'''))

add(code(r'''
rows = []
for d in DRUGS:
    own = list(tb.DRUG_TO_LOCI.get(d, EXTRA_DRUG_TO_LOCI.get(d, [])))
    rows.append(dict(drug=d, abbr=ABBR[d], set="trained" if d in TRAINED else "extra",
                     gene_loci_read=19, own_resistance_loci=" ".join(own),
                     regulatory_windows=" ".join(r for r in DRUG_TO_REGULATORY.get(d, []) if r in reg_used),
                     site_distance_loci=" ".join(l for dd, l in pairs if dd == d),
                     own_loci_with_gi=" ".join(l for l in own if l in gi_ok)))
cbd = pd.DataFrame(rows)
cbd.to_csv(OUT / "modality_coverage_by_drug.csv", index=False)
cbd
'''))

add(code(r'''
figdir = ROOT / "outputs" / "results" / "figures" / "modalities"
import datetime as _dt
pd.DataFrame([(p.name, _dt.date.fromtimestamp(p.stat().st_mtime).isoformat())
              for p in sorted(figdir.glob("*.png"))], columns=["existing modality figure", "written"])
'''))

add(md("""
Read-out: DNA, protein and biophysical channels cover every genotyped isolate; protein and
biophysical exist on the 17 protein-coding loci only (rrs and rrl are rRNA), where all 17
AlphaFold models map every codon (mean pLDDT 88–97). Promoter windows are read for 17 loci:
18 window files exist among the 19 loci, but no drug reads fabG1's, and the EMB list names an
embB window that has no file, so EMB reads embC and embA only. Site proximity covers 25
(drug, locus) pairs on 13 loci for the 11 trained drugs and none of the extras. GI scores
exist for 15 of 19 loci (no eis, ethR, rrl, rrs) and feed only a DrugFusion arm. The existing
modality figures in `outputs/results/figures/modalities/` were written after their inputs last
changed, so they are referenced rather than regenerated.
"""))

# ---------------------------------------------------------------------------
add(md("""
## 5. Variant landscape per locus

Per locus, the number of distinct variants and the share of genotyped isolates carrying at
least one. A variant is an (alignment column, base) pair that differs from H37Rv, where the
base is A, C, G, T or a gap; uncalled bases are not variants and are counted separately.
Synonymous changes are included here. The last two columns are the tokenised view the model
reads (synonymous changes dropped, uncalled bases kept, 16 slots per locus).
"""))

add(code(r'''
from modalities.sequences import load_sequence_df, reference_row

CALLED = np.zeros(256, bool)
for b in b"ACGT-":
    CALLED[b] = True

def landscape(seq_dir, locus, ids):
    ref = reference_row(seq_dir, locus)
    df, found = load_sequence_df(seq_dir, [locus])
    s = df[locus].reindex(ids)
    present = s.notna().values
    w = len(ref)
    M = np.full((len(ids), w), ord("-"), np.uint8)
    for i, seq in enumerate(s.values):
        if isinstance(seq, str):
            b = np.frombuffer(seq.upper().encode()[:w], np.uint8)
            M[i, :len(b)] = b
    R = np.frombuffer(ref.encode(), np.uint8)
    called = CALLED[M]
    var = called & (M != R[None, :])
    pairs_ = np.unique(np.stack([np.nonzero(var)[1], M[var]], 1), axis=0, return_counts=True)
    return dict(columns=w, isolates_with_seq=int(present.sum()),
                distinct_variants=int(len(pairs_[0])),
                singleton_variants=int((pairs_[1] == 1).sum()),
                pct_isolates_any_variant=round(100 * var[present].any(1).mean(), 2),
                pct_isolates_any_uncalled=round(100 * (~called[present]).any(1).mean(), 2),
                median_variants_per_isolate=float(np.median(var[present].sum(1))))

rows = []
for li, locus in enumerate(LOCI_19):
    r = dict(locus=locus, kind=kinds[locus])
    r.update({f"gene_{k}": v for k, v in landscape(GENO_DIR, locus, GENO).items()})
    if locus in reg_loci:
        r.update({f"promoter_{k}": v for k, v in landscape(reg_dir, locus, GENO).items()})
    r["token_pct_isolates_any"] = round(100 * (n_occ[:, li] > 0).mean(), 2)
    r["token_pct_isolates_over_cap"] = round(100 * (n_occ[:, li] > 16).mean(), 2)
    rows.append(r)
    print(f"{locus:6s} done", flush=True)
var = pd.DataFrame(rows)
var.to_csv(OUT / "variant_landscape.csv", index=False)
var[["locus", "kind", "gene_columns", "gene_distinct_variants", "gene_singleton_variants",
     "gene_pct_isolates_any_variant", "gene_pct_isolates_any_uncalled", "promoter_distinct_variants",
     "promoter_pct_isolates_any_variant", "token_pct_isolates_any", "token_pct_isolates_over_cap"]]
'''))

add(code(r'''
v = var.iloc[::-1]
y = np.arange(len(v))
fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
a0.barh(y + 0.2, v.gene_distinct_variants, height=0.4, color=ps.MODALITY["dna"], label="gene body")
a0.barh(y - 0.2, v.promoter_distinct_variants.fillna(0), height=0.4, color=ps.MODALITY["regulatory"],
        label="promoter window")
a0.set_xscale("log")
a0.set_xlabel("distinct variants (log scale)")
a0.set_title("Distinct variants per locus", loc="left")
a1.barh(y + 0.2, v.gene_pct_isolates_any_variant, height=0.4, color=ps.MODALITY["dna"], label="gene body")
a1.barh(y - 0.2, v.promoter_pct_isolates_any_variant.fillna(0), height=0.4,
        color=ps.MODALITY["regulatory"], label="promoter window")
a1.set_xlim(0, 100)
a1.set_xlabel("% of genotyped isolates with at least one variant")
a1.set_title("Isolates carrying a variant per locus", loc="left")
a0.set_yticks(y)
a0.set_yticklabels(v.locus, fontstyle="italic")
fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "fig_variant_landscape")
plt.show()
'''))

add(code(r'''
print(f"distinct gene-body variants over 19 loci: {var.gene_distinct_variants.sum():,} "
      f"({var.gene_singleton_variants.sum() / var.gene_distinct_variants.sum():.0%} singletons)")
print(f"distinct promoter variants over {len(reg_loci)} window files: {int(var.promoter_distinct_variants.sum()):,}")
top = var.nlargest(4, "gene_pct_isolates_any_variant")
print("most often varied:", ", ".join(f"{l} {p}%" for l, p in zip(top.locus, top.gene_pct_isolates_any_variant)))
low = var.nsmallest(4, "gene_pct_isolates_any_variant")
print("least often varied:", ", ".join(f"{l} {p}%" for l, p in zip(low.locus, low.gene_pct_isolates_any_variant)))
print("loci with any isolate over the 16-token cap:",
      ", ".join(f"{l} {p}%" for l, p in zip(var.locus, var.token_pct_isolates_over_cap) if p > 0))
'''))

add(md("""
Read-out: 17,241 distinct gene-body variants over the 19 loci (34% seen in one isolate only)
and 2,655 in the promoter windows. katG (3,088), ethA (2,449), eis (1,656), pncA (1,608) and gid
(1,515) carry the most distinct variants. gyrA and tlyA differ from H37Rv in 99.97% of isolates
and embC in 98.6%, while ethR, inhA and eis vary in under 9%. The rpsL promoter window differs
from H37Rv in 99% of isolates. The 16-token cap truncates at most
1.4% of isolates at any locus (rrl), and under 0.7% everywhere outside rrs and rrl.
"""))

# ---------------------------------------------------------------------------
add(md("""
## Caveats

- **Two cohorts.** `summary.csv` and the split files count every phenotyped isolate. Models read
  only the 17,942 genotyped isolates; in train and TEST the two coincide (no lineage call
  without a genotype), so only the `excluded` column differs.
- **Lineage source.** Composition and holdouts use Sai's calls (`BIG_TB_isolates_with_lineages.csv`).
  The TB-Profiler barcode calls in `data_snapshot/lineage/` are a different caller, shown only as
  an agreement check.
- **Extra drugs.** The six extras have no split files; their holdout counts are recomputed with
  the split builder's rule. They are reported as data, not scored here.
- **LEVO.** Fails the 50-per-class rule on every holdout and is dropped from every macro score,
  although the multi-drug runners still score it on L2 TEST (24 R / 105 S).
- **Variant definition.** Distinct variants are per alignment column and base, so an indel that
  spans several columns counts once per column; insertion columns (H37Rv gap) count as variants.
- **Promoter windows.** 18 window files exist among the 19 loci; models read 17. embB has no
  window (EMB's list names one, the tokenizer skips it) and fabG1's window is read by no drug.
- **Modality figures** were not regenerated (inputs unchanged since they were written);
  `fig_gi_sample` reads a bounded sample of the GI sheet, not the parsed matrix the model uses,
  and `fig_phylogenetics_representation` draws lineages in the LocusFusion copper.
"""))

nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
(HERE / "data_analysis.ipynb").write_text(json.dumps(nb, indent=1))
print(f"wrote {HERE / 'data_analysis.ipynb'} ({len(CELLS)} cells)")
