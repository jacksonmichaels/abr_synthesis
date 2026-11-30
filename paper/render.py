"""Render tables and statistics from scores_long.csv ONLY.

    python paper/render.py           # from the slim root; seconds, login-node safe

Writes paper/tables/ (CSV + LaTeX) and paper/stats/ (CSV). Never hand-edit them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER.parent))
from common import multiplicity as mc          # the repo's one Holm implementation

MAIN = "LF"
ORDER = ["LF", "LF-multi", "DF", "GF-19r", "GF-genome", "CNN-19", "CNN-19reg", "LASSO-19"]


def model_order(models):
    return [m for m in ORDER if m in models] + sorted(set(models) - set(ORDER))


def cv_cells(S, model, h):
    """{(fold, drug): AUC} over the per-drug CV cells (MACRO rows excluded)."""
    x = S[(S.model == model) & (S.holdout == h) & S.split.str.startswith("cv_fold")
          & (S.drug != "MACRO")]
    return {(int(r.split[-1]), r.drug): r.value for r in x.itertuples()}, \
           {(int(r.split[-1]), r.drug): (r.n_R, r.n_S) for r in x.itertuples()}


def wilcoxon_pair(A, B):
    """(n, mean A-B, Hodges-Lehmann, p, wins A>B, method). Exact paired Wilcoxon
    over shared (fold, drug) cells; HL = median of Walsh averages. Same rule as
    `wilcoxon_pair` in models/drugfusion/make_results.py (which lives inside a
    notebook-source string and cannot be imported), with method='exact' explicit."""
    from scipy.stats import wilcoxon
    ks = sorted(k for k in set(A) & set(B) if np.isfinite(A[k]) and np.isfinite(B[k]))
    if len(ks) < 6:
        return None
    xa = np.array([A[k] for k in ks]); xb = np.array([B[k] for k in ks])
    d = xa - xb
    method = "exact"
    try:
        p = wilcoxon(xa, xb, alternative="two-sided", zero_method="wilcox",
                     method="exact").pvalue
    except Exception:                       # zeros/ties make 'exact' unavailable
        method = "approx"
        p = wilcoxon(xa, xb, alternative="two-sided", zero_method="wilcox",
                     method="approx").pvalue
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))])
    return len(ks), float(d.mean()), float(np.median(walsh)), float(p), int((d > 0).sum()), method


def fmt_cv(m, s):
    return f"{m:.4f} ± {s:.4f}" if np.isfinite(s) else f"{m:.4f}"


def fmt_test(v, lo, hi):
    return f"{v:.4f} [{lo:.4f}, {hi:.4f}]" if np.isfinite(lo) else f"{v:.4f}"


def latex(df, caption, label):
    cols = list(df.columns)
    out = ["\\begin{table}[t]", "\\centering", "\\small",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", "\\toprule",
           " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = [str(v).replace("±", "$\\pm$").replace("_", "\\_") for v in r.values]
        if r.iloc[0] == "MACRO":
            out.append("\\midrule")
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out) + "\n"


def main():
    S = pd.read_csv(PAPER / "scores_long.csv")
    tdir, sdir = PAPER / "tables", PAPER / "stats"
    tdir.mkdir(exist_ok=True); sdir.mkdir(exist_ok=True)
    stats_rows = []
    for h in sorted(S.holdout.unique()):
        H = S[S.holdout == h]
        models = model_order(H.model.unique())
        drugs = sorted(set(H.drug) - {"MACRO"}) + ["MACRO"]
        cv = H[H.split.str.startswith("cv_fold")]
        g = cv.groupby(["model", "drug"]).value
        cv_mean, cv_sd = g.mean(), g.std(ddof=1)          # sd across the 5 folds
        te = H[H.split == "test"].set_index(["model", "drug"])
        long, cvt, tet = [], {"drug": drugs}, {"drug": drugs}
        for m in models:
            cvt[m], tet[m] = [], []
            for d in drugs:
                mu, sd = cv_mean.get((m, d), np.nan), cv_sd.get((m, d), np.nan)
                t = te.loc[(m, d)] if (m, d) in te.index else None
                tv, lo, hi = (t.value, t.ci_lo, t.ci_hi) if t is not None else (np.nan,) * 3
                cvt[m].append(fmt_cv(mu, sd)); tet[m].append(fmt_test(tv, lo, hi))
                long.append(dict(holdout=h, model=m, drug=d, cv_mean=mu, cv_sd=sd,
                                 test_auc=tv, test_ci_lo=lo, test_ci_hi=hi))
        pd.DataFrame(long).to_csv(tdir / f"scores_L{h}.csv", index=False, float_format="%.4f")
        cvt, tet = pd.DataFrame(cvt), pd.DataFrame(tet)
        cvt.to_csv(tdir / f"cv_L{h}.csv", index=False)
        tet.to_csv(tdir / f"test_L{h}.csv", index=False)
        (tdir / f"cv_L{h}.tex").write_text(latex(
            cvt, f"CV AUC (mean $\\pm$ sd across 5 folds), held-out lineage {h}. "
                 f"MACRO = per-fold mean over the {len(drugs) - 1} drugs.", f"tab:cv_L{h}"))
        (tdir / f"test_L{h}.tex").write_text(latex(
            tet, f"TEST AUC with 95\\% bootstrap CI over isolates, held-out lineage {h}. "
                 f"Models without saved test predictions have no CI.", f"tab:test_L{h}"))
        mac = pd.DataFrame([r for r in long if r["drug"] == "MACRO"])
        mac.to_csv(tdir / f"macro_L{h}.csv", index=False, float_format="%.4f")

        # paired Wilcoxon, main vs each other model, Holm within the holdout
        if MAIN not in models:
            continue
        A, nA = cv_cells(S, MAIN, h)
        fam = []
        for m in models:
            if m == MAIN:
                continue
            B, nB = cv_cells(S, m, h)
            res = wilcoxon_pair(A, B)
            if res is None:
                continue
            shared = set(A) & set(B)
            comparable = [k for k in shared if pd.notna(nA[k][0]) and pd.notna(nB[k][0])]
            mism = [k for k in comparable if tuple(map(int, nA[k])) != tuple(map(int, nB[k]))]
            pairing = ("n_R/n_S match on all %d cells" % len(comparable) if comparable and not mism
                       else "MISMATCH on %d cells" % len(mism) if mism
                       else "no per-fold counts recorded (split file sha identical)")
            n, mean, hl, p, wins, meth = res
            fam.append(dict(holdout=h, a=MAIN, b=m, n_cells=n, mean_diff=mean, hl=hl,
                            wins_a=wins, p=p, method=meth, pairing=pairing))
        if fam:
            F = pd.DataFrame(fam)
            F["p_holm"] = mc.holm(F.p.to_numpy())
            stats_rows.append(F)
    if stats_rows:
        W = pd.concat(stats_rows, ignore_index=True)
        W.to_csv(sdir / "wilcoxon_cv_cells.csv", index=False, float_format="%.6g")
        print(W.to_string(index=False))
    for f in sorted(tdir.glob("macro_L*.csv")):
        print(f"\n{f.name}\n" + pd.read_csv(f).to_string(index=False))


if __name__ == "__main__":
    main()
