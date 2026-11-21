"""Score every finished DrugFusion cell against A3 and write a status report.

    python -m models.drugfusion.auto.score_cells [out.md]

Exists so the overnight chain leaves something readable behind: a paired
Wilcoxon over the (fold, drug) cells for each run against `df_I_A3_L2`, the
baseline every ablation was defined against, plus a list of what is still
running. LEVOFLOXACIN is excluded throughout -- it has no feasible cell.

Uses the notebook's own helpers, lifted out of `make_results.SETUP`, so the
pairing convention here cannot drift from the figures.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

BASE = "df_I_A3_L2"
LABELS = {
    "df_Z_NODIST_L2": "no distance channels (canonical)",
    "df_Z_NOKEYNORM_L2": "no keyed summary norm",
    "df_Z_SHAREDENC_L2": "shared locus encoder",
    "df_Z_CODEBOOK_L2": "codebook null token",
    "df_Z_LEAN_L2": "lean: nodist + shared enc + no keyed norm",
    "df_A5_ec_L2": "A5 locus prior (co-resistance attack)",
    "df_A4_gi1_L2": "A4 with the Kresse GI matrix",
    "df_A4_zero_L2": "A4 with the bias zeroed (control)",
    "df_X_MINF_A3_L2": "genes_min_frac, no encoder, width 32",
    "df_A3_1dist_L2": "one distance channel",
}


def helpers():
    """Exec the SETUP block of make_results so we share its exact conventions."""
    src = (ROOT / "models" / "drugfusion" / "make_results.py").read_text().splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith("SETUP = "))
    end = next(i for i in range(start + 1, len(src)) if src[i].rstrip() == "'''")
    ns = {}
    exec(compile("\n".join(src[start + 1:end]), "setup", "exec"), ns)
    return ns


def main(out_path=None):
    ns = helpers()
    load, fold_cells = ns["load"], ns["fold_cells"]
    from scipy.stats import wilcoxon

    base_cells, base = fold_cells(BASE), load(BASE)
    lines = ["# DrugFusion overnight status", ""]
    lines.append(subprocess.run(["date", "-Is"], capture_output=True,
                                text=True).stdout.strip())
    lines += ["", f"Baseline `{BASE}`: CV {base['cv_auc_mean']:.4f} "
                  f"± {base['cv_auc_std']:.4f}, TEST {base['test_macro_auc']:.4f}",
              "", "Paired exact Wilcoxon over the (fold, drug) cells, "
                  "LEVOFLOXACIN excluded. Run-to-run drift is ~0.002, so |HL| "
                  "below that is a tie.", "",
              "| run | what | CV | TEST | Δ vs A3 | HL | p | cells |",
              "|---|---|---|---|---|---|---|---|"]

    done, pending = [], []
    for run, label in LABELS.items():
        r = load(run)
        if r is None:
            pending.append((run, label))
            continue
        cells = fold_cells(run)
        row = [f"`{run}`", label, f"{r['cv_auc_mean']:.4f}",
               f"{r['test_macro_auc']:.4f}"]
        if cells and base_cells:
            ks = sorted(set(cells) & set(base_cells))
            if len(ks) >= 6:
                a = np.array([base_cells[k] for k in ks])
                b = np.array([cells[k] for k in ks])
                d = b - a
                p = wilcoxon(b, a, alternative="two-sided",
                             zero_method="wilcox").pvalue
                w = sorted((d[i] + d[j]) / 2 for i in range(len(d))
                           for j in range(i, len(d)))
                row += [f"{d.mean():+.4f}", f"{np.median(w):+.4f}",
                        f"{p:.3g}", str(len(ks))]
            else:
                row += ["-", "-", "-", str(len(ks))]
        else:
            row += ["-", "-", "-", "-"]
        done.append("| " + " | ".join(row) + " |")
    lines += done or ["| (nothing finished yet) | | | | | | | |"]

    if pending:
        lines += ["", "## Not finished", ""]
        lines += [f"- `{r}` — {l}" for r, l in pending]

    try:
        q = subprocess.run(["squeue", "-u", "jacksonmicha_umass_edu", "-h",
                            "-o", "%i %j %T %M"], capture_output=True, text=True).stdout
        mine = [l for l in q.splitlines()
                if any(k in l for k in ("df_", "cnn19", "lasso19"))]
        lines += ["", "## Still in the queue", "", "```"] + (mine or ["(none)"]) + ["```"]
    except Exception as e:                                   # noqa: BLE001
        lines += ["", f"(could not read the queue: {e})"]

    text = "\n".join(lines) + "\n"
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
