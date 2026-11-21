#!/bin/bash
# Rebuild every figure and notebook, and score whatever ablations have landed.
#
#   sbatch --dependency=afterany:<ids> -c 4 --mem=48G -t 04:00:00 \
#       --job-name=df_refresh job.sbatch bash models/drugfusion/auto/refresh_results.sh
#
# Runs as a SLURM job because the figure scripts load a trained checkpoint and
# the token cache. MPLBACKEND is deliberately NOT set (HANDOFF.md s10).
# Writes outputs/results/drugfusion/STATUS.md -- read that first.
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
STATUS=outputs/results/drugfusion/STATUS.md
echo "=== refresh_results $(date -Is) on $(hostname) ==="
which python && python --version

fail=0
run () { echo ""; echo "--- $1 ---"; shift
         if "$@"; then echo "[ok] $*"; else echo "[FAILED] $*" >&2; fail=1; fi; }

run "figures: architecture" bash models/drugfusion/arch/render.sh
run "figures: matrix map"   python -m models.drugfusion.arch.fig_map
run "make_results"        python -m models.drugfusion.make_results
run "execute results"     python -m jupyter nbconvert --to notebook --execute \
      --inplace --ExecutePreprocessor.timeout=3600 models/drugfusion/results.ipynb
run "make_run_summary"    python -m models.drugfusion.make_run_summary
run "execute run_summary" python -m jupyter nbconvert --to notebook --execute \
      --inplace --ExecutePreprocessor.timeout=3600 models/drugfusion/run_summary.ipynb

run "score ablations"     python -m models.drugfusion.auto.score_cells "$STATUS"

echo ""
if [[ $fail -ne 0 ]]; then echo "[FAILED] at least one step failed above"; fi
echo "status written to $STATUS"
echo "=== done $(date -Is) ==="
exit $fail
