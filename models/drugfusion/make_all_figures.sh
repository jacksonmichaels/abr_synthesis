#!/bin/bash
# Regenerate every DrugFusion figure and re-execute all three notebooks.
#
#   sbatch -p cpu -c 4 --mem=48G -t 04:00:00 --job-name=df_figs job.sbatch \
#       bash models/drugfusion/make_all_figures.sh
#
# Why a job and not the login node: every architecture figure loads a trained
# checkpoint and memory-maps the multi-drug token cache, and all three notebooks
# do the same through their modules. That is exactly the work AGENTS.md sends to
# the scheduler, and running it on the login node has been killing the session.
#
# Use `-p cpu`. `cpu-preempt` looks idle but does not schedule these: renders sat
# in PENDING (Priority) for ~40 minutes there with 20+ idle nodes, while the same
# job backfilled on `cpu` in under a minute.
#
# MPLBACKEND is deliberately NOT set. Forcing Agg makes plt.show() a no-op and
# strips the embedded figures out of the executed notebooks (HANDOFF.md s10).
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
echo "=== make_all_figures: $(hostname) $(date -Is) ==="
which python && python --version

fail=0
run () {                      # run <label> <command...>
  local label="$1"; shift
  echo ""
  echo "--- $label ---"
  if "$@"; then
    echo "[ok] $label"
  else
    echo "[FAILED] $label :: $*" >&2     # grep-able: a job can exit 0 after a failure
    fail=$((fail + 1))
  fi
}

# 1. the architecture figures, the notebook, and its verification.
#    render.sh runs the trace audit, all seven figure modules, regenerates
#    architecture.ipynb from make_architecture.py, executes it, then checks that
#    the executed notebook really contains its 11 figures.
run "architecture (figures + notebook + verify)" \
      bash models/drugfusion/arch/render.sh

# 2. the poster-sized matrix map: a file to zoom, deliberately not in a notebook
run "matrix map (poster)"  python -m models.drugfusion.arch.fig_map

# 3. the results notebook, regenerated from its generator then executed
run "make_results"         python -m models.drugfusion.make_results
run "execute results.ipynb" python -m jupyter nbconvert --to notebook \
      --execute --inplace --ExecutePreprocessor.timeout=3600 \
      models/drugfusion/results.ipynb

# 4. the run inventory
run "make_run_summary"     python -m models.drugfusion.make_run_summary
run "execute run_summary.ipynb" python -m jupyter nbconvert --to notebook \
      --execute --inplace --ExecutePreprocessor.timeout=3600 \
      models/drugfusion/run_summary.ipynb

echo ""
echo "=== figures in outputs/results/figures/drugfusion ==="
ls -la outputs/results/figures/drugfusion
echo "=== make_all_figures done $(date -Is), $fail step(s) FAILED ==="
exit "$fail"
