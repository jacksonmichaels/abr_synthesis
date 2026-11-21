#!/bin/bash
# Render every architecture figure, regenerate the notebook, execute it, verify it.
#
#   sbatch -c 4 --mem=32G -t 03:00:00 --job-name=arch_all job.sbatch \
#       bash models/drugfusion/arch/render.sh
#
# Why a job: every figure module loads a trained checkpoint and memory-maps the
# multi-drug token cache, which AGENTS.md sends to the scheduler and which has
# been killing the interactive session.
#
# MPLBACKEND is deliberately NOT set. Forcing Agg makes plt.show() a no-op and
# silently strips every embedded figure out of the executed notebook; that has
# already happened once to this notebook (HANDOFF.md s10).
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
echo "=== arch/render: $(hostname) $(date -Is) ==="
which python && python --version

fail=0
run () {                      # run <label> <command...>
  local label="$1"; shift
  echo ""
  echo "--- $label ---"
  if "$@"; then
    echo "[ok] $label"
  else
    echo "[FAILED] $label :: $*" >&2    # grep-able: a job can exit 0 after a failure
    fail=$((fail + 1))
  fi
}

# 1. the trace audit first: if the pass does not reproduce the run, nothing else matters
run "trace audit"        python -m models.drugfusion.arch.trace

# 2. one job step per figure module
for m in fig_overview fig_inputs fig_genotype fig_drug fig_join fig_worked fig_variants; do
  run "$m"               python -m "models.drugfusion.arch.$m"
done

# 3. the notebook: regenerate from the generator, then execute in place
run "make_architecture"  python models/drugfusion/make_architecture.py
run "execute notebook"   python -m jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=5400 models/drugfusion/architecture.ipynb

# 4. verify the executed notebook contains what it is supposed to contain.
#    "did it error" is not the check -- a cell can call plt.show() and embed
#    nothing, which is how this notebook lost its figures before.
run "verify notebook"    python -m models.drugfusion.arch.verify

echo ""
echo "=== arch/render done $(date -Is), $fail step(s) FAILED ==="
exit "$fail"
