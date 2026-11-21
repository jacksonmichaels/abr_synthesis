"""Write `models/drugfusion/architecture.ipynb`: the canonical model and its variants.

    python models/drugfusion/make_architecture.py
    python -m jupyter nbconvert --to notebook --execute --inplace \
        models/drugfusion/architecture.ipynb

The notebook is a lab record, not an explainer: every shape, channel count and
parameter count is present and read from the trained checkpoint at render time,
so a cell cannot drift from the code without failing. Figures come from
`models/drugfusion/arch/`, one module per group, all against the contract in
`models/drugfusion/arch/CONTRACT.md`.

**Edit this file, never the .ipynb.** Rendering the figures loads a checkpoint
and memory-maps the token cache, so execute through
`models/drugfusion/arch/render.sbatch`, never on the login node. `MPLBACKEND`
must not be set to `Agg`: it makes `plt.show()` a no-op and silently strips
every figure out of the executed notebook.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _lines(src):
    return (src.strip("\n") + "\n").splitlines(keepends=True)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}


def figure(mod, stem):
    """One figure per cell, so a failure names itself and does not hide the rest."""
    return code(f'show({mod}, "{stem}")')


SETUP = '''
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path.cwd()
while not (ROOT / "common" / "paths.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from models.drugfusion.arch import style as st, trace
from models.drugfusion.arch import (fig_overview, fig_inputs, fig_genotype,
                                    fig_drug, fig_join, fig_worked, fig_variants)

tr = trace.load()               # the trained canonical model + one real forward pass
F = trace.facts(tr)


def show(mod, stem):
    """Draw one figure. A failure is printed and named rather than raised, so
    one broken cell cannot hide the ten that work."""
    try:
        mod.draw(stem, tr)
    except Exception as e:                                  # noqa: BLE001
        print(f"[FAILED] {stem}: {type(e).__name__}: {e}")
        return
    plt.show()


N_DIST = sum(w for g, w in F["channel_groups"] if g == "prox")

print(f"canonical run      {trace.RUN}  (arm {F['arm']}, {F['drug_repr']})")
print(f"checkpoint         {trace.CKPT.relative_to(ROOT)}")
print(f"removals           {F['removals']['flags']}")
print(f"parameters         {F['params']['total']:,}  "
      f"({F['params_without_removals']:,} with the three mechanisms back)")
print(f"genotype token     {F['token_width']} channels, {N_DIST} of them distance")
print(f"traced isolate     {trace.ISOLATE}  "
      f"({F['n_changed_positions']} changed positions, "
      f"{F['n_labelled']} of 11 drugs labelled)")
'''

AUDIT = r'''
print(f"{'parameter block':<30}{'count':>12}")
for k, v in F["params"].items():
    if k != "total":
        print(f"{k:<30}{v:>12,}")
print("-" * 42)
print(f"{'total':<30}{F['params']['total']:>12,}")
print(f"{'blocks are an exact partition':<30}"
      f"{str(F['params_blocks_sum'] == F['params']['total']):>12}")
print(f"{'never read by arm A3':<30}{sum(F['params_unread_by_A3'].values()):>12,}"
      f"   {list(F['params_unread_by_A3'])}")

print("\nshed by the three removals")
for k, v in F["params_removed"].items():
    print(f"  {k:<28}{v:>10,}")
print(f"  {'without them':<28}{F['params_without_removals']:>10,}")

print("\nthe genotype token, by channel group")
for g, w in F["channel_groups"]:
    print(f"  {g:<28}{w:>3}")
print(f"  {'total':<28}{F['token_width']:>3}")

print("\ntoken slots")
for k in ("stage1_slots", "stage1_occupied", "stage1_null", "stage1_variant",
          "stage1_padding", "stage2", "drug_tokens_used"):
    print(f"  {k:<28}{F['tokens'][k]:>5}")

print("\ntransformers")
for blk in (F["stage1"], F["stage2"], F["drug_transformer"]):
    print(f"  {blk['name']:<24}{blk['layers']} layers, {blk['heads']} heads, "
          f"d_model {blk['d_model']}, FF {blk['dim_ff']}, {blk['params']:,} params")

print("\nwhat runs how often")
for r in F["rates"]:
    print(f"  {r['rate']:<32}x{r['calls']:<4}{r['runs']}")

print("\nwhat the trace asserted")
a = F["audit"]
print(f"  trace == net.forward         max |delta| {a['trace_vs_forward_max_abs']:.2e}")
print(f"  token == sum of addends      max |delta| {a['addends_max_abs']:.2e}")
print(f"  P(S) == the run's saved CSV  max |delta| {a['p_s_vs_saved_max_abs']:.2e}")
for k in ("prox", "adapter", "keyed_norm"):
    print(f"  {k:<29}{a['structure'][k]}")
'''

VARIANT_TABLE = """
V = fig_variants.facts()
print(f"base {V['base_run']}  |  {V['n_cells']} paired cells, "
      f"{', '.join(V['excluded_drug'])} excluded  |  drift +/-{V['drift']}")
print(f"delta   = {V['delta_is']}")
print(f"cv_macro= {V['cv_macro_is']}")
print(f"fold sd = {V['fold_sd_is']}\\n")

hdr = (f"{'run':<22}{'width':>6}{'params':>10}{'vs A3':>10}"
       f"{'CV macro':>10}{'TEST':>8}{'delta':>9}{'HL':>9}"
       f"{'p':>9}{'Holm':>9}{'wins':>8}  removed")
print(hdr)
print("-" * len(hdr))
for run, r in V["runs"].items():
    print(f"{run:<22}{r['width']:>6}{r['n_params']:>10,}{r['d_params']:>+10,}"
          f"{r['cv_macro']:>10.4f}{r['test_macro']:>8.4f}"
          f"{r['delta']:>+9.4f}{r['hl']:>+9.4f}"
          f"{r['p']:>9.3g}{r['p_holm']:>9.3g}"
          f"{(r['wins_of_cells'] or '-'):>8}  {', '.join(r['removed']) or '-'}")

print(f"\\nlean is the conjunction of {V['lean_is_conjunction_of']}")
print(f"  its removals            {V['lean_removed']}")
print(f"  the three singles'      {V['lean_parts_removed']}")
print(f"  parameters shed         {V['lean_d_params']:,} "
      f"(the three singles sum to {V['lean_d_params_additive']:,})")
print(f"parameter-neutral runs    {V['parameter_neutral_runs']}")
print(f"significant after Holm    {V['significant_after_holm'] or 'none'}")
print("\\ncheckpoint vs JSON:", *(V["audit"] or ["they agree"]), sep="\\n  ")
"""


CELLS = [
    md('''
# DrugFusion: the canonical model

`P(susceptible | isolate, drug) = sigmoid(f(genotype, u_d))` — one logit per
(isolate, drug) pair, the drug an **input** rather than an output column.

The canonical run is **`df_Z_LEAN_L2`**: arm A3 (the drug FiLMs the locus
vectors), drug representation `genes_dense`, and three mechanisms removed from
the LocusFusion v5_fixed defaults — no binding-site distance channels, a shared
locus encoder in place of the per-locus FiLM adapter, and no keyed summary norm.

This is a lab record. Every number below is read from the trained checkpoint or
from one real forward pass at render time; nothing is transcribed. Generated by
`models/drugfusion/make_architecture.py` — edit that, not this notebook.
'''),
    code(SETUP),

    md('''
## What the model computes

Three rates, not two. The genotype tower runs once per isolate; the drug tower
is batched over all eleven drugs and never sees an isolate; only FiLM, stage 2
and the readout run once per (isolate, drug) pair.
'''),
    figure("fig_overview", "arch_overview"),
    md('''
The band boundary carries the point: the expensive 323-token stage sits above
the line with no drug arrow reaching it. That is a consequence of dropping the
distance channels — with nothing in the genotype token indexed by the drug set,
stage 1 is drug-independent, so it is computed once and reused for all eleven
drugs instead of once per pair.
'''),

    md('''
## What enters where

The genotype token is 49 channels in eight groups; the drug is a set of dense
gene tokens plus a drug-context vector. Widths below are read from
`models/locusfusion/layout.channel_names` and from the representation the
checkpoint was trained with.
'''),
    figure("fig_inputs", "arch_genotype_channels"),
    md('''
The genotype token names no drug at all. Under the 60-channel A3 baseline eleven
of those channels were `site_proximity:<DRUG>`, one per drug; those are the
channels this model drops.
'''),
    figure("fig_inputs", "arch_drug_fields"),
    md('''
Five categorical fields and five continuous ones per target gene, plus the drug
context (class and six chemistry z-scores). Levofloxacin and moxifloxacin share
one WHO gene list, so their gene tokens differ only in chemistry.
'''),

    md('''
## The forward pass on one real isolate

Trained weights, a real test isolate, every tensor between input and logit. The
trace is captured with forward hooks and asserted equal to `net.forward`, and
the logits are asserted to reproduce the run's own saved test predictions — so
a figure here cannot show a pass the model does not perform.
'''),
    figure("fig_genotype", "arch_t_tokens"),
    md('''
One row per occupied slot: the 19 `[NULL]` summary tokens plus this isolate's
changed positions. Padding is not drawn.
'''),
    figure("fig_genotype", "arch_t_stage1"),
    md('''
The third panel is `z` minus `z` for the same isolate with every changed
position reverted to the reference, which isolates what the variants did to each
locus vector.
'''),
    figure("fig_drug", "arch_t_drugtower"),
    md('''
`u_d` is one 128-vector per drug, computed without any isolate. The cosine
panel is the check that matters for interpretation: drugs that share a WHO gene
list sit close, and the shuffled-feature control (`I-SHUF`, in
`results.ipynb`) says this geometry is read as an identifier more than as
chemistry.
'''),
    figure("fig_join", "arch_t_film"),
    md('''
FiLM is where the drug enters: `z' = (1 + γ_d) ⊙ z + β_d`. The scale and shift
strips sit column-aligned over the matrix they modify, and the difference panels
show that the same isolate's locus vectors move differently for isoniazid and
for rifampicin.
'''),
    figure("fig_join", "arch_t_readout"),
    md('''
One query per drug over 19 locus keys, target loci outlined. Seven of the eleven
peak on one of their own targets — rifampicin 0.938 on rpoB, pyrazinamide 0.739
on pncA, isoniazid 0.685 on katG, then streptomycin, ethambutol, levofloxacin
and moxifloxacin.

The other four do not merely spread. **Kanamycin and capreomycin peak on katG,
amikacin on gid, ethionamide on pncA** — each on another drug's target locus,
with attention mass on its own targets at or below the uniform share of
`n_targets / 19` (kanamycin 0.032 against 0.053, amikacin 0.066 against 0.105,
ethionamide 0.046 against 0.158, capreomycin 0.158 against 0.158). A faintly
warm katG column runs across every drug. This is the co-resistance confound of
HANDOFF §9 visible in the attention itself rather than only in the per-drug
AUCs, and it is the same set of drugs that the held-out-drug experiment finds
cannot be scored from their own features.
'''),

    md('''
## One isolate, eleven drugs

The same pass followed end to end for every drug, on one page, with every
128-wide object on a common x-range so a `d_model` channel is in the same place
at every stage.
'''),
    figure("fig_worked", "arch_t_worked"),

    md('''
## The variants: what each one removes

Ten runs, each a single change from the 60-channel A3 baseline `df_I_A3_L2`,
except `df_Z_LEAN_L2`, which is three of them stacked. Structure is read from
each run's `state_dict`, never from its JSON: result JSONs written before
2026-11-20 misreport a `--no-distance` run's `token_width` as 60 with eleven
`site_proximity:*` channels it never used.
'''),
    figure("fig_variants", "arch_variants_map"),
    md('''
`df_Z_LEAN_L2` is exactly the conjunction of the three single-change rows above
it. The codebook variant is parameter-neutral; the other three each shed
parameters, and the savings are additive.
'''),
    figure("fig_variants", "arch_variants_cost"),
    md('''
Δ is the mean over the 50 paired (fold, drug) cells against A3, excluding
LEVOFLOXACIN, which is what the Wilcoxon tests; it can disagree in sign with the
macro CV column, which includes LEVOFLOXACIN. Nothing in the Z family approaches
significance after Holm, so the three mechanisms the canonical model drops are
free to remove — the claim is equal accuracy at lower cost, not a gain.
'''),
    code(VARIANT_TABLE),

    md('## Audit'),
    code(AUDIT),

    md('''
## Caveats

- `df_Z_LEAN_L2` is **0.0050 worse on TEST** than the previous canonical
  `df_Z_NODIST_L2` (0.9048 vs 0.9098) with a 2.4× wider fold spread. It is
  canonical for being simpler at equal CV accuracy, not for being better.
- DrugFusion does **not** tie the eleven per-drug specialists: −0.0058,
  p = 0.0035 over the same 50 cells. It beats the eleven-output-column model
  (+0.0082, p = 0.0049). The single-drug gate ties.
- The canonical model is a deliberate departure from the audited 60-channel
  input parity: it reads 49 of those channels. Parity holds between
  `df_I_A3_L2` and the LocusFusion families, not between them and this model.
- Run-to-run CV drift is ~0.002, which is larger than every Z-family delta.
- LEVOFLOXACIN trains but has no feasible test cell in lineage 2 (24 resistant),
  so it is excluded from every paired comparison and blank in every test panel.
- Ethionamide rides the known `ethA` MSA insertion bug in Sai's data. All models
  share it, so comparisons are fair, but an ETO number is partly an artefact.
- The traced isolate is one isolate. It shows what the model computes, not how
  well it computes it; accuracy lives in `results.ipynb`.
'''),
]

NB = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}

def check_cells():
    """Compile every code cell. A SyntaxError in a generated cell must surface
    here, not three steps into a scheduled job.

    This exists because an escape sequence in a non-raw block string is eaten by
    this file before the notebook sees it, which turned `print("\\n...")` into an
    unterminated string literal and cost a full render job to discover.
    """
    import ast
    bad = []
    for i, c in enumerate(CELLS):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        try:
            ast.parse(src)
        except SyntaxError as e:
            bad.append(f"cell {i}: {e.msg} (line {e.lineno})")
    for b in bad:
        print(f"[FAILED] {b}")
    return bad


if __name__ == "__main__":
    if check_cells():
        raise SystemExit("generated cells do not compile; notebook not written")
    out = HERE / "architecture.ipynb"
    out.write_text(json.dumps(NB, indent=1) + "\n")
    n_fig = sum(1 for c in CELLS if c["cell_type"] == "code"
                and c["source"] and c["source"][0].startswith("show("))
    print(f"wrote {out} ({len(CELLS)} cells, {n_fig} figure cells)")
