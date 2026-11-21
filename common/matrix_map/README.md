# `common/matrix_map/` — a model's forward pass as its real matrices

The pipeline behind `outputs/results/figures/drugfusion/arch_matrix_map.*`,
factored out so the next model's map is a short file rather than a thousand
lines. A map shows every tensor between input and output as a labelled heatmap,
on one real held-out sample with trained weights, each arrow naming exactly one
operation.

| module | what it gives you |
|---|---|
| `capture.py` | `Capture` (forward hooks), `Audit` (assert two tensors agree, keep the max difference), `memmap_npz` / `npz_row` (one sample out of a large cache; honours `fortran_order`) |
| `flow.py` | `Map` / `Lane`: place panels by *what follows what* — no coordinates |
| `canvas.py` | `Canvas`: the inch-addressed poster underneath, for anything the flow cannot express; `lim`, `annotate`, `outline`, `separators`, colormaps |
| `poster.py` | `save_poster` (convention check, PNG + PDF + preview), `crops` (review tiles) |
| `render.py` | `python -m common.matrix_map.render <module>`: figure, then crops, in one job |
| `demo.py` | a complete toy map; the self-test, and the file to copy |

## Making a map for a new model

1. **Copy `demo.py`** to `models/<model>/arch/fig_map.py` (or
   `experiments/<name>/fig_map.py`). It has four marked blocks; `main` and the
   save are the same for every model.
2. **`[1] CONFIG`** — the run, its checkpoint, its saved per-sample predictions,
   one held-out sample id. If several runs are "canonical", ask.
3. **`[2] trace`** — load the checkpoint exactly as training saved it; read one
   sample with `mm.npz_row` (never the whole cache); hook every module with
   `mm.Capture`; run `model(sample)` once. End with two `Audit.close` calls: the
   traced output equals `model(sample)`, and it reproduces the run's saved
   prediction for that sample.
4. **`[3] steps`** — wherever one module does more than one thing, recompute
   the parts from the module's *own* layers and `audit.close(parts, hooked,
   "name")`. One arrow, one operation: an embedding sum becomes each addend then
   the sum; FiLM becomes multiply then add; a readout becomes attention, pooled
   vector, hidden layer, logit.
5. **`[4] build`** — declare it in forward order:

   ```python
   m = mm.Map(46, "<Model> (<run>), sample <id>: every matrix of one forward pass", "...")
   g = m.lane("genotype", x=0.6, width=22.2, hue=GENO_HUE,
              arrow_label="a model step on the genotype side")
   g.section("Input", rate="once per isolate")           # numbered automatically
   g.matrix("x", X, "tokens x channels", rows=tok, cols=chan)
   g.row([...addends...], src="x", rows=tok)              # side by side
   g.fan_in("sum", S, "the terms added", [...], op="add the three matrices")
   g.matrix("h", H, "after layer 1", op="transformer layer 1: ...")   # src = previous
   g.check("cos", C, "cosine between rows", of="h", op="cosine of every pair of rows")
   j = m.lane("join", ..., below=[g, d])                  # the path after a join
   m.feed("z", "scaled", "every row of z", dst_frac=0.25) # across lanes
   fig = m.finish()
   ```

   Titles get the real shape appended, sections are numbered, a panel with no
   column names is labelled as learned dimensions, checks are dashed grey, and
   each lane's band becomes a review region.
6. **Render through the scheduler** (it loads a checkpoint and a sample):

   ```bash
   sbatch --job-name=map_<model> --mem=16G -t 00:30:00 job.sbatch \
       python -m common.matrix_map.render models.<model>.arch.fig_map
   ```

   then grep the log for `FAILED|Traceback|Error`.
7. **Look at it.** `<figure dir>/<stem>_crops/whole.png` for the routing, then
   every `NN_<lane>_rRcC.png` tile at full resolution for the labels: lines
   crossing panels, labels on titles, an arrow whose source is ambiguous. Fix,
   re-render, look again. The crops folder is review material; delete it when
   the map is handed over.

The toy runs anywhere in seconds and is the quickest way to try a layout idea:

```bash
python -m common.matrix_map.render common.matrix_map.demo --out $TMPDIR/mm --crops $TMPDIR/mm/crops
```

## What the library will not do for you

* **Decide what the tensors are.** `trace` and `steps` are the model; nothing
  generic can write them.
* **Route lines round panels.** `Map.feed` draws down–across–in. Pick
  `src_frac`, `dst_frac`, `via` and `Lane.space()` so the path is clear, and
  check the crops.
* **Pick the sample.** Held-out, with enough going on to light up several
  stages, small enough that every row fits.

## Conventions it enforces or assumes

* `save_poster` refuses a headline or title that states a conclusion and any
  explanatory aside in the artwork (`check=` takes a project's own checker;
  DrugFusion passes `arch.style.check`). Operation names on arrows are labels.
* One hue per side of the model; anything conditioned by the second stream
  takes the second stream's hue (give its lanes `arrow=` that hue). In this
  repo take hues from `common/paper_style.py`.
* The full map is delivered as a file path, never embedded in a notebook.
* Never `matplotlib.use("Agg")` at import in a module a notebook also imports.

## Two ways to lay out

`flow.Map` is the default. DrugFusion's map (`models/drugfusion/arch/fig_map.py`)
predates it and positions its 43 panels by hand on `mm.Canvas`; it is the
reference for a dense, hand-tuned poster and for the escape hatch — `m.canvas`
is that same `Canvas`, and every panel a `Map` places is addressable there by
key (`m.canvas.arrow([...])`, `m.canvas.top("z")`).
