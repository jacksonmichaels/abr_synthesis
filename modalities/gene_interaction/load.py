"""Load the parsed Kresse genetic-interaction table as a model-ready matrix.

`parse_gi.py` transcribes the sheet faithfully, which means `gi_loci.npz` carries
two things that are correct as data and wrong as a model input:

  * NaN wherever a pair was never measured. Four of the 19 curated loci -- eis,
    ethR, rrl and rrs -- are absent from the 761-gene screen entirely, so their
    whole row and column is NaN (37.7% of the matrix). `|NaN|` is NaN, and one
    NaN in an additive attention bias poisons the softmax for every isolate.
  * A populated diagonal. The sheet has 762 `self` rows, the screen's own
    single-knockout control for its size correction. A self-pair is a per-gene
    fitness effect, not an interaction, and as a bias it duplicates what
    DrugFusion's `bias_locus` embedding already learns.

So the model-facing matrix zeroes both: zero means "no known interaction", which
is the right prior for a pair nobody measured and for a gene against itself.

Scale. Raw GI scores are not centred and are strongly left-skewed -- over the
19-locus block, mean -0.91, sd 2.14, range -12.69 to +2.37. DrugFusion's A4 arm
takes the magnitude (`softplus(bias_gi) * |gi|`, sign-free by design), so on raw
values one strong negative interaction yields a ~5x larger attention bias than
the strongest positive one. This module standardises, then maps onto [-1, 1]:

    z = (gi - mean) / sd                      # mean/sd from `stats`
    out = z / max|z| over the kept cells      # scale="maxabs" (default)

`stats="genome"` (default) takes mean/sd from all 289,941 non-self pairs in the
screen, so a cell says how unusual the interaction is on an absolute scale.
`stats="local"` uses only the 210 measured pairs among the 19 loci, which
re-centres the block on its own average and therefore discards the fact that
these loci interact more negatively than the genome does (local mean -0.91 vs
genome -0.12). Prefer "genome": it is the larger sample and it keeps that offset.

`scale="clip"` (default) clips at `clip_sd` standard deviations and divides by
it, spending the range on the bulk of the matrix and saturating the tail.
`scale="maxabs"` is order-preserving over every cell instead, but lets the single
most extreme pair set the scale: with the -12.69 outlier in `gi1`, the divisor
becomes 13.1 sd and the median cell lands at |0.047|, i.e. 95% of the matrix is
squeezed into a tenth of the range. Clipping at 3 sd puts the median at |0.207|
and saturates 4 of the 210 measured pairs. Both hit [-1, 1].
"""
import numpy as np

from common import paths

EXPERIMENTS = ("gi1", "gi2", "joint_neg", "joint_pos", "iptm")


def load_gi_loci(path=None):
    """The parsed 19-locus arrays, exactly as `parse_gi` wrote them (NaN and all)."""
    p = (paths.GI_PARSED if path is None else path)
    z = np.load(str(p) + "/gi_loci.npz" if not str(p).endswith(".npz")
                else str(p), allow_pickle=True)
    return {k: z[k] for k in z.files}


def _genome_stats(experiment, path=None):
    """mean/sd over every non-self pair in the screen, not just the 19 loci."""
    p = (paths.GI_PARSED if path is None else path)
    z = np.load(str(p) + "/gi_pairs.npz", allow_pickle=True)
    v = z[experiment].astype(np.float64)
    keep = (~z["self"]) & ~np.isnan(v)
    v = v[keep]
    return float(v.mean()), float(v.std(ddof=1)), int(v.size)


def locus_bias(experiment="gi1", stats="genome", scale="clip", clip_sd=3.0,
               path=None, return_info=False):
    """A (19, 19) float32 GI matrix with no NaN, zero diagonal, range [-1, 1].

    Absent loci and unmeasured pairs are 0.0 ("no known interaction"); the
    diagonal is 0.0 (a self-pair is not an interaction). Everything else is
    standardised and mapped onto [-1, 1] -- see the module docstring.

    Returns the matrix, or (matrix, info) with `return_info=True`. `info`
    carries the mean/sd actually used, the divisor, the cell counts and the
    locus names, so a run's JSON can record how the bias was built.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment {experiment!r} not in {EXPERIMENTS}")
    if stats not in ("genome", "local"):
        raise ValueError(f"stats {stats!r} not in ('genome', 'local')")
    if scale not in ("maxabs", "clip"):
        raise ValueError(f"scale {scale!r} not in ('maxabs', 'clip')")

    d = load_gi_loci(path)
    loci = [str(x) for x in d["loci"]]
    g = d[experiment].astype(np.float64).copy()
    if g.shape != (len(loci), len(loci)):
        raise ValueError(f"{experiment} is {g.shape}, want {(len(loci),) * 2}")

    # the diagonal is dropped BEFORE any statistic is taken: self-pairs are not
    # interactions, so they must not set the mean, the sd or the divisor either.
    np.fill_diagonal(g, np.nan)
    measured = ~np.isnan(g)
    n_measured = int(measured.sum())
    if n_measured == 0:
        raise ValueError(f"{experiment} has no measured off-diagonal pair")

    if stats == "genome":
        mu, sd, n_stat = _genome_stats(experiment, path)
    else:
        v = g[measured]
        mu, sd, n_stat = float(v.mean()), float(v.std(ddof=1)), n_measured
    if not sd > 0:
        raise ValueError(f"{experiment} {stats} sd is {sd}, cannot standardise")

    z = np.zeros_like(g)
    z[measured] = (g[measured] - mu) / sd

    if scale == "clip":
        z[measured] = np.clip(z[measured], -clip_sd, clip_sd)
        divisor = float(clip_sd)
    else:
        divisor = float(np.abs(z[measured]).max())
        if not divisor > 0:                       # every measured pair equals mu
            divisor = 1.0
    out = (z / divisor).astype(np.float32)

    # zeros are load-bearing here, so assert them rather than trust the above
    np.fill_diagonal(out, 0.0)
    out[~measured] = 0.0
    if not np.isfinite(out).all():
        raise AssertionError("locus_bias produced a non-finite cell")
    if np.abs(out).max() > 1.0 + 1e-6:
        raise AssertionError(f"locus_bias range is {np.abs(out).max()}, want <= 1")

    if not return_info:
        return out
    absent = [l for i, l in enumerate(loci) if not measured[i].any()]
    info = dict(experiment=experiment, stats=stats, scale=scale,
                mean=mu, sd=sd, n_stat=n_stat, divisor=divisor,
                clip_sd=(clip_sd if scale == "clip" else None),
                n_measured=n_measured, n_cells=int(out.size),
                nonzero=int((out != 0).sum()),
                loci=loci, absent_loci=absent,
                vmin=float(out.min()), vmax=float(out.max()))
    return out, info


def drug_locus_bias(drugs, experiment="gi1", reduce="max", **kw):
    """A (n_drugs, n_loci) per-locus GI feature, for DrugFusion's `locus_feat`.

    A4 wants one number per (drug, locus): how strongly this locus interacts
    with the loci this drug actually targets. `reduce` over the target columns is
    "max" (the strongest single coupling) or "mean".

    The matrix is already sign-free-ready -- A4 applies `|gi|` itself -- so the
    reduction runs on the signed values and the sign survives into the model,
    where it is discarded. Reducing on |gi| instead would make "strongly
    negative" and "strongly positive" collide here rather than in the model;
    keep that decision in one place, so it stays in the network.
    """
    if reduce not in ("max", "mean"):
        raise ValueError(f"reduce {reduce!r} not in ('max', 'mean')")
    from modalities.loader import DRUG_TO_LOCI

    M, info = locus_bias(experiment=experiment, return_info=True, **kw)
    loci = info["loci"]
    at = {l: i for i, l in enumerate(loci)}
    out = np.zeros((len(drugs), len(loci)), np.float32)
    for r, d in enumerate(drugs):
        cols = [at[g] for g in DRUG_TO_LOCI.get(d, ()) if g in at]
        if not cols:
            continue
        sub = M[:, cols]
        out[r] = sub.max(1) if reduce == "max" else sub.mean(1)
    return out, info
