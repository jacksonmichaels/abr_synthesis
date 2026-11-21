"""Multiple-comparison adjustment for the repo's paired tests. One implementation.

    from common.multiplicity import adjust, holm, adjust_frame

    adjust(p, "holm")                        # the repo default
    holm(p)                                  # the same call, old name kept
    adjust_frame(T, methods=("holm", "bh"))  # adds p_holm, p_bh to a frame

The test itself is fixed and is not this module's business: exact two-sided
paired Wilcoxon signed-rank over (drug, fold) cell differences, Hodges-Lehmann
point estimate, distribution-free CI. Only the family-wise or FDR adjustment
applied to the p-values it returns lives here.

`m` is the number of non-missing p-values in the family and p_(1) <= ... <= p_(m)
the sorted family. Every method below is clipped to 1 and monotone in that sort
order, so an adjusted p is read against alpha exactly like a raw one.

    none        p                                  no adjustment
    bonferroni  m * p                              FWER, no assumptions
    holm        step-down, max_{j<=i} (m-j+1) p_(j) FWER, no assumptions
    hochberg    step-up,   min_{j>=i} (m-j+1) p_(j) FWER, but needs the p-values
                                                    independent or positively
                                                    dependent; rejects a superset
                                                    of Holm's rejections
    bh          step-up,   min_{j>=i} (m/j) p_(j)   FDR (Benjamini-Hochberg 1995)
    by          bh * sum_{k=1..m} 1/k              FDR under arbitrary dependence
                                                    (Benjamini-Yekutieli 2001)

**`holm` is the default and every read-out keeps reporting `p_holm`.** Which
method a claim is made under is the advisor's call, not this module's. The other
methods are here so the cost of that choice can be shown rather than argued:
`adjust_frame(T, methods=METHODS)` puts all six side by side.

For context when that conversation happens: BH has a precedent in this field --
the WHO mutation catalogue adjusts its own odds-ratio statistics with
Benjamini-Hochberg FDR -- and is the method to reach for when a family is a
screen (which of these arms is worth a second look?) rather than a set of claims
each of which must stand on its own. Hochberg is Holm's strictly more powerful
sibling under independence, which a family of comparisons that all share one
reference run does not have. BY is BH's price for making no dependence
assumption, and at these family sizes that price is large.

The family is whatever is passed in. Adding or removing a row changes every
adjusted p in it, so a family is a decision about what was asked, not a
convenience of how a table happens to be assembled.

A NaN p-value (a comparison that could not be tested) is passed through as NaN
and does not count toward `m`.
"""
import numpy as np

#: every method `adjust` accepts, weakest adjustment first
METHODS = ("none", "bonferroni", "holm", "hochberg", "bh", "by")
#: the repo default; the column `p_holm` that every read-out reports
DEFAULT = "holm"

#: for a caption or a column header
LABELS = {"none": "unadjusted", "bonferroni": "Bonferroni", "holm": "Holm",
          "hochberg": "Hochberg", "bh": "Benjamini-Hochberg FDR",
          "by": "Benjamini-Yekutieli FDR"}
#: what each method controls, for the same purpose
CONTROLS = {"none": "nothing", "bonferroni": "FWER", "holm": "FWER",
            "hochberg": "FWER (independence)", "bh": "FDR", "by": "FDR (any dependence)"}


def _on_sorted(p, method):
    """Adjust one family of finite p-values given ascending, before clipping.

    Kept separate so the step-down and the two step-up recursions sit next to
    each other: the only difference is which direction the running extremum
    sweeps, which is exactly what is easy to get backwards.
    """
    m = len(p)
    i = np.arange(1, m + 1, dtype=float)
    if method == "none":
        return p.astype(float, copy=True)
    if method == "bonferroni":
        return m * p
    if method == "holm":                      # step DOWN: running max, smallest p first
        return np.maximum.accumulate((m - i + 1) * p)
    if method == "hochberg":                   # step UP: running min, largest p first
        return np.minimum.accumulate(((m - i + 1) * p)[::-1])[::-1]
    if method in ("bh", "by"):                 # step UP with the BH multiplier m/j
        q = np.minimum.accumulate(((m / i) * p)[::-1])[::-1]
        return q * float((1.0 / i).sum()) if method == "by" else q
    raise ValueError(f"unknown method {method!r}; one of {METHODS}")


def adjust(pvals, method=DEFAULT):
    """Adjusted p-values for one family, in the order given.

    `pvals` is the whole family. NaN entries come back as NaN and are not
    counted in the family size.
    """
    p = np.asarray(pvals, dtype=float).ravel()
    out = np.full(p.shape, np.nan)
    idx = np.nonzero(~np.isnan(p))[0]
    if not len(idx):
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    out[order] = np.clip(_on_sorted(p[order], method), 0.0, 1.0)
    return out


def holm(pvals):
    """Holm-adjusted p-values, in the order given. `adjust(pvals, "holm")`."""
    return adjust(pvals, "holm")


def adjust_frame(frame, col="p", methods=(DEFAULT,), prefix="p_"):
    """A copy of `frame` with one `{prefix}{method}` column per method.

    The family is the frame's rows, so filtering the frame first changes every
    number in it. Pass `methods=METHODS` for all six.
    """
    out = frame.copy()
    p = out[col].to_numpy(dtype=float)
    for m in methods:
        out[f"{prefix}{m}"] = adjust(p, m)
    return out


def verdict_flips(pvals, reference=DEFAULT, methods=METHODS, alpha=0.05):
    """Per method: how its significant/not verdicts differ from `reference`.

    {method: (n_significant, [indices that flip])} over the same family. A row
    with a NaN p-value is never significant under any method and never flips.
    """
    ref = adjust(pvals, reference) < alpha
    out = {}
    for m in methods:
        sig = adjust(pvals, m) < alpha
        out[m] = (int(sig.sum()), np.nonzero(sig != ref)[0].tolist())
    return out
