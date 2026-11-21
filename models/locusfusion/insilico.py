"""
In-silico WHO mutation test: write a graded variant into susceptible isolates and
ask the trained model what it now thinks.

The question is whether LocusFusion generalises to catalogued resistance
mutations it has never seen. For one drug's checkpoint we take TEST isolates it
calls susceptible, write one WHO catalogue variant into their aligned sequence,
re-tokenise the loci that changed, splice those tokens into the cache's own
tensors and score the same weights again. Nothing trains; nothing is written
except this experiment's own results.

    python -m models.locusfusion.insilico --run v5_fixed_match_L2 --drugs all \\
        --arms A,B,C,D,D2,N,F --max-isolates 400 --seed 0 \\
        --cells experiments/insilico_who/results/variant_cells.csv \\
        --out experiments/insilico_who/results/insilico --device cuda

Needs the token cache and the alignments, so it runs as a job, never on the
login node. Run it from the repo root: the checkpoints store `--split-file`
relative.

## The arms

| arm | what is written | what it is for |
|---|---|---|
| A | group 1/2, NOVEL (no training isolate labelled for the drug carries the token) | the question |
| B | group 1/2, SEEN in training | the ceiling: what a known marker is worth |
| C | group 4/5 ("not associated with resistance"), novel, non-synonymous only | a graded negative |
| D | a novel non-catalogue missense elsewhere in the same locus | matched negative |
| D2 | the same codon, a different non-synonymous alt | the tightest negative |
| N | synthetic premature stops: random codons of a gene whose loss of function is not this drug's mechanism, and the last 5% of codons of its own LOF gene | the control for arm A's stop stratum |
| F | arm-A edits scored by an off-drug checkpoint | specificity |

Arm E (the group-3 "uncertain significance" pool) is PARKED -- see `IDEAS.md`;
`--arms` accepts the letter and refuses it with that pointer.

## What will go wrong if any of this is changed

* **Arm A is never pooled.** Half of it is premature stops, and the token has a
  dedicated `consequence:nonsense` channel, so the model can score those from
  "there is a stop codon here" with no catalogue-specific knowledge at all.
  Every number is stratified by `effect`, and arm N is that stratum's control.
* **Synonymous edits are exact no-ops**, by construction (`edit.py`), so they
  are a wiring test and never a negative control. The 5,308 synonymous group-4/5
  cells would pass a negative control for free; arm C drops them.
* **Delta logit is the primary statistic.** INH and RIF put susceptible isolates
  at P(S) ~ 0.98, where Delta P(R) saturates at a different rate per drug.
  Both are reported; the logit is the one to compare across drugs.
* **The threshold is the Youden point of the checkpoint's own best-fold
  VALIDATION rows** (`common.bigtb.get_threshold_val`). The `threshold` field in
  the result JSONs is fitted on the TEST rows it is scoring and must not be used
  here.
* **EMB and AMK have no arm A at all** -- every editable group-1/2 SNV for them
  is already in training -- so they are control-only drugs. Nine drugs are
  testable, not eleven.
* **54 of the 243 merged arm-A cells have >80% of their catalogue carriers in
  lineage 2**, which this split holds out, so `lineage_2_share` travels with
  every row and "a variant training never saw" needs that qualifier.
* **The faithfulness check is the real carriers.** 50 of the merged arm-A cells
  have at least one genuine TEST carrier. If our edited isolates do not score in
  the same region as those, the splice is not faithful and nothing downstream is
  readable, so the comparison is in the read-out (`carrier_check` in the JSON),
  not an afterthought.

## Output

`<DRUG>.json` -- the checkpoint, its fold, the cache identity, the split, the
threshold, per-arm and per-`effect` summaries with a bootstrap-over-isolates
interval, the refusal tally, the exclusion counts and the carrier check.
`<DRUG>_edits.csv.gz` -- one row per (variant, isolate); gzipped because that is
~450 x 400 rows of very repetitive text per drug (`--no-compress` for the plain
file, and `pd.read_csv` reads either without being told).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import paths
from common.bigtb import DRUG_TO_LOCI, get_threshold_val
from modalities import who_cells as wc
from modalities import who_variants as wv
from models.locusfusion import edit as ed
from models.locusfusion.network import LF_DEFAULTS, LocusFusionNet
from models.locusfusion.tokenizer import MAX_VARIANTS, TokenSet, load_or_build
from models.locusfusion.train import MODEL_KEYS, Data

#: the arms this harness builds, in report order. E is parked (see IDEAS.md).
ARMS = ("A", "B", "C", "D", "D2", "N", "F")
PARKED = {"E": "arm E (the group-3 pool) is parked -- see IDEAS.md, "
               "'In-silico WHO mutation test'. 9,437 cells; it would become the "
               "headline by accident."}

#: the drugs whose resistance mechanism among the 19 loci is loss of function of
#: one gene. Arm N writes a premature stop into a gene that is NOT the scored
#: drug's mechanism, and into the last 5% of codons of its own LOF gene.
LOF_GENE = {"ISONIAZID": "katG", "PYRAZINAMIDE": "pncA", "ETHIONAMIDE": "ethA",
            "STREPTOMYCIN": "gid", "CAPREOMYCIN": "tlyA"}
LATE_FRACTION = 0.05

#: labels are R=0 / S=1, so the model's sigmoid is P(susceptible)
SUSCEPTIBLE = 1.0


# ---- rebuilding the checkpoint --------------------------------------------------

def load_tokens(ck, token_cache=None, genotype_dir=None, verbose=True):
    """The token cache this checkpoint was trained on, and nothing else.

    Everything is read out of the checkpoint: the cache directory, the alignment
    directories and the input drug set that keys the cache. Two `multidrug11`
    caches exist with different keys, so the identity is then asserted against
    the `token_config` the weights carry -- a cache that merely has the right
    name is not the right cache.

    `TokenSet.save` is disabled for the life of the process: a key that missed
    would otherwise spend 85 s and 1.1 GB silently writing a new cache.
    """
    a = dict(ck.get("args") or {})
    geno = str(genotype_dir or a["genotype_dir"])
    if genotype_dir and str(genotype_dir) != str(a["genotype_dir"]):
        raise SystemExit(f"--genotype-dir {genotype_dir} is not the directory these "
                         f"weights were trained on ({a['genotype_dir']}). The token "
                         f"cache keys on the path string, so this would build a "
                         f"different cache and score the weights on the wrong input.")
    TokenSet.save = _refuse_save
    ts = load_or_build(token_cache or a["token_cache"], a.get("input_drugs") or a["drugs"],
                       geno, paths.REAL_PHENOTYPE_CSV, a["regulatory_dir"])
    if ts.config != ck["token_config"]:
        diff = [k for k in set(ts.config) | set(ck["token_config"])
                if ts.config.get(k) != ck["token_config"].get(k)]
        raise SystemExit(f"the token cache that these inputs key to is not the one the "
                         f"weights record; they differ on {sorted(diff)}")
    if verbose:
        print(f"[is] cache {ts.n} isolates x {len(ts.loci)} loci, built "
              f"{ts.config['built']}", flush=True)
    return ts


def _refuse_save(self, path):                                    # pragma: no cover
    raise AssertionError(f"the in-silico harness must never write a token cache "
                         f"(tried {path})")


def rebuild(ckpt, device, ts=None, token_cache=None, genotype_dir=None,
            split_file=None):
    """The checkpoint's model and its data. Trains nothing, loads no distances.

    Everything structural is in the checkpoint: `config` has the capacity and the
    locus and drug lists, `kept` the per-locus column counts, and the
    site-proximity table is a buffer INSIDE `state_dict` (11 x 19 x 3139 for the
    canonical run), so `build_distances.load_distances()` -- which reads
    /project -- is not needed and is not called.
    """
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, sd, a = ck["config"], ck["state_dict"], dict(ck.get("args") or {})
    cap = {k: cfg[k] for k in LF_DEFAULTS if k in cfg}
    if cfg.get("locus_pos") is not None:
        cap["locus_pos"] = np.asarray(cfg["locus_pos"], float)
    net = LocusFusionNet(cfg["loci"], np.asarray(ck["kept"]), cfg["drugs"],
                         prox=sd.get("prox"), dist_drugs=cfg["dist_drugs"],
                         max_variants=cfg["max_variants"], c_base=cfg["c_base"],
                         out_bias=cfg.get("out_bias"), **cap)
    net.load_state_dict(sd)                       # strict: no mask, no surprises
    net.to(device).eval()
    if ts is None:
        ts = load_tokens(ck, token_cache, genotype_dir)
    split = str(split_file or a["split_file"])
    if not Path(split).exists():
        raise SystemExit(f"{split}: no such split file. The checkpoints store "
                         f"--split-file RELATIVE, so run this from the repo root.")
    data = Data(ts, cfg["drugs"], split, device="cpu")
    return net, data, ck, ts, split


def val_threshold(net, data, fold, device, drug_j=0):
    """The Youden point on the checkpoint's own best fold's VALIDATION rows.

    NOT the `threshold` in the result JSONs: `common.training.multimodal._metrics`
    fits that on the very rows it is scoring, so on TEST it is fitted on TEST.
    """
    va = data.folds[fold][1]
    logits = score(net, {k: data.t[k][va] for k in MODEL_KEYS}, device)
    y = data.Y[va, drug_j]
    ok = y != -1
    t = get_threshold_val(y[ok], _sigmoid(logits[ok, drug_j]))
    return {"threshold": float(t["threshold"]), "val_sens": float(t["sens"]),
            "val_spec": float(t["spec"]), "fold": int(fold), "n_val": int(ok.sum())}


# ---- scoring -------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


_DTYPE = {"feat": torch.float32, "coord": torch.float32, "valid": torch.bool,
          "site_pos": torch.int16, "n_occ": torch.int32}


def score(net, tensors, device, bs=512):
    """(n, n_drugs) logits of P(susceptible) for one batch of token tensors."""
    n = len(tensors["feat"])
    out = []
    with torch.no_grad():
        for s in range(0, n, bs):
            b = {}
            for k in MODEL_KEYS:
                v = tensors[k][s:s + bs]
                v = v if torch.is_tensor(v) else torch.as_tensor(np.ascontiguousarray(v))
                b[k] = v.to(dtype=_DTYPE[k], device=device)
            out.append(net(**b).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(net.drugs)), np.float32)


# ---- the pool of isolates we may edit ------------------------------------------

class Pool:
    """The TEST isolates, their sequences, and the cache slice they score from.

    One pool serves every drug and every arm: the split's role is per isolate,
    so the rows are the same, and the alignments are read once. `rows` are
    ascending indices into the cache's isolate axis -- ascending because
    `tokenize_locus` takes a token's slot from its row's rank.
    """

    def __init__(self, axes, ts, masks, limit=0, verbose=True):
        self.loci = list(axes.loci)
        test = np.zeros(ts.n, bool)
        for d in ts.drugs:
            test |= masks[d]["test"]
        self.rows = np.flatnonzero(test)
        self.limit = int(limit or 0)
        if self.limit:
            # a smoke-test pool. Recorded in every JSON it touches, because a
            # result computed on a subsample of TEST is not the result.
            print(f"[is] WARNING --smoke-pool {self.limit}: only {self.limit} of "
                  f"{len(self.rows)} TEST isolates are loaded. This is a wiring "
                  f"check, NOT a result.", flush=True)
            self.rows = self.rows[:self.limit]
        self.ids = [ts.isolate_ids[i] for i in self.rows]
        self.row_of_id = {k: i for i, k in enumerate(self.ids)}
        t0 = time.time()
        self.seqs = ed.load_pool(axes, ts.isolate_ids, self.rows, verbose=False)
        self.cached = ed.cache_slice(ts, self.rows)
        self.n_occ = self.cached["n_occ"]
        if verbose:
            print(f"[is] pool {len(self.rows)} TEST isolates, alignments read in "
                  f"{time.time() - t0:.0f} s", flush=True)
        t0 = time.time()
        counts = ed.verify_pool(axes, self.seqs, self.cached, verbose=False)
        if verbose:
            print(f"[is] pool re-tokenises to the cache byte for byte "
                  f"({sum(counts.values()):,} tokens, {time.time() - t0:.0f} s)",
                  flush=True)
        self.tokens_verified = int(sum(counts.values()))

    def slice(self, sel):
        return {f: self.cached[f][sel] for f in ed.TOKEN_FIELDS}


def select_isolates(axes, pool, edit, ctx, max_isolates=400, seed=0):
    """Pool rows this edit can be written into, and why the rest were dropped.

    TEST rows labelled susceptible, called susceptible by this checkpoint, with
    room for another token at every locus the edit touches, not already carrying
    it and with H37Rv's own base at every column written (`edit.eligible`). Then
    a seeded cap. Every exclusion is counted, including the cap.
    """
    counts = {}
    keep = ctx["test_s"].copy()
    counts["not_test_susceptible"] = int(len(keep) - keep.sum())
    r = keep & ~ctx["call_s"]
    counts["baseline_call_r"] = int(r.sum())
    keep &= ~r
    keep, why = ed.eligible(axes, pool.seqs, edit, cached_n_occ=pool.n_occ, keep=keep)
    counts.update(why)
    sel = np.flatnonzero(keep)
    counts["capped"] = 0
    if max_isolates and len(sel) > max_isolates:
        # seeded per (drug, variant, arm), so one cell's isolates are the same on
        # a re-run and two arms of the same variant are not the same draw
        rng = np.random.default_rng([seed, _seed_of(f"{edit.drug}|{edit.arm}"),
                                     _seed_of(edit.variant),
                                     int(edit.genome_position)])
        counts["capped"] = len(sel) - max_isolates
        sel = np.sort(rng.choice(sel, max_isolates, replace=False))
    return sel, counts


# ---- the arms ------------------------------------------------------------------

def catalogue_positions(editions=wv.EDITIONS):
    """`{drug: {genome position}}` over every graded variant, any group.

    Arm D must not accidentally write a variant the catalogue has an opinion
    about, and "an opinion" means any grade, not only a marker grade.
    """
    out = {}
    for e in editions:
        f = wv.load_variants(edition=e)
        for row in f[f.drug != ""][["drug", "genome_positions"]].itertuples(index=False):
            out.setdefault(row.drug, set()).update(int(p) for p in row.genome_positions)
    return out


def merged(cells, arm, prefer=wv.SECOND_EDITION):
    """One row per (drug, variant) of an arm, the 2nd edition preferred.

    The 2nd edition names the allele, so its rows need no codon back-solve and
    have none of the 29 two-route ambiguities; and where both editions grade a
    variant a 2nd-edition row has already borrowed the 3rd's `effect`, `tier`,
    `count` and `lineage_2_share`, so preferring it costs no annotation.
    """
    if arm == "A":
        return wc.merged_arm_a(cells, prefer=prefer)
    sub = cells[cells.arm == arm].copy()
    order = {prefer: 0}
    for e in wv.EDITIONS:
        order.setdefault(e, 1)
    sub["_o"] = sub.edition.map(order)
    sub = sub.sort_values(["drug", "variant", "_o"], kind="mergesort")
    out = sub.drop_duplicates(["drug", "variant"], keep="first")
    return out.drop(columns="_o").reset_index(drop=True)


def _resolved(frame, axes, arm, drop_pooled=True):
    """Resolve a cell frame, keeping refusals so they can be counted."""
    out = []
    for row in frame.itertuples(index=False):
        if drop_pooled and bool(getattr(row, "is_pooled", False)):
            continue
        e = ed.resolve(row, axes)
        e.arm = arm
        out.append(e)
    return out


def group45_cells(axes, index, masks, verbose=True):
    """The group-4/5 pool for arm C, resolved through `who_cells`, not a copy.

    Far too big to keep as an artifact and mostly pointless: of the 25,545
    single-position group-4/5 candidate rows, 24,859 are annotated synonymous,
    and a coding synonymous edit is an exact no-op (`edit.py`). They are dropped
    here, on the annotation, before the cell table's own resolver is asked -- and
    then again on the resolved write, because the annotation is the catalogue's
    and the no-op is ours.
    """
    from modalities import cds
    genome, _ = cds._genome()
    frames, dropped = [], 0
    for edition in wv.EDITIONS:
        cand = wc.candidates(wv.load_variants(edition=edition),
                             groups=wv.NONMARKER_GROUPS)
        keep = cand.consequence != "synonymous_variant"
        dropped += int((~keep).sum())
        frames.append(wc.cells_from(cand[keep].reset_index(drop=True), edition,
                                    axes.pmap, _geom_tuples(axes), genome, index,
                                    masks))
    out = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"[is] group-4/5 pool: {len(out):,} non-synonymous cells "
              f"({dropped:,} synonymous rows dropped unresolved), "
              f"{int((out.arm == 'A').sum()):,} novel", flush=True)
    return out


def _geom_tuples(axes):
    """`who_cells`'s geometry shape, `{locus: (geom, ref, frames)}`, from an Axes.

    `_cell` only reads the geometry and the reference row, never the frames.
    """
    return {l: (axes.geom[l], axes.refs[l]["dna"], None) for l in axes.loci}


def arm_d_edits(arm_a, axes, index, carriers_in, forbid, rng, tries=60):
    """One matched novel non-catalogue missense per arm-A cell, same locus."""
    out, misses = [], 0
    for a in arm_a:
        locus = a.loci[0] if a.loci else a.gene
        g = axes.geom[locus]
        n_cod = len(g.codon_cols)
        got = None
        if g.kind == "protein" and n_cod:
            for _ in range(tries):
                codon = int(rng.integers(0, n_cod))
                cands = ed.codon_edits(axes, locus, codon, want=("missense",),
                                       index=index, carriers_in=carriers_in,
                                       forbid=forbid, drug=a.drug, matched_to=a.variant)
                if cands:
                    got = cands[int(rng.integers(0, len(cands)))]
                    break
        if got is None:
            misses += 1
            continue
        got.arm = "D"
        out.append(got)
    return out, misses


def arm_d2_edits(arm_a, axes, index, carriers_in, named_alleles, rng):
    """The same codon as an arm-A cell, a different non-synonymous alt."""
    out, misses = [], 0
    for a in arm_a:
        w = next((w for w in a.writes if w.codon >= 0 and w.block == "dna"), None)
        if w is None:
            misses += 1
            continue
        cands = [c for c in ed.codon_edits(axes, w.locus, w.codon,
                                           want=ed.NONSYNONYMOUS, index=index,
                                           carriers_in=carriers_in, drug=a.drug,
                                           matched_to=a.variant)
                 if (c.genome_position, c.alt) != (a.genome_position, a.alt)]
        # the catalogue names alleles only on the 2nd edition, so "is this alt
        # itself catalogued" can be answered for those and is recorded, not
        # assumed
        cands = [c for c in cands
                 if (c.genome_position, c.alt) not in named_alleles.get(a.drug, set())]
        if not cands:
            misses += 1
            continue
        c = cands[int(rng.integers(0, len(cands)))]
        c.arm = "D2"
        out.append(c)
    return out, misses


def arm_n_edits(drug, axes, index, carriers_in, rng, n_each=25, tries=400):
    """Synthetic novel premature stops: the control for arm A's stop stratum.

    Two sources, both labelled in `meta["n_source"]`:

    * `off_mechanism_gene` -- random codons of a gene whose loss of function is
      some other drug's mechanism and not this drug's;
    * `own_lof_gene_late` -- the last 5% of codons of this drug's own LOF gene,
      where a stop truncates almost nothing.
    """
    own = LOF_GENE.get(drug)
    mine = set(DRUG_TO_LOCI.get(drug, ()))
    off = [g for g in dict.fromkeys(LOF_GENE.values())
           if g != own and g not in mine and g in axes.geom]
    out = []
    for locus in off:
        g = axes.geom[locus]
        n_cod = len(g.codon_cols)
        hi = max(int(n_cod * (1 - LATE_FRACTION)), 1)
        found = 0
        for _ in range(tries):
            if found >= max(n_each // max(len(off), 1), 1):
                break
            e = _one_stop(axes, locus, int(rng.integers(0, hi)), index, carriers_in,
                          rng, drug=drug, n_source="off_mechanism_gene")
            if e is not None:
                out.append(e)
                found += 1
    if own and own in axes.geom:
        g = axes.geom[own]
        n_cod = len(g.codon_cols)
        lo = max(int(n_cod * (1 - LATE_FRACTION)), 0)
        found = 0
        for _ in range(tries):
            if found >= n_each:
                break
            e = _one_stop(axes, own, int(rng.integers(lo, max(n_cod, lo + 1))), index,
                          carriers_in, rng, drug=drug, n_source="own_lof_gene_late")
            if e is not None:
                out.append(e)
                found += 1
    seen = set()
    uniq = []
    for e in out:
        key = (e.genome_position, e.alt)
        if key in seen:
            continue
        seen.add(key)
        e.arm = "N"
        uniq.append(e)
    return uniq


def _one_stop(axes, locus, codon, index, carriers_in, rng, **meta):
    cands = ed.codon_edits(axes, locus, codon, want=("nonsense",), index=index,
                           carriers_in=carriers_in, **meta)
    return cands[int(rng.integers(0, len(cands)))] if cands else None


def named_allele_set(editions=(wv.SECOND_EDITION,)):
    """`{drug: {(position, forward alt)}}` where the catalogue names the allele."""
    out = {}
    for e in editions:
        f = wv.load_variants(edition=e)
        f = f[(f.drug != "") & (f.n_positions == 1) & f.alt_fwd.notna()]
        for row in f.itertuples(index=False):
            if len(str(row.alt_fwd)) == 1:
                out.setdefault(row.drug, set()).add(
                    (int(row.genome_positions[0]), str(row.alt_fwd)))
    return out


# ---- one drug ------------------------------------------------------------------

def run_drug(drug, args, axes, ts, index, masks, pool, prepared, device):
    """Every arm for one checkpoint. Returns (record, edit rows)."""
    t0 = time.time()
    ckpt = Path(args.weights_dir) / args.run / drug / "best.pt"
    net, data, ck, _ts, split = rebuild(ckpt, device, ts=ts, split_file=args.split_file)
    cfg = ck["config"]
    if cfg["drugs"] != [drug]:
        raise SystemExit(f"{ckpt} is a model of {cfg['drugs']}, not {drug}")
    if list(cfg["loci"]) != list(axes.loci):
        raise SystemExit(f"{ckpt}: locus axis {cfg['loci']} is not the geometry's")
    fold = int(ck["fold"])
    thr = val_threshold(net, data, fold, device)

    # the baseline: this drug's TEST rows, once, through the trainer's own data
    # object, and the same rows again out of the cache slice the edits splice
    # into. The two must agree, which is the check that the splice path is the
    # path the weights were trained on.
    test_idx = data.test_idx
    in_pool = np.array([pool.row_of_id.get(data.ids[i], -1) for i in test_idx])
    if (in_pool < 0).any():
        if not pool.limit:
            raise SystemExit(f"{drug}: {int((in_pool < 0).sum())} TEST isolates are "
                             f"not in the pool; the split file disagrees with the cache")
        test_idx = test_idx[in_pool >= 0]
        in_pool = in_pool[in_pool >= 0]
    base_logits = score(net, {k: data.t[k][test_idx] for k in MODEL_KEYS}, device)
    pool_logits = score(net, pool.slice(np.sort(in_pool)), device)
    order = np.argsort(in_pool)
    dev = float(np.abs(base_logits[order, 0] - pool_logits[:, 0]).max())
    if not np.allclose(base_logits[order, 0], pool_logits[:, 0], atol=1e-4):
        raise SystemExit(f"{drug}: the cache slice scores differently from the "
                         f"trainer's own data object (max |dlogit| {dev:.2e})")

    y = data.Y[test_idx, 0]
    p_base = np.full(len(pool.rows), np.nan)
    l_base = np.full(len(pool.rows), np.nan)
    y_pool = np.full(len(pool.rows), -1.0)
    p_base[in_pool] = _sigmoid(base_logits[:, 0])
    l_base[in_pool] = base_logits[:, 0]
    y_pool[in_pool] = y
    ctx = {"test_s": (y_pool == SUSCEPTIBLE),
           "call_s": np.nan_to_num(p_base, nan=-1.0) >= thr["threshold"]}
    n_test_s = int(ctx["test_s"].sum())
    print(f"[is] {drug} fold {fold}: threshold {thr['threshold']:.2f} "
          f"(val sens {thr['val_sens']:.3f} spec {thr['val_spec']:.3f}), "
          f"{n_test_s} susceptible TEST isolates, "
          f"{int((ctx['test_s'] & ctx['call_s']).sum())} of them called S",
          flush=True)

    carriers_in = masks[drug]["train"]
    edits, refusals, arm_notes = [], {}, {}
    for arm in args.arms:
        # one stream per (seed, drug, arm), so an arm's synthetic edits and its
        # cell sample do not depend on which other arms were asked for
        rng = np.random.default_rng([args.seed, _seed_of(f"{drug}|{arm}")])
        got, note = build_arm(arm, drug, axes, index, carriers_in, prepared,
                              rng, args)
        ok = [e for e in got if e.ok]
        noop = [e for e in ok if e.is_noop]
        refusals[arm] = ed.refusal_tally(got)
        arm_notes[arm] = dict(note, n_resolved=len(got), n_editable=len(ok),
                              n_noop=len(noop),
                              noop_variants=[e.variant for e in noop])
        if args.max_cells and len(ok) > args.max_cells:
            keep = np.sort(rng.choice(len(ok), args.max_cells, replace=False))
            arm_notes[arm]["n_sampled"] = int(args.max_cells)
            ok = [ok[i] for i in keep]
        # a no-op cannot move a score; it is reported and kept out of the arm
        edits += [e for e in ok if not e.is_noop]
        arm_notes[arm]["n_scored"] = sum(1 for e in ok if not e.is_noop)

    rows, excluded, fixed = [], {}, {}
    for e in edits:
        sel, why = select_isolates(axes, pool, e, ctx, args.max_isolates, args.seed)
        # the first two reasons do not depend on the edit, so summing them over
        # 450 edits would be a meaningless number: they are reported once
        for k in ("not_test_susceptible", "baseline_call_r"):
            fixed[k] = int(why.pop(k))
        for k, v in why.items():
            excluded[k] = excluded.get(k, 0) + int(v)
        if not len(sel):
            excluded["no_isolate_left"] = excluded.get("no_isolate_left", 0) + 1
            continue
        base = pool.slice(sel)
        out = ed.edit_batch(axes, pool.seqs, sel, e, baseline=base)
        logits = score(net, out["batch"], device)[:, 0]
        p_edit, p0 = _sigmoid(logits), p_base[sel]
        rows += _edit_rows(e, sel, pool, thr["threshold"], l_base[sel], p0,
                           logits, p_edit, out)
    df = pd.DataFrame(rows)

    # the wiring test: a synonymous write must not move the logit at all
    wiring = synonymous_noop(axes, pool, net, device, ctx)

    rec = {
        "arch": "insilico_who", "drug": drug, "run": args.run,
        "checkpoint": str(ckpt), "fold": fold,
        "token_cache": ts.config["built"], "token_cache_key": args.cache_name,
        "genotype_dir": ts.config["genotype_dir"],
        "regulatory_dir": ts.config["regulatory_dir"],
        "regulatory_loci": list(ts.config["regulatory"]),
        "split_file": split,
        "val_ids_sha1": hashlib.sha1("\n".join(
            sorted(data.ids[i] for i in data.folds[fold][1])).encode()).hexdigest()[:12],
        "threshold": thr,
        "baseline_path_max_abs_dlogit": dev,
        "smoke_pool": int(pool.limit),
        "n_pool": int(len(pool.rows)), "n_test": int(len(test_idx)),
        "n_test_susceptible": n_test_s,
        "n_test_susceptible_called_s": int((ctx["test_s"] & ctx["call_s"]).sum()),
        "arms": arm_notes, "refusals": refusals,
        # per edit, summed over the edits scored; `exclusions_per_drug` are the
        # two reasons that are the same for every edit of this drug
        "exclusions": excluded, "exclusions_per_drug": fixed,
        "n_edits_attempted": len(edits),
        "catalogue_multi_position_rows": prepared["multi_position"].get(drug, 0),
        "max_isolates": args.max_isolates, "max_cells": args.max_cells,
        "seed": args.seed, "include_pooled": bool(args.include_pooled),
        "summary": summarise(df, args.n_boot, args.seed),
        "wiring_synonymous_noop": wiring,
        "carrier_check": carrier_check(drug, axes, index, masks, pool, ts, df,
                                       p_base, l_base, y_pool),
        "seconds": round(time.time() - t0, 1),
    }
    return rec, df


def _edit_rows(e, sel, pool, threshold, l0, p0, logits, p_edit, out):
    call = lambda p: "S" if p >= threshold else "R"                # noqa: E731
    # the binding constraint, where an edit touches two loci: the larger of the
    # baseline token counts, which is what `--max-isolates`' room test was on
    occ = np.max(np.stack([pool.n_occ[sel][:, pool.loci.index(l)] for l in e.loci]), 0)
    return [{
        "New_ID": pool.ids[i], "drug": e.drug, "source_drug": e.meta.get("source_drug",
                                                                         e.drug),
        "variant": e.variant, "gene": e.gene, "group": e.group, "effect": e.effect,
        "edition": e.edition, "arm": e.arm,
        "loci": "|".join(e.loci), "n_blocks": e.n_blocks,
        "genome_position": e.genome_position, "ref": e.ref, "alt": e.alt,
        "n_alt": e.n_alt, "alt_routes": "|".join(e.alts),
        "n_train_carriers": e.meta.get("n_train_carriers", 0),
        "n_test_carriers": e.meta.get("n_test_carriers", 0),
        "lineage_2_share": e.meta.get("lineage_2_share"),
        "n_source": e.meta.get("n_source", ""),
        "matched_to": e.meta.get("matched_to", ""),
        "is_pooled": bool(e.meta.get("is_pooled", False)),
        "seen_by_scoring_drug": e.meta.get("seen_by_scoring_drug", ""),
        "n_new_tokens": int(sum(v[k] for v in out["added"].values())),
        "n_occ_base": int(occ[k]),
        "p_s_base": float(p0[k]), "p_s_edit": float(p_edit[k]),
        "logit_base": float(l0[k]), "logit_edit": float(logits[k]),
        "d_logit": float(logits[k] - l0[k]),
        "d_p_r": float(p0[k] - p_edit[k]),
        "call_base": call(p0[k]), "call_edit": call(p_edit[k]),
    } for k, i in enumerate(sel)]


# ---- summaries -----------------------------------------------------------------

def isolate_bootstrap(frame, col="d_logit", n_boot=1000, seed=0):
    """Mean of `col` with a 95% interval from resampling the held-out ISOLATES.

    The bootstrap-over-isolates pattern of `experiments/confound_mask/readout.py`
    (`test_bootstrap`), clustered: an isolate is resampled with every edit scored
    on it, because the same isolate appears once per variant and those rows are
    not independent. CV error bars are never mixed into this -- there is no CV
    quantity here at all.
    """
    if not len(frame):
        return None
    v = frame[col].to_numpy(float)
    uniq, inv = np.unique(frame.New_ID.to_numpy(), return_inverse=True)
    g = len(uniq)
    # drawing `g` isolates with replacement and averaging their rows is the same
    # as weighting each isolate's row SUM and row COUNT by how often it was
    # drawn, so one multinomial gives every replicate at once
    s = np.bincount(inv, weights=v, minlength=g)
    n = np.bincount(inv, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(g, np.full(g, 1.0 / g), size=n_boot).astype(float)
    boots = (w @ s) / (w @ n)
    return {"mean": float(v.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n_isolates": int(g),
            "n_rows": int(len(v)), "n_boot": int(n_boot)}


def _cell_stats(g, n_boot, seed):
    flip = (g.call_base == "S") & (g.call_edit == "R")
    return {
        "n_cells": int(g.variant.nunique()), "n_rows": int(len(g)),
        "n_isolates": int(g.New_ID.nunique()),
        "d_logit_mean": float(g.d_logit.mean()),
        "d_logit_median": float(g.d_logit.median()),
        "d_p_r_mean": float(g.d_p_r.mean()),
        "d_p_r_median": float(g.d_p_r.median()),
        "flip_rate": float(flip.mean()),
        "n_flipped": int(flip.sum()),
        "bootstrap_d_logit": isolate_bootstrap(g, "d_logit", n_boot, seed),
    }


def summarise(df, n_boot=1000, seed=0):
    """Per arm, and per (arm, effect) -- arm A is NEVER pooled over effect.

    Half of arm A is premature stops and the token has a `consequence:nonsense`
    channel, so an arm-A mean is a mixture of "the model knows this variant" and
    "the model knows a stop codon is bad". Arm N is the stop stratum's control.
    """
    if not len(df):
        return {"by_arm": {}, "by_arm_effect": {}}
    by_arm = {a: _cell_stats(g, n_boot, seed) for a, g in df.groupby("arm")}
    by_ae = {f"{a}|{e}": _cell_stats(g, n_boot, seed)
             for (a, e), g in df.groupby(["arm", "effect"])}
    return {"by_arm": by_arm, "by_arm_effect": by_ae}


def carrier_check(drug, axes, index, masks, pool, ts, df, p_base, l_base, y_pool,
                  arm="A"):
    """Do our edited isolates score where the REAL carriers of that variant score?

    The strongest validity check available: 50 of the 243 merged arm-A cells have
    at least one genuine TEST carrier (PZA 26, RIF 9, ETO 6, INH 3, MFX 3, KAN 1,
    LFX 1, STM 1, CAP 0). If the edited isolates land somewhere else entirely,
    the splice is not faithful and nothing downstream can be read.

    One caveat travels with it: a real carrier is a whole isolate, usually with
    other resistance variants and often labelled R, so its score is expected to
    be at or below the edited score rather than equal to it. The labels and
    `n_occ` of the carriers are reported so that gap can be read rather than
    guessed at.
    """
    if not len(df):
        return {"cells": [], "n_cells": 0}
    a = df[(df.arm == arm) & (df.n_test_carriers > 0)]
    test_rows = np.flatnonzero(masks[drug]["test"])
    cells = []
    for variant, g in a.groupby("variant"):
        pos = int(g.genome_position.iloc[0])
        alt = str(g.alt.iloc[0])
        rows = np.intersect1d(ed.carrier_rows(axes, index, pos, alt), test_rows)
        ids = [ts.isolate_ids[i] for i in rows]
        idx = np.array([pool.row_of_id[i] for i in ids if i in pool.row_of_id], int)
        if not len(idx):
            continue
        lc, pc, yc = l_base[idx], p_base[idx], y_pool[idx]
        ok = ~np.isnan(lc)
        if not ok.any():
            continue
        cells.append({
            "variant": variant, "effect": str(g.effect.iloc[0]),
            "n_carriers_test": int(ok.sum()),
            "carrier_n_r": int((yc[ok] == 0).sum()), "carrier_n_s": int((yc[ok] == 1).sum()),
            "carrier_logit_median": float(np.median(lc[ok])),
            "carrier_p_s_median": float(np.median(pc[ok])),
            "carrier_n_occ_median": float(np.median(
                pool.n_occ[idx[ok]].sum(1))),
            "edited_n": int(len(g)),
            "edited_logit_median": float(g.logit_edit.median()),
            "edited_p_s_median": float(g.p_s_edit.median()),
            "edited_logit_base_median": float(g.logit_base.median()),
            "gap_edited_minus_carrier": float(g.logit_edit.median()
                                              - np.median(lc[ok])),
        })
    out = {"cells": cells, "n_cells": len(cells)}
    if len(cells) >= 2:
        e = np.array([c["edited_logit_median"] for c in cells])
        c = np.array([c["carrier_logit_median"] for c in cells])
        b = np.array([c0["edited_logit_base_median"] for c0 in cells])
        out["gap_median"] = float(np.median(e - c))
        out["gap_iqr"] = [float(np.percentile(e - c, 25)), float(np.percentile(e - c, 75))]
        out["spearman_edited_vs_carrier"] = _spearman(e, c)
        # the comparison that makes the gap readable: the UNEDITED isolates are
        # further from the carriers than the edited ones, or the edit did nothing
        out["gap_median_unedited"] = float(np.median(b - c))
    return out


def _spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def synonymous_noop(axes, pool, net, device, ctx, n_rows=32):
    """A coding synonymous edit must move the logit by EXACTLY zero.

    `tokenize_locus` drops `cons == SYN` before the 16-slot cap and counts
    `n_occ` after, so a synonymous change creates no token and does not even
    shift slot order: the spliced tensors are byte-identical and the logits are
    bit-identical. That makes it the harness's wiring test -- run every time, on
    the real model -- and never a negative control.
    """
    out = []
    rows = np.flatnonzero(ctx["test_s"])[:n_rows]
    if not len(rows):
        return out
    for locus in axes.loci:
        g = axes.geom[locus]
        if g.kind != "protein" or not len(g.codon_cols):
            continue
        found = None
        for codon in range(min(len(g.codon_cols), 400)):
            # `codon_edits` cannot produce one: it keeps only changes that make
            # a token, and a synonymous change makes none. That IS the claim.
            found = _syn_write(axes, locus, codon)
            if found is not None:
                break
        if found is None:
            continue
        base = pool.slice(rows)
        batch = ed.edit_batch(axes, pool.seqs, rows, found, baseline=base)
        same = all(np.array_equal(batch["batch"][f], base[f]) for f in ed.TOKEN_FIELDS)
        l0 = score(net, base, device)[:, 0]
        l1 = score(net, batch["batch"], device)[:, 0]
        out.append({"locus": locus, "variant": found.variant,
                    "genome_position": found.genome_position,
                    "tensors_identical": bool(same),
                    "max_abs_d_logit": float(np.abs(l1 - l0).max()),
                    "n_rows": int(len(rows))})
        if len(out) >= 3:
            break
    return out


def _syn_write(axes, locus, codon):
    """A synonymous single-base change at one codon, as an Edit (expected 0)."""
    g = axes.geom[locus]
    ref = axes.refs[locus]["dna"]
    cols = [int(c) for c in g.codon_cols[codon]]
    bases = [ref[c] for c in cols]
    for phase in range(3):
        col = g.reg_len + cols[phase]
        pos = axes.pos_of.get((locus, "dna", col))
        if pos is None or len(axes.pmap[pos]) != 1:
            continue                                   # keep the wiring test simple
        own = axes.pmap[pos][0]
        for b in "ACGT":
            if b == bases[phase]:
                continue
            cons, makes = ed._consequence(g, ref, col, b)
            if cons != "synonymous" or makes:
                continue
            fwd = b if own.strand == "+" else ed._complement(b)
            e = ed.edit_at(axes, pos, fwd, variant=f"{locus}_syn_c.{3 * codon + phase + 1}",
                           gene=locus, effect="synonymous_variant", arm="wiring",
                           synthetic=True)
            if e.ok and e.is_noop:
                return e
    return None


# ---- arms, assembled -----------------------------------------------------------

def build_arm(arm, drug, axes, index, carriers_in, prepared, rng, args):
    """The resolved edits of one arm for one drug, plus a note for the JSON."""
    if arm in PARKED:
        raise SystemExit(PARKED[arm])
    drop_pooled = not args.include_pooled
    if arm in ("A", "B"):
        frame = prepared[arm]
        got = _resolved(frame[frame.drug == drug], axes, arm, drop_pooled)
        return got, {"source": f"group 1/2, arm {arm}, editions merged "
                               f"(2nd preferred), pooled "
                               f"{'kept' if args.include_pooled else 'dropped'}"}
    if arm == "C":
        frame = prepared["C"]
        sub = frame[(frame.drug == drug) & (frame.arm == "A")
                    & (frame.consequence != "synonymous_variant")]
        got = _resolved(sub, axes, "C", drop_pooled)
        return got, {"source": "group 4/5, novel, non-synonymous only (24,859 of the "
                               "25,545 single-position group-4/5 rows are annotated "
                               "synonymous, which are exact no-ops and would pass a "
                               "negative control by construction)",
                     "n_candidates": int(len(sub))}
    if arm in ("D", "D2"):
        arm_a = [e for e in _resolved(prepared["A"][prepared["A"].drug == drug], axes,
                                      "A", drop_pooled) if e.ok and not e.is_noop]
        if arm == "D":
            got, misses = arm_d_edits(arm_a, axes, index, carriers_in,
                                      prepared["catalogue_pos"].get(drug, set()), rng)
            note = {"source": "a novel non-catalogue missense elsewhere in the same "
                              "locus, one per arm-A cell", "no_candidate": misses}
        else:
            got, misses = arm_d2_edits(arm_a, axes, index, carriers_in,
                                       prepared["named_alleles"], rng)
            note = {"source": "the same codon as an arm-A cell, a different "
                              "non-synonymous alt", "no_candidate": misses}
        return got, note
    if arm == "N":
        got = arm_n_edits(drug, axes, index, carriers_in, rng, args.arm_n)
        return got, {"source": "synthetic premature stops: random codons of a gene "
                               "whose LOF is not this drug's mechanism, and the last "
                               f"{int(LATE_FRACTION * 100)}% of codons of its own LOF "
                               f"gene ({LOF_GENE.get(drug, 'none')})",
                     "by_source": _count_meta(got, "n_source")}
    if arm == "F":
        frame = prepared["A"]
        sub = frame[frame.drug != drug]
        got = _resolved(sub, axes, "F", drop_pooled)
        seen = 0
        for e in got:
            e.meta["source_drug"] = e.drug
            e.drug = drug
            # novelty was judged against the SOURCE drug's training rows. This
            # drug has a different labelled cohort, so the same token can be in
            # ITS training set -- recorded per row, never assumed away.
            if e.ok:
                e.meta["seen_by_scoring_drug"] = bool(ed.seen_by(
                    axes, index, e.genome_position, e.alt, carriers_in))
                seen += int(e.meta["seen_by_scoring_drug"])
        return got, {"source": f"arm-A edits of the other drugs, scored by {drug}'s "
                               f"own checkpoint",
                     "n_candidates": int(len(sub)),
                     "n_seen_by_scoring_drug": seen}
    raise SystemExit(f"unknown arm {arm!r}; known arms are {ARMS} (E is parked)")


def _count_meta(edits, key):
    out = {}
    for e in edits:
        v = e.meta.get(key, "")
        out[v] = out.get(v, 0) + 1
    return out


# ---- CLI -----------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="v5_fixed_match_L2",
                    help="the run folder under --weights-dir; one checkpoint per drug")
    ap.add_argument("--weights-dir", default=str(paths.LF_WEIGHTS_DIR))
    ap.add_argument("--drugs", nargs="+", default=["all"])
    ap.add_argument("--arms", default=",".join(ARMS),
                    help=f"comma-separated, from {','.join(ARMS)}. E is accepted and "
                         f"refused with a pointer to IDEAS.md")
    ap.add_argument("--cells", default=None, help="the cell table (paths.WHO_CELLS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-isolates", type=int, default=400,
                    help="per (drug, variant, arm); 0 = no cap")
    ap.add_argument("--max-cells", type=int, default=400,
                    help="per (drug, arm); 0 = no cap. Arm C and arm F are the only "
                         "arms big enough to hit it")
    ap.add_argument("--arm-n", type=int, default=25,
                    help="synthetic stops per source per drug (arm N)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-pooled", action="store_true",
                    help="keep the four pooled `<gene>_p.Met1?` cells, whose grade is "
                         "on 'the start codon was hit' and not on the base written "
                         "(arm A 239 -> 243)")
    ap.add_argument("--split-file", default=None,
                    help="default: each checkpoint's own, which is stored RELATIVE")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--genotype-dir", default=None,
                    help="refused unless it is the directory the weights were "
                         "trained on")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-compress", action="store_true",
                    help="write <DRUG>_edits.csv rather than <DRUG>_edits.csv.gz")
    ap.add_argument("--smoke-pool", type=int, default=0,
                    help="load only the first N TEST isolates. A WIRING CHECK, not "
                         "a result: it is recorded in every JSON it touches")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    for a in args.arms:
        if a in PARKED:
            raise SystemExit(PARKED[a])
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}; known arms are {','.join(ARMS)}")
    return args


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # one checkpoint read first, only to find the cache every drug shares
    first = sorted(Path(args.weights_dir, args.run).glob("*/best.pt"))
    if not first:
        raise SystemExit(f"no checkpoints under {Path(args.weights_dir, args.run)}")
    ck0 = torch.load(first[0], map_location="cpu", weights_only=False)
    ts = load_tokens(ck0, args.token_cache, args.genotype_dir)
    args.cache_name = _cache_name(ck0, args.token_cache)
    drugs = (list(ts.drugs) if [d.lower() for d in args.drugs] == ["all"]
             else [d.upper() for d in args.drugs])

    axes = ed.locus_axes(ts.config["genotype_dir"], ts.config["regulatory_dir"],
                         ts.config["regulatory"], loci=ts.loci, verbose=True)
    index = wc.TokenIndex(ts)
    masks, _roles = wc.split_masks(ts, args.split_file or
                                   dict(ck0["args"])["split_file"], verbose=True)
    pool = Pool(axes, ts, masks, limit=args.smoke_pool)

    cells = wc.load_cells(args.cells)
    prepared = {"A": merged(cells, "A"), "B": merged(cells, "B"),
                "catalogue_pos": catalogue_positions(),
                "named_alleles": named_allele_set(),
                "multi_position": _multi_position_counts()}
    if "C" in args.arms:
        prepared["C"] = group45_cells(axes, index, masks)
    print(f"[is] arm A {len(prepared['A'])} cells, arm B {len(prepared['B'])}; "
          f"drugs with no arm A: "
          f"{sorted(set(drugs) - set(prepared['A'].drug))}", flush=True)

    index_rows, failed = [], []
    for drug in drugs:
        try:
            rec, df = run_drug(drug, args, axes, ts, index, masks, pool, prepared,
                               device)
        except SystemExit:
            raise
        except Exception as e:                                       # noqa: BLE001
            print(f"[is] FAILED {drug}: {type(e).__name__}: {e}", flush=True)
            failed.append(drug)
            continue
        (out_dir / f"{drug}.json").write_text(json.dumps(rec, indent=1, default=float)
                                              + "\n")
        # one row per (variant, isolate) is ~450 edits x 400 isolates per drug,
        # ~40 MB of highly repetitive text; gzip (the default) makes that ~3 MB,
        # which is what belongs in an experiments/ folder. `pd.read_csv` reads
        # either suffix without being told.
        # full precision, no `float_format`: the quantity of interest is a
        # DIFFERENCE of logits, and rounding the two logits to six significant
        # figures leaves a 5e-5 error in it -- larger than some of the effects
        name = f"{drug}_edits.csv" + ("" if args.no_compress else ".gz")
        df.to_csv(out_dir / name, index=False)
        for arm, s in rec["summary"]["by_arm"].items():
            print(f"[is] {drug:14s} arm {arm:2s} {s['n_cells']:4d} cells x "
                  f"{s['n_isolates']:4d} isolates: d_logit {s['d_logit_mean']:+.3f} "
                  f"[{s['bootstrap_d_logit']['lo']:+.3f}, "
                  f"{s['bootstrap_d_logit']['hi']:+.3f}] "
                  f"dP(R) {s['d_p_r_mean']:+.3f} flip {s['flip_rate']:.1%}", flush=True)
        index_rows.append({"drug": drug, "fold": rec["fold"],
                           "threshold": rec["threshold"]["threshold"],
                           "n_rows": int(len(df)),
                           "carrier_cells": rec["carrier_check"]["n_cells"],
                           "seconds": rec["seconds"]})
        print(f"[is] {drug}: {len(df)} edit rows in {rec['seconds']:.0f} s", flush=True)
    if index_rows:
        pd.DataFrame(index_rows).to_csv(out_dir / "index.csv", index=False)
    if failed:
        print(f"[is] FAILED drugs: {failed}", flush=True)
    return 1 if failed else 0


def _cache_name(ck, token_cache=None):
    from models.locusfusion.tokenizer import LOCI_19, cache_key, regulatory_for
    a = dict(ck["args"])
    drugs = [d.upper() for d in (a.get("input_drugs") or a["drugs"])]
    key = cache_key(drugs=drugs, loci=list(LOCI_19),
                    regulatory=regulatory_for(drugs, LOCI_19), V=MAX_VARIANTS,
                    drop=True, res=True, geno=str(a["genotype_dir"]),
                    reg=str(a["regulatory_dir"]),
                    pheno=str(paths.REAL_PHENOTYPE_CSV), version=1)
    tag = drugs[0] if len(drugs) == 1 else f"multidrug{len(drugs)}"
    return f"tokens_{tag}_nosyn_res_{key}.npz"


def _multi_position_counts(groups=wv.MARKER_GROUPS):
    """`{drug: n}` group-1/2 catalogue rows that name more than one position.

    `who_cells.candidates` drops these before a row can become a cell, so they
    never reach `resolve` and never land in an arm's refusal tally -- but
    `multi_position` is one of this harness's refusals, and a count that
    silently omitted them would overstate how much of the catalogue was asked.
    Reported once per drug, not per arm, because the drop happens before an arm
    is assigned.
    """
    out = {}
    for edition in wv.EDITIONS:
        f = wv.load_variants(edition=edition)
        f = f[(f.drug != "") & f.confidence_group.isin(list(groups))
              & (f.n_positions > 1)]
        for drug, n in f.drug.value_counts().items():
            out[drug] = out.get(drug, 0) + int(n)
    return out


def _seed_of(text):
    """A stable 31-bit seed from a string (`hash()` is salted per process)."""
    return int(hashlib.sha1(str(text).encode()).hexdigest()[:8], 16) % (2 ** 31)


if __name__ == "__main__":
    raise SystemExit(main())
