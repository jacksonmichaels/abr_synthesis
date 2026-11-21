"""The identity gate for `tokenizer.tokenize_locus`.

The per-locus body of `build_tokens` was extracted into a module-level
`tokenize_locus` so that one locus can be re-tokenised on demand (an arbitrary
subset of rows, from edited sequence matrices). Everything that would be built
on top of that re-tokenisation is scored with weights trained on the cache on
disk, so the extraction has to be bit-identical to what the cache holds, not
merely close: one channel out of place and every downstream number is silently
wrong. This test is that gate. It is the same move, and the same justification,
as `LocusFusionNet.forward` -> `encode_loci` / `fuse` / `readout`.

What it checks, against the cache the `v5_fixed_match_L2` checkpoints record
(`tokens_multidrug11_nosyn_res_6e00647ca1.npz`, built 2026-11-17):

  * all 19 loci re-tokenised for 50 cached isolates, byte-compared on `feat`,
    `coord`, `valid`, `site_pos` and `n_occ`. The rows include each locus's
    busiest isolate and the busiest overall, so no locus compares all-zeros to
    all-zeros and the 16-slot cap is exercised; a second test reads off which
    channels the compared tokens actually touch;
  * the recomputed geometry: `LocusGeometry.kept` against `ts.kept`, and
    `g.note` against `config["frames"][locus]`;
  * the synonymous no-op: a coding synonymous substitution produces no token
    at all, so the locus's tokens come back byte-identical (`build_tokens`
    drops `cons == SYN` and counts `n_occ` after that filter). A missense
    substitution at the same codon is run as a control, so the no-op assert
    cannot pass vacuously.

READ-ONLY. It loads the cache through `tokenizer.load_or_build` with the
cache's own `genotype_dir` / `regulatory_dir` and `paths.REAL_PHENOTYPE_CSV`,
after asserting the keyed file is already on disk, and it disables
`TokenSet.save` for the life of the process so a key that missed could not
spend 85 s and 1.1 GB writing a new cache. Nothing here trains, writes or
submits.

Reads the real alignments (the 1.1 GB cache + the 19 gene and 17 promoter
FASTAs), so it is slower and heavier than the rest of the suite: ~2.5 min and
1.6 GB peak (~20 s once the FASTAs are in page cache). CPU, no allocation
needed. Runs without pytest, like the rest:

    python models/locusfusion/tests/test_insilico.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import paths                                                 # noqa: E402
from modalities.biochem import CODON_TABLE                               # noqa: E402
from modalities.sequences import (load_sequence_df,                      # noqa: E402
                                  reference_row)
from models.locusfusion import tokenizer as tk                           # noqa: E402
from models.locusfusion.layout import (MISSENSE, NONSENSE, OTHER,        # noqa: E402
                                       SLOTS, SYN)

#: the cache `outputs/model_weights_lf/v5_fixed_match_L2/<DRUG>/best.pt` was trained on.
#: Two `multidrug11` caches exist with different keys; this is the one those
#: checkpoints' `token_config` records (built 2026-11-17 17:53:59).
CACHE = "tokens_multidrug11_nosyn_res_6e00647ca1.npz"
N_ROWS = 50                      # isolates the identity check covers
SEED = 0


def _refuse_save(self, path):                                            # pragma: no cover
    raise AssertionError(f"this test must never build or write a token cache (tried {path})")


def _subset_matrix(seqs, rows, width):
    """`_char_matrix` on `rows` of `seqs`, padded out to the full cohort width.

    The full build sizes the matrix on the whole cohort's longest row and
    zero-fills the rest, so a subset has to be padded back to that width or the
    locus geometry (and every column index derived from it) would shift.
    """
    raw, up, lens = tk._char_matrix([seqs[i] for i in rows])
    pad = width - raw.shape[1]
    assert pad >= 0, f"subset wider ({raw.shape[1]}) than the cohort ({width})"
    if pad:
        raw = np.pad(raw, ((0, 0), (0, pad)))
        up = np.pad(up, ((0, 0), (0, pad)))
    return raw, up, lens


_CTX = {}


def ctx():
    """The cached TokenSet, the rows under test, and every locus re-tokenised.

    Built once and shared: the cache is 1.1 GB and the alignments are on
    /project.
    """
    if _CTX:
        return _CTX["v"]
    t0 = time.time()
    tk.TokenSet.save = _refuse_save                   # read-only for the whole process

    # the cache's own inputs, read from its metadata (not from a path guess)
    path = Path(paths.LF_TOKEN_CACHE) / CACHE
    assert path.exists(), f"no {CACHE} in {paths.LF_TOKEN_CACHE}"
    with np.load(path, allow_pickle=False) as z:
        cfg = json.loads(str(z["meta"]))["config"]
    geno, reg_dir = cfg["genotype_dir"], cfg["regulatory_dir"]
    pheno = paths.REAL_PHENOTYPE_CSV
    assert pheno == cfg["phenotype_csv"], f"{pheno} != the cache's {cfg['phenotype_csv']}"

    # the key must already resolve to that file, so load_or_build cannot build
    drugs = list(cfg["drugs"])
    key = tk.cache_key(drugs=drugs, loci=list(tk.LOCI_19),
                       regulatory=tk.regulatory_for(drugs, tk.LOCI_19),
                       V=tk.MAX_VARIANTS, drop=True, res=True, geno=str(geno),
                       reg=str(reg_dir), pheno=str(pheno), version=1)
    assert f"tokens_multidrug{len(drugs)}_nosyn_res_{key}.npz" == CACHE, \
        f"these inputs key to {key}, not {CACHE}"
    ts = tk.load_or_build(paths.LF_TOKEN_CACHE, drugs, geno, pheno, reg_dir)
    print(f"  [ctx] cache {ts.n} isolates x {len(ts.loci)} loci, {time.time() - t0:.0f} s",
          flush=True)

    # the rows. A locus with no token in the sample would compare all-zeros to
    # all-zeros, so take each locus's busiest isolate; then the busiest overall
    # (the 16-slot cap); then a seeded spread of the cohort.
    want = [int(ts.n_occ[:, li].argmax()) for li in range(len(ts.loci))]
    want += list(np.argsort(-ts.n_occ.sum(1), kind="stable")[:10])
    # a nonsense token is rare enough to miss a random sample; take two rows
    # that have one, so that consequence channel is compared too
    nonsense = ts.feat[:, :, :, SLOTS["consequence"][0] + NONSENSE] == 1.0
    want += list(np.unique(np.nonzero(nonsense)[0])[:2])
    rows = np.unique(want)
    spread = np.random.RandomState(SEED).choice(
        np.setdiff1d(np.arange(ts.n), rows), N_ROWS - len(rows), replace=False)
    rows = np.unique(np.concatenate([rows, spread]))
    assert len(rows) == N_ROWS

    out = {}
    for li, locus in enumerate(ts.loci):
        ref = reference_row(geno, locus)
        seqs = load_sequence_df(geno, [locus])[0].reindex(ts.isolate_ids).fillna("")[locus]
        width = max(int(max(len(s) for s in seqs.values)), 1)
        raw, up, lens = _subset_matrix(seqs.values, rows, width)
        occ_d = tk._occupied(up, lens, ref)
        if locus in ts.regulatory:
            rref = reference_row(reg_dir, locus)
            rseqs = (load_sequence_df(reg_dir, [locus])[0]
                     .reindex(ts.isolate_ids).fillna("")[locus])
            rwidth = max(int(max(len(s) for s in rseqs.values)), 1)
            rraw, rup, rlens = _subset_matrix(rseqs.values, rows, rwidth)
            occ_r = tk._occupied(rup, rlens, rref)
        else:
            rraw = np.zeros((len(rows), 0), np.uint8)
            occ_r = np.zeros((len(rows), 0), bool)
        g = tk.locus_geometry(locus, raw.shape[1], ref, geno, occ_r.shape[1], reg_dir)
        out[locus] = dict(g=g, ref=ref, raw=raw, up=up, lens=lens, rraw=rraw,
                          occ_r=occ_r, occ_d=occ_d,
                          tok=tk.tokenize_locus(g, raw, up, lens, rraw, occ_r, occ_d))
    print(f"  [ctx] {len(rows)} isolates x {len(ts.loci)} loci re-tokenised, "
          f"{time.time() - t0:.0f} s", flush=True)
    _CTX["v"] = dict(ts=ts, cfg=cfg, rows=rows, out=out, geno=geno, reg=reg_dir)
    return _CTX["v"]


# ---- the identity gate ---------------------------------------------------------
def test_a_the_cache_is_the_one_the_weights_were_trained_on():
    c = ctx()
    assert c["cfg"]["built"] == "2026-11-17 17:53:59"
    assert c["cfg"]["n_isolates"] == c["ts"].n == 17942
    assert c["ts"].loci == list(tk.LOCI_19) and len(c["ts"].loci) == 19
    assert c["cfg"]["token_channels"] == tk.C_BASE == 49
    assert c["cfg"]["max_variants"] == tk.MAX_VARIANTS == 16
    assert c["cfg"]["drop_synonymous"] and c["cfg"]["keep_residue"]
    # all 19 loci are genome-anchored in this cache
    assert all(f["genome_anchored"] for f in c["cfg"]["frames"].values())


def test_b_every_locus_retokenises_to_the_cached_tokens():
    c = ctx()
    ts, rows = c["ts"], c["rows"]
    per_locus = {}
    for li, locus in enumerate(ts.loci):
        t = c["out"][locus]["tok"]
        for field, cached in (("feat", ts.feat[rows, li]), ("coord", ts.coord[rows, li]),
                              ("valid", ts.valid[rows, li]), ("site_pos", ts.site_pos[rows, li]),
                              ("n_occ", ts.n_occ[rows, li])):
            assert t[field].shape == cached.shape, f"{locus} {field} {t[field].shape}"
            assert t[field].dtype == cached.dtype, f"{locus} {field} {t[field].dtype}"
            assert np.array_equal(t[field], cached), f"{locus} {field} differs from the cache"
        per_locus[locus] = int(t["valid"].sum())
    # every locus carries tokens in this sample, so none of the 19 comparisons
    # above is all-zeros against all-zeros
    assert min(per_locus.values()) > 0, \
        f"no token at all for {[l for l, n in per_locus.items() if not n]}"
    assert (ts.n_occ[rows] > tk.MAX_VARIANTS).any(), "no over-cap row in the sample"
    print(f"  {len(rows)} isolates x {len(ts.loci)} loci, {sum(per_locus.values())} tokens "
          f"identical; per locus " + " ".join(f"{l}={n}" for l, n in per_locus.items()),
          flush=True)


def test_b2_the_compared_tokens_use_the_channels_they_are_meant_to():
    """What the byte-comparison actually covers, read off the cached slice."""
    c = ctx()
    ts, rows = c["ts"], c["rows"]
    f = ts.feat[rows][ts.valid[rows]]                 # (n_tokens, C_BASE)
    # z-scored properties take either sign, so count magnitude, not sum
    hit = {k: float(np.abs(f[:, a:b]).sum()) for k, (a, b) in SLOTS.items()}
    print("  " + " ".join(f"{k}={int(v)}" for k, v in hit.items()), flush=True)
    for k in ("dna", "regulatory", "bio", "consequence", "phase", "residue"):
        assert hit[k] > 0, f"no token in the sample touches the {k} channels"
    # the tokenizer never writes is_null -- the model adds that token at batch time
    assert hit["is_null"] == 0
    # every consequence class but the one that cannot exist
    cons = f[:, SLOTS["consequence"][0]:SLOTS["consequence"][1]].sum(0)   # one-hot

    assert cons[SYN] == 0, "a synonymous token is in the cache"
    for i in (MISSENSE, NONSENSE, OTHER):
        assert cons[i] > 0, f"no {('syn', 'missense', 'nonsense', 'other')[i]} token in the sample"
    assert (ts.site_pos[rows][ts.valid[rows]] >= 0).any(), "no token has a distance-table index"
    assert set(ts.locus_kind) >= {"protein", "rrna"}, "the 19 are all one kind"


def test_c_the_recomputed_geometry_matches_the_cache():
    c = ctx()
    ts = c["ts"]
    for li, locus in enumerate(ts.loci):
        g = c["out"][locus]["g"]
        assert g.kept == ts.kept[li], f"{locus}: kept {g.kept} != cached {ts.kept[li]}"
        assert g.note == c["cfg"]["frames"][locus], f"{locus}: frame note differs"
        assert g.kind == ts.locus_kind[li], locus


# ---- the synonymous no-op ------------------------------------------------------
def _clean_codon_edit(g, up, lens, ref):
    """(row, codon, col, syn_base, mis_base) for one codon that reads H37Rv.

    A codon the isolate has not already changed, on a residue with a
    synonymous alternative, plus a missense base at the same codon for the
    control.
    """
    rb = np.frombuffer(ref.encode("ascii"), np.uint8)
    for row in range(up.shape[0]):
        for ci, cols in enumerate(g.codon_cols):
            if cols.max() >= lens[row] or not np.array_equal(up[row, cols], rb[cols]):
                continue
            codon = "".join(chr(b) for b in rb[cols])
            aa = CODON_TABLE.get(codon)
            if aa is None or aa == "*" or any(ch not in "ACGT" for ch in codon):
                continue
            syn = mis = None
            for pos in range(3):
                for b in "ACGT":
                    if b == codon[pos]:
                        continue
                    alt = CODON_TABLE[codon[:pos] + b + codon[pos + 1:]]
                    if alt == aa and syn is None:
                        syn = (int(cols[pos]), b)
                    elif alt != aa and alt != "*" and mis is None:
                        mis = (int(cols[pos]), b)
            if syn and mis:
                return row, ci, codon, aa, syn, mis
    return None


def test_d_a_synonymous_substitution_produces_no_token():
    """`build_tokens` drops `cons == SYN` BEFORE it counts `n_occ`, so a coding
    synonymous change creates no token and does not even shift the 16 slots."""
    c = ctx()
    found = 0
    for locus in c["ts"].loci:
        d = c["out"][locus]
        g = d["g"]
        if g.kind != "protein":
            continue
        hit = _clean_codon_edit(g, d["up"], d["lens"], d["ref"])
        if hit is None:
            continue
        row, ci, codon, aa, (col_s, b_s), (col_m, b_m) = hit
        assert g.keep[g.reg_len + col_s], f"{locus}: edited column is de-duplicated away"

        def retokenise(col, b):
            raw, up = d["raw"].copy(), d["up"].copy()
            raw[row, col] = up[row, col] = ord(b)
            return tk.tokenize_locus(g, raw, up, d["lens"], d["rraw"], d["occ_r"],
                                     tk._occupied(up, d["lens"], d["ref"]))

        syn = retokenise(col_s, b_s)
        for field in ("feat", "coord", "valid", "site_pos", "n_occ"):
            assert np.array_equal(syn[field], d["tok"][field]), \
                f"{locus} codon {ci} {codon}->{b_s}: synonymous edit moved {field}"
        # the control: the same codon, a missense base, must change something
        mis = retokenise(col_m, b_m)
        assert not np.array_equal(mis["feat"], d["tok"]["feat"]), \
            f"{locus} codon {ci}: missense edit changed nothing -- the edit never landed"
        print(f"  {locus:6s} codon {ci} {codon} ({aa}) syn {b_s} @col {col_s} -> no token; "
              f"missense {b_m} @col {col_m} -> {int(mis['n_occ'][row] - d['tok']['n_occ'][row]):+d}"
              f" token", flush=True)
        found += 1
        if found == 3:
            break
    assert found, "no clean coding codon found in the sample -- claim unverified"


def _run_standalone():
    fails = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:                                           # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{fails} failed")
    return fails


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
