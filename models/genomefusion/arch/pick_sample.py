"""Rank test isolates for the LocusFusion / GenomeFusion matrix maps.

    sbatch --job-name=map_pick --mem=16G -t 00:20:00 job.sbatch \
        python -m models.genomefusion.arch.pick_sample --drug KANAMYCIN

A candidate is a resistant test isolate that both runs call resistant. They are
ranked so that the first ones have variant tokens in several loci, at least one
of them in a regulatory locus, and few enough rows to fit a poster.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from common import matrix_map as mm
from models.genomefusion.arch import fig_map as gf
from models.genomefusion.data import (BatchBuilder, TokenStore, predictions_convention,
                                      to_repo_convention)
from models.genomefusion.partition import load_or_build
from models.locusfusion.arch import fig_map as lf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drug", default=gf.DRUG)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args(argv)
    drug = a.drug.upper()
    lf_ckpt, lf_pred = lf._paths(lf.RUN, drug)
    A = pd.read_csv(lf_pred, dtype={"New_ID": str}).set_index("New_ID")
    gf_pred = gf.RESULTS / gf.RUN / f"{drug}_test_predictions.csv"
    B = pd.read_csv(gf_pred, dtype={"New_ID": str}).set_index("New_ID")
    # a GenomeFusion CSV written before 2026-11-22 is the complement of the repo
    # convention on both columns; after this both runs are R=0 / S=1
    B = to_repo_convention(B, [drug], predictions_convention(gf_pred))
    J = A.join(B, lsuffix="_lf", rsuffix="_gf", how="inner")
    J = J[(J[f"y_{drug}_lf"] == 0) & (J[f"y_{drug}_gf"] == 0)
          & (J[f"P_S_{drug}_lf"] < 0.2) & (J[f"P_S_{drug}_gf"] < 0.2)]
    print(f"{drug}: {len(J)} resistant test isolates called resistant by both runs")

    ck = torch.load(lf_ckpt, map_location="cpu", weights_only=False)
    cache = lf._find_cache(ck)
    meta = lf._meta(cache)
    at = {s: i for i, s in enumerate(meta["isolate_ids"])}
    valid = mm.memmap_npz(cache, "valid")
    feat = mm.memmap_npz(cache, "feat")
    reg0, reg1 = lf.SLOTS["regulatory"]

    gck = torch.load(gf.ROOT / "outputs" / "model_weights_gf" / gf.RUN / drug / "best.pt",
                     map_location="cpu", weights_only=False)
    part = load_or_build(gck["args"]["partition_cache"])
    loci = np.asarray(gck["loci"], np.int64)
    store = TokenStore(gck["args"]["tokens"])
    bb = BatchBuilder(store, part, loci=loci, device="cpu")

    rows = []
    for iso in J.index:
        if iso not in at or iso not in store.index:
            continue
        v = np.asarray(valid[at[iso]])                       # (L, V)
        f = np.asarray(feat[at[iso]])
        lf_reg = int((f[..., reg0:reg1].any(-1) & v).sum())
        r = store.index[iso]
        g = bb.tok_rows[bb.tok_off[r]:bb.tok_off[r + 1]]
        gl = store.tok["locus"][g]
        active = sorted(set(int(x) for x in gl))
        gf_reg = sum(part.loci[i].kind == "intergenic" for i in active)
        rows.append(dict(iso=iso, lf_tok=int(v.sum()), lf_loci=int(v.any(1).sum()),
                         lf_reg=lf_reg, gf_tok=len(g), gf_loci=len(active), gf_ig=gf_reg,
                         p_s_lf=float(J.loc[iso, f"P_S_{drug}_lf"]),
                         p_s_gf=float(J.loc[iso, f"P_S_{drug}_gf"]),
                         gf_names=",".join(gf.locus_label(part.loci[i]) for i in active),
                         lf_names=",".join(l for l, on in zip(meta["loci"], v.any(1)) if on)))
    T = pd.DataFrame(rows)
    ok = T[(T.lf_tok.between(8, 30)) & (T.gf_tok.between(8, 34)) & (T.lf_reg > 0)
           & (T.gf_ig > 0)]
    print(f"{len(T)} in both stores; {len(ok)} with 8-30 LF tokens, 8-34 GF tokens and a "
          f"regulatory token in each")
    ok = ok.assign(score=ok.lf_loci + ok.gf_loci).sort_values(
        ["score", "iso"], ascending=[False, True])
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(ok.head(a.top).drop(columns=["gf_names", "lf_names"]).to_string(index=False))
    for _, r in ok.head(a.top).iterrows():
        print(f"{r.iso}\n  LF loci: {r.lf_names}\n  GF loci: {r.gf_names}")
    print("token-count distribution over all candidates:")
    print(T[["lf_tok", "lf_loci", "lf_reg", "gf_tok", "gf_loci", "gf_ig"]].describe().to_string())


if __name__ == "__main__":
    main()
