"""
What does a trained DrugFusion model actually read out of a drug vector?

Two scoring-time probes on an existing checkpoint. Neither trains anything, so
both are cheap and neither can disturb a run:

**The exchange matrix.** One forward pass over the TEST isolates produces a
logit column for every drug the model knows. AUC of column *j* against drug
*d*'s labels, for every (d, j), is then "how well does drug j's vector score
drug d's phenotype". The diagonal is the model's own score. A held-out drug
whose own column is not better than the other columns was not scored through
anything drug-specific; a TRAINED drug whose own column wins only tells us the
identity is learnable, which it is.

**Block knockout.** The drug vector is a sum of three blocks -- gene
annotation, the learned drug class, the six chemistry descriptors
(`DenseDrugTokenTower.BLOCKS`). Zeroing a block at scoring time, with the
weights untouched, gives the AUC the model reaches without it. Zeroing all
three makes u_d a constant: the model can then produce only ONE score for every
drug, which is the drug-blind floor each per-drug AUC has to be read against.

Knockout is the same mechanism as the `--drug-block-ablate` training arm
(`models/drugfusion/network.py`), applied after the fact. It is NOT the same
measurement: ablating at training time lets the rest of the model adapt, and
knocking out at scoring time does not.

    python -m models.drugfusion.vector_probe --runs df_H_AMIKACIN_A3_L2 ... \
        --out experiments/drug_generalisation/results/probe

Writes one `<run>.json` per run plus `probe.csv`, the long form of every
(run, target drug, vector) AUC. Needs the token cache, so it runs as a job,
never on the login node.
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import paths
from common.training.multimodal import _metrics
from models.drugfusion import features as ft
from models.drugfusion import representations as reps
from models.drugfusion.network import DenseDrugTokenTower, DrugFusionNet
from models.locusfusion.network import LF_DEFAULTS
from models.locusfusion.tokenizer import load_or_build
from models.locusfusion.train import Data

BLOCKS = DenseDrugTokenTower.BLOCKS
#: every knockout reported, in order: nothing, one block, two, all three
KNOCKOUTS = ([()] + [(b,) for b in BLOCKS]
             + [tuple(c) for c in combinations(BLOCKS, 2)] + [tuple(BLOCKS)])


def rebuild(ckpt, device, phenotype_csv=None, token_cache=None, locus_mask="as_trained"):
    """The checkpoint's model and its TEST data, from the checkpoint itself.

    Everything structural comes out of `ck["config"]` and `ck["args"]`, so a
    run's own flags (held-out drugs, the confound mask, an arm's prior, a block
    ablation) are reproduced rather than assumed.

    `locus_mask` overrides the confound mask the run was trained with: the mask
    holds no parameters, so a model trained without one can be read WITH one and
    the other way round (`net.locus_mask_mode`). The default reproduces the run.
    """
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, sd, a = ck["config"], ck["state_dict"], dict(ck.get("args") or {})
    drugs = list(cfg["drugs"])
    # older checkpoints recorded --hold-out as one string, newer ones as a list;
    # iterating the string would give its letters
    ho = a.get("hold_out") or []
    held = [d.upper() for d in ([ho] if isinstance(ho, str) else ho)]
    trained = [d for d in drugs if d not in set(held)]
    # the extra drugs are not in the default feature table; a run that used them
    # recorded them in its own drug list
    if set(drugs) - set(ft.DRUGS):
        ft.enable_extra_drugs()

    rep = cfg["drug_repr"]["repr"]
    kw = {"fit_drugs": trained, "shuffle_seed": a.get("shuffle_features")}
    if rep == "vector":
        kw["blocks"] = a.get("features", "all")
    elif rep == "onehot":
        kw = {}
    feats = reps.build(rep, drugs, **kw)

    cap = {k: cfg[k] for k in LF_DEFAULTS if k in cfg}
    arr = lambda v: None if v is None else np.asarray(v)              # noqa: E731
    net = DrugFusionNet(
        cfg["loci"], np.asarray(ck["kept"]), drugs, feats, arm=cfg["arm"],
        prox=(sd["geno.prox"].numpy() if "geno.prox" in sd else None),
        dist_drugs=cfg["dist_drugs"], max_variants=cfg["max_variants"],
        drug_d=cfg.get("drug_d", 0), drug_encoder=cfg.get("drug_encoder", 1),
        n_latents=cfg.get("n_latents", 8), latent_layers=cfg.get("latent_layers", 1),
        target_mask=arr(cfg.get("target_mask")),
        locus_mask=arr(cfg.get("locus_mask") if isinstance(locus_mask, str) else locus_mask),
        drug_block_dropout=cfg.get("drug_block_dropout", 0.0),
        drug_block_ablate=cfg.get("drug_block_ablate", ""), **cap)
    if isinstance(locus_mask, str):
        net.load_state_dict(sd)
    else:
        # the injected mask is the only state_dict entry that may differ
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = (set(missing) | set(unexpected)) - {"locus_mask"}
        if bad:
            raise ValueError(f"state_dict mismatch beyond the mask: {sorted(bad)}")
    net.to(device).eval()

    pheno = str(phenotype_csv or a.get("phenotype_csv") or paths.REAL_PHENOTYPE_CSV)
    ts = load_or_build(token_cache or a.get("token_cache") or str(paths.LF_TOKEN_CACHE),
                       drugs, a.get("genotype_dir") or paths.REAL_GENOTYPE_DIR, pheno,
                       a.get("regulatory_dir") or paths.ATG_REGULATORY_DIR)
    split = a.get("split_file") or str(Path(a.get("split_dir") or paths.SPLIT_DIR)
                                       / "MULTIDRUG.csv")
    data = Data(ts, drugs, split, device)
    return net, data, drugs, held, trained, cfg, pheno, split


def logit_columns(net, data, idx, bs=512):
    """(n_test, n_drugs): one logit column per drug the model knows, one pass."""
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = data.batch(idx[s:s + bs])
            out.append(net(**{k: b[k] for k in b}).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(net.drugs)))


def auc_matrix(Y, logits, drugs):
    """{target drug: {vector drug: AUC}} over the test rows that have a label."""
    P = 1.0 / (1.0 + np.exp(-logits))
    return {d: {v: _metrics(Y[:, i], P[:, j])["auc"] for j, v in enumerate(drugs)}
            for i, d in enumerate(drugs)}


def probe_run(run, weights_dir, device, phenotype_csv=None, token_cache=None, tag="MULTIDRUG"):
    ckpt = Path(weights_dir) / run / tag / "best.pt"
    t0 = time.time()
    net, data, drugs, held, trained, cfg, pheno, split = rebuild(
        ckpt, device, phenotype_csv, token_cache)
    ti = data.test_idx
    Y = data.Y[ti]
    n_lab = {d: int((Y[:, i] != -1).sum()) for i, d in enumerate(drugs)}
    n_res = {d: int((Y[:, i] == 0).sum()) for i, d in enumerate(drugs)}

    out = {"run": run, "checkpoint": str(ckpt), "fold": cfg.get("fold"),
           "arm": cfg["arm"], "drug_repr": cfg["drug_repr"]["repr"],
           "drugs": drugs, "trained_drugs": trained, "held_out_drugs": held,
           "phenotype_csv": pheno, "split_file": split,
           "n_test": int(len(ti)), "n_labelled": n_lab, "n_resistant": n_res,
           "block_ablate_at_training": cfg.get("drug_block_ablate", ""),
           "blocks": list(BLOCKS), "knockout": {}}

    base_ablate = net.drug_tower.block_ablate if net.repr_kind == "dense_tokens" else None
    for ko in KNOCKOUTS:
        if ko and net.repr_kind != "dense_tokens":
            break                      # only a dense vector has the three blocks
        if net.repr_kind == "dense_tokens":
            net.drug_tower.block_ablate = tuple(dict.fromkeys(tuple(base_ablate) + ko))
        key = "none" if not ko else ",".join(ko)
        out["knockout"][key] = auc_matrix(Y, logit_columns(net, data, ti), drugs)
    if net.repr_kind == "dense_tokens":
        net.drug_tower.block_ablate = base_ablate

    out["exchange"] = out["knockout"]["none"]
    out["seconds"] = time.time() - t0
    return out


def long_form(records):
    """One row per (run, knockout, target drug, vector drug)."""
    rows = []
    for r in records:
        held = set(r["held_out_drugs"])
        for ko, mat in r["knockout"].items():
            for d, by_vec in mat.items():
                for v, auc in by_vec.items():
                    rows.append({"run": r["run"], "knockout": ko, "drug": d, "vector": v,
                                 "own": v == d, "held_out": d in held,
                                 "vector_held_out": v in held, "auc": auc,
                                 "n_labelled": r["n_labelled"][d],
                                 "n_resistant": r["n_resistant"][d]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folder names")
    ap.add_argument("--weights-dir", default=str(paths.RESULTS_DIR.parent / "model_weights_df"))
    ap.add_argument("--tag", default="MULTIDRUG")
    ap.add_argument("--phenotype-csv", default=None,
                    help="the table the run trained on; an --extra-drugs run needs the "
                         "updated one, or its token cache key will not match")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, failed = [], []
    for run in args.runs:
        try:
            r = probe_run(run, args.weights_dir, args.device, args.phenotype_csv,
                          args.token_cache, args.tag)
        except Exception as e:                                           # noqa: BLE001
            print(f"[probe] FAILED {run}: {type(e).__name__}: {e}", flush=True)
            failed.append(run)
            continue
        (out_dir / f"{run}.json").write_text(json.dumps(r, indent=1))
        records.append(r)
        blind = r["knockout"][",".join(BLOCKS)]
        for d in r["held_out_drugs"] or r["trained_drugs"][:0]:
            own = r["exchange"][d][d]
            best = max((v for k, v in r["exchange"][d].items() if k != d),
                       key=lambda x: -1 if x != x else x, default=float("nan"))
            print(f"[probe] {run} {d:26s} own {own:.4f} | best other vector {best:.4f} "
                  f"| drug-blind {blind[d][d]:.4f}", flush=True)
        print(f"[probe] {run}: {len(r['drugs'])} drugs, {len(r['knockout'])} knockouts, "
              f"{r['seconds']:.1f} s", flush=True)

    if records:
        df = long_form(records)
        df.to_csv(out_dir / "probe.csv", index=False)
        print(f"[probe] wrote {out_dir / 'probe.csv'} ({len(df)} rows)", flush=True)
    if failed:
        print(f"[probe] FAILED runs: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
