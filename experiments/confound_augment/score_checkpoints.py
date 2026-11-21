"""
Score EXISTING checkpoints with the confound mask on and off. Trains nothing.

The cheapest cells of the 2x2: the confound mask adds no parameters, so one set
of weights can be read with the mask applied or not. That gives, for free,

  * the canonical model's own cost of losing the confounds AT SCORING TIME
    (`v5_fixed_match_L2`, `df_Z_NODIST_L2`, masked minus unmasked, same
    weights) -- which is NOT the cost `experiments/confound_mask/` measured.
    That one retrained without the loci; this one takes them away from a model
    that learned to use them, so it is an upper bound on the same quantity and
    the difference between the two is how much the retrained model recovered.
  * the unmasked score of a masked-trained model (`df_mask_A3_L2`): the model
    is handed loci it never learned to read, so this is a distribution shift,
    not the augmentation's pass condition. Read it as a reliance measure.

What it CANNOT do: LocusFusion's and GenomeFusion's `--mask-confounders` runs
dropped the hidden loci from the input, so those checkpoints have a smaller
locus axis and no unmasked score exists for them at all. Only a run trained
with `--mask-mode forward` (or DrugFusion, whose mask is always in the forward
pass) can be read both ways.

Only the BEST fold's weights are saved per run, so a re-score yields (drug,
best fold) validation cells plus TEST -- about 10 paired cells, not 50. That is
enough for an exact Wilcoxon and it costs minutes; it is not a substitute for
the 50-cell comparison a training arm gives.

    python -m experiments.confound_augment.score_checkpoints --model df \\
        --runs df_mask_A3_L2 --weights-dir outputs/model_weights_df \\
        --split-file outputs/results/splits/heldout_2/MULTIDRUG.csv \\
        --out experiments/confound_augment/results/rescore_df_mask_L2

Writes one `<TAG>.json` per checkpoint. Needs the token cache, so it runs as a
job, never on the login node.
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
from modalities import confound as cf
from models.drugfusion.train import per_drug as df_per_drug
from models.drugfusion.train import predict as df_predict
from models.locusfusion.network import LF_DEFAULTS, LocusFusionNet
from models.locusfusion.tokenizer import load_or_build
from models.locusfusion.train import Data
from models.locusfusion.train import per_drug as lf_per_drug
from models.locusfusion.train import predict as lf_predict

DRUGS = ("ISONIAZID", "RIFAMPICIN", "ETHAMBUTOL", "PYRAZINAMIDE", "STREPTOMYCIN",
         "KANAMYCIN", "AMIKACIN", "CAPREOMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN",
         "ETHIONAMIDE")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=("lf", "df"),
                    help="lf = LocusFusion specialists (one checkpoint per drug), "
                         "df = DrugFusion (one checkpoint)")
    ap.add_argument("--runs", nargs="+", required=True, help="run folder names under --weights-dir")
    ap.add_argument("--weights-dir", required=True,
                    help="outputs/model_weights_lf or outputs/model_weights_df")
    ap.add_argument("--out", required=True, help="results folder for the JSONs")
    ap.add_argument("--drugs", nargs="+", default=list(DRUGS),
                    help="--model lf only: which per-drug checkpoints to score")
    ap.add_argument("--split-file", default=None,
                    help="default: the checkpoint's own --split-file")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


# ---- rebuilding -----------------------------------------------------------------
def _lf_net(ck, locus_mask, device):
    """A LocusFusion model from its checkpoint, with `locus_mask` injected.

    The mask holds no parameters, so a model trained WITHOUT one loads into a
    model built WITH one: the only state_dict difference is the mask buffer
    itself, which the caller supplies. Anything else missing is a real mismatch
    and raises.
    """
    cfg, sd = ck["config"], ck["state_dict"]
    cap = {k: cfg[k] for k in LF_DEFAULTS if k in cfg}
    if cfg.get("locus_pos") is not None:
        cap["locus_pos"] = np.asarray(cfg["locus_pos"], float)
    net = LocusFusionNet(cfg["loci"], np.asarray(ck["kept"]), cfg["drugs"],
                         prox=sd.get("prox"), dist_drugs=cfg["dist_drugs"],
                         max_variants=cfg["max_variants"], c_base=cfg["c_base"],
                         out_bias=cfg.get("out_bias"), locus_mask=locus_mask, **cap)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    allowed = {"locus_mask"}
    if set(missing) - allowed or set(unexpected) - allowed:
        raise SystemExit(f"state_dict mismatch: missing {list(missing)}, "
                         f"unexpected {list(unexpected)}")
    return net.to(device).eval()


def _df_net(ckpt, locus_mask, device, token_cache):
    """A DrugFusion model and its data, reusing the probe's rebuild."""
    from models.drugfusion.vector_probe import rebuild
    net, data, drugs, held, trained, cfg, pheno, split = rebuild(
        ckpt, device, token_cache=token_cache, locus_mask=locus_mask)
    return net, data, drugs, cfg, split


# ---- scoring --------------------------------------------------------------------
def _scores(net, data, drugs, idx, per_drug_fn, predict_fn, regimes):
    out = {}
    for regime in regimes:
        with net.locus_mask_mode(regime):
            per, macro = per_drug_fn(data.Y[idx], predict_fn(net, data, idx), drugs)
        out[regime] = {"macro_auc": macro, "per_drug": per}
    return out


def score_one(args, run, tag, drugs_arg):
    """One checkpoint, scored under both regimes on its best fold's validation
    rows and on TEST."""
    t0 = time.time()
    ckpt = Path(args.weights_dir) / run / tag / "best.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, a = ck["config"], dict(ck.get("args") or {})
    drugs = list(cfg["drugs"])
    trained_mask = cfg.get("locus_mask")
    # A LocusFusion or GenomeFusion run that dropped the locus axis has no
    # unmasked score to compute -- the loci are not in the model. Refused here,
    # before anything is built, and it is not a bug to report: it is the
    # asymmetry the README is about.
    if args.model == "lf" and a.get("mask_confounders") \
            and a.get("mask_mode", "drop") == "drop":
        raise SystemExit(f"{ckpt}: trained with --mask-mode drop, so the hidden loci are "
                         f"not in the model and it has NO unmasked score. Only the "
                         f"forward-mask runs and DrugFusion can be scored both ways.")
    # the mask on THIS model's locus axis
    hidden = cf.hidden_matrix(drugs, cfg["loci"])
    if trained_mask is not None and not np.array_equal(np.asarray(trained_mask, bool), hidden):
        raise SystemExit(f"{ckpt}: the checkpoint's own mask is not the rule's mask on "
                         f"its {len(cfg['loci'])} loci; it cannot be scored both ways")
    split = args.split_file or a.get("split_file") or str(
        Path(a.get("split_dir") or paths.SPLIT_DIR) / f"{tag}.csv")
    regimes = (cf.OFF, cf.FIXED)

    if args.model == "lf":
        net = _lf_net(ck, hidden, args.device)
        ts = load_or_build(args.token_cache or a.get("token_cache") or str(paths.LF_TOKEN_CACHE),
                           a.get("input_drugs") or drugs,
                           a.get("genotype_dir") or paths.REAL_GENOTYPE_DIR,
                           paths.REAL_PHENOTYPE_CSV,
                           a.get("regulatory_dir") or paths.ATG_REGULATORY_DIR)
        data = Data(ts, drugs, split, args.device)
        per_fn, pred_fn = lf_per_drug, lf_predict
    else:
        net, data, drugs, cfg, split0 = _df_net(ckpt, hidden, args.device, args.token_cache)
        split = args.split_file or split0
        per_fn, pred_fn = df_per_drug, df_predict

    fold = int(ck.get("fold", 0))
    va = data.folds[fold][1]
    val = _scores(net, data, drugs, va, per_fn, pred_fn, regimes)
    test = _scores(net, data, drugs, data.test_idx, per_fn, pred_fn, regimes)

    out = {
        "arch": "rescore", "model": args.model, "source_run": run, "tag": tag,
        "checkpoint": str(ckpt), "drugs": drugs, "fold": fold,
        "trained_regime": ("fixed" if trained_mask is not None else "off"),
        "mask_adds_no_parameters": True,
        "n_params": sum(p.numel() for p in net.parameters()),
        "split_file": split,
        "val_ids_sha1": hashlib.sha1("\n".join(sorted(data.ids[i] for i in va))
                                     .encode()).hexdigest()[:12],
        "confound_mask": cf.describe(drugs, cfg["loci"], hidden),
        "val": val, "test": test,
        "seconds": round(time.time() - t0, 1),
    }
    for regime, s in val.items():
        print(f"[rs] {run} {tag} fold {fold}: val macro AUC {s['macro_auc']:.4f} "
              f"({regime}) | TEST {test[regime]['macro_auc']:.4f}", flush=True)
    return out


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        tags = args.drugs if args.model == "lf" else ["MULTIDRUG"]
        for tag in tags:
            if not (Path(args.weights_dir) / run / tag / "best.pt").exists():
                print(f"[rs] no checkpoint for {run}/{tag}, skipped", flush=True)
                continue
            res = score_one(args, run, tag, args.drugs)
            (out_dir / f"{tag}.json").write_text(
                json.dumps(res, indent=1, default=float) + "\n")
            for regime in (cf.OFF, cf.FIXED):
                for d in res["drugs"]:
                    rows.append({"run": run, "tag": tag, "fold": res["fold"],
                                 "regime": regime, "drug": d,
                                 "val_auc": res["val"][regime]["per_drug"][d]["auc"],
                                 "test_auc": res["test"][regime]["per_drug"][d]["auc"]})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "rescore.csv", index=False)
        print(f"[rs] wrote {out_dir / 'rescore.csv'} ({len(rows)} rows)", flush=True)
    return rows


if __name__ == "__main__":
    main()
