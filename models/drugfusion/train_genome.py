"""
Train and evaluate DrugFusion on the GenomeFusion tower.

    # the drug-latent read (arm A6) over the whole genome, lineage 2 held out
    python -m models.drugfusion.train_genome --drugs all --arm A6 --fusion-layers 0 \
        --locus-set genome --split-dir outputs/results/splits/heldout_2 \
        --max-hours 20 --out experiments/drug_latent_read/results/gf_genome_A6_L2
    # the same model family on the 19 loci and their WHO regulatory loci
    python -m models.drugfusion.train_genome --drugs all --arm A3 --locus-set 19r ...

Run it through sbatch (1 GPU), never in an interactive session.

This is `models.drugfusion.train` with the genotype input swapped: the tokens
come from GenomeFusion's VCF token store, the locus axis is each isolate's
ACTIVE loci plus a reference token, and batches are packed and length-grouped
(`models/drugfusion/genome.py`). The model is the same `DrugFusionNet`, given
`tower=` a GenomeFusionNet. Arms A0, A2, A3 and A6 run here.

Protocol is DrugFusion's, so cells pair on `val_ids_sha1`: the split file's
TEST rows are held out, its folds are the CV folds, alpha class weights are fit
per drug on the training rows, Adam at exp(-9), early stopping on the validation
macro AUC with best-weight restore, TEST = the best CV fold's model scored once.
Labels are R=0 / S=1, so every probability is P(susceptible). The one protocol
difference from the LocusFusion tower is GenomeFusion's batching: batch size 32
and a cap on batch x widest isolate (`--locus-budget`).

The whole-genome locus set sits near chance for ~20 epochs before it learns;
keep `--min-epochs` >= 50 and `--max-hours` generous, and never judge a run
before epoch 30.

It is a separate runner, not a `--tower` flag on `models.drugfusion.train`, and
it does not yet do held-out drugs, the frozen tower or the shuffle control's
siblings beyond `--shuffle-features`.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import paths
from common.training.core import EarlyStopper, masked_weighted_bce
from common.training.multidrug import _alpha_matrix
from common.training.multimodal import LR, build_optimizer
from models.drugfusion import representations as reps
from models.drugfusion.genome import GenomeData
from models.drugfusion.network import DF_DEFAULTS, SPARSE_ARMS, DrugFusionNet
from models.drugfusion.train import class_control_mask, per_drug
from models.genomefusion.network import GF_DEFAULTS
from models.locusfusion.tokenizer import ALL_DRUGS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drugs", nargs="+", default=["all"], help="several drugs, or 'all'")
    ap.add_argument("--arm", default="A6", choices=SPARSE_ARMS)
    ap.add_argument("--drug-repr", default="genes_dense", choices=sorted(reps.REGISTRY))
    ap.add_argument("--shuffle-features", type=int, default=None, metavar="SEED",
                    help="permute drug vectors across drugs: the I-SHUF control")
    ap.add_argument("--mask-confounders", action="store_true",
                    help="hide from each drug every locus that is a known resistance "
                         "gene (or carries a WHO regulatory region) for ANOTHER drug and "
                         "not for it (modalities/confound.py)")
    ap.add_argument("--locus-set", default="19r",
                    help="19r, 19p, 19, lab64r, minus19p, genome or size:N "
                         "(models/genomefusion/train.py). One set for every drug")
    ap.add_argument("--ladder-seed", type=int, default=0, help="size:N only")
    ap.add_argument("--tokens", default=None, help="token store (tokens.npz)")
    ap.add_argument("--partition-cache", default=None)
    sp = ap.add_mutually_exclusive_group()
    sp.add_argument("--split-dir", default=paths.SPLIT_DIR)
    sp.add_argument("--split-file", help="one split file (New_ID, role, fold)")
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--weights-dir", default=str(paths.RESULTS_DIR.parent / "model_weights_df"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-epochs", type=int, default=50)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--locus-budget", type=int, default=32768,
                    help="cap on batch x widest isolate's active loci; 0 disables")
    ap.add_argument("--lr", type=float, default=None, help="default exp(-9)")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="only these CV folds")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="wall-clock budget: training stops cleanly at the end of the "
                         "current epoch once it is spent, and the run is written with "
                         "the folds it finished. Set it below the job's --time")
    for k, v in {**GF_DEFAULTS, **DF_DEFAULTS}.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    args.drugs = list(ALL_DRUGS) if [d.lower() for d in args.drugs] == ["all"] else \
        [d.upper() for d in args.drugs]
    return args


def predict(model, data, idx, drug_idx=None):
    """Logits in the row order given, however the width-sorted batches were cut."""
    model.eval()
    idx = np.asarray(idx, np.int64)
    n_q = len(model.drugs) if drug_idx is None else len(drug_idx)
    out = np.zeros((len(idx), n_q), np.float32)
    where = {int(r): i for i, r in enumerate(idx)}
    with torch.no_grad():
        for c in data.eval_batches(idx):
            p = model(batch=data.batch(c), drug_idx=drug_idx).float().cpu().numpy()
            out[[where[int(r)] for r in c]] = p
    return out


def train_fold(model, data, alpha, tr, va, args, fold, deadline=None):
    torch.manual_seed(args.seed + fold)
    rng = np.random.default_rng(args.seed + fold)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    stopper = EarlyStopper(args.patience, args.min_delta, mode="max", min_epochs=args.min_epochs)
    alpha_t = torch.as_tensor(alpha, device=args.device)
    hist = {"train_loss": [], "val_auc": [], "epoch_seconds": []}
    cut = None
    for ep in range(args.epochs):
        if deadline and time.time() > deadline:
            cut = f"wall-clock budget spent after {ep} epochs"
            print(f"  fold {fold}: {cut}", flush=True)
            break
        t_ep = time.time()
        model.train()
        tot = seen = 0.0
        for b in data.train_batches(tr, args.batch_size, rng):
            a = alpha_t[torch.as_tensor(b, device=args.device)]
            loss = masked_weighted_bce(model(batch=data.batch(b)), a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            seen += len(b)
        hist["train_loss"].append(tot / max(seen, 1))
        _, val = per_drug(data.Y[va], predict(model, data, va), model.drugs)
        hist["val_auc"].append(val)
        hist["epoch_seconds"].append(round(time.time() - t_ep, 1))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  fold {fold} ep {ep + 1:3d} loss {tot / max(seen, 1):.4f} "
                  f"val_auc {val:.4f} ({hist['epoch_seconds'][-1]:.0f} s)", flush=True)
        if val != val:
            continue
        if stopper.step(ep + 1, val, model):
            break
    stopper.restore(model)
    return stopper.best_epoch, hist, cut


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    drugs = args.drugs
    multi = len(drugs) > 1
    tag = "MULTIDRUG" if multi else drugs[0]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.split_file or str(Path(args.split_dir) / f"{tag}.csv")
    print(f"[dfg] arm={args.arm} locus_set={args.locus_set} drugs={drugs} "
          f"device={args.device} out={out_dir}", flush=True)

    repr_name = "onehot" if args.arm == "A0" else args.drug_repr
    kw = {} if repr_name == "onehot" else {"fit_drugs": drugs,
                                           "shuffle_seed": args.shuffle_features}
    feats = reps.build(repr_name, drugs, **kw)
    print(f"[dfg] drug repr {feats.name}: kind={feats.kind} d_feat={feats.d_feat}", flush=True)

    data = GenomeData(drugs, split_file, args.device, locus_set=args.locus_set,
                      ladder_seed=args.ladder_seed, tokens=args.tokens,
                      partition_cache=args.partition_cache,
                      locus_budget=args.locus_budget, eval_batch_size=args.eval_batch_size)
    capacity = {k: getattr(args, k) for k in GF_DEFAULTS}
    df_capacity = {k: getattr(args, k) for k in DF_DEFAULTS}

    hidden, confound_info = None, None
    if args.mask_confounders:
        hidden = data.hidden_matrix()
        confound_info = {"n_loci": int(hidden.shape[1]),
                         "n_hidden": {d: int(hidden[i].sum()) for i, d in enumerate(drugs)}}
        print(f"[dfg] confound mask: hidden loci per drug {confound_info['n_hidden']}",
              flush=True)

    def build():
        return DrugFusionNet(None, None, drugs, feats, arm=args.arm, locus_mask=hidden,
                             tower=data.build_tower(capacity), **df_capacity).to(args.device)

    alpha = _alpha_matrix(data.Y, data.train_idx, len(drugs))
    control = {d: class_control_mask(data.Y, drugs, d) for d in drugs}
    run_folds = list(args.folds if args.folds is not None else range(len(data.folds)))
    deadline = t0 + args.max_hours * 3600 if args.max_hours else None
    folds, best, n_params, skipped = [], (-np.inf, None, None), None, []
    model = None
    for fold in run_folds:
        if deadline and time.time() > deadline:
            skipped = [f for f in run_folds if f >= fold]
            print(f"[dfg] wall-clock budget spent; folds {skipped} not run", flush=True)
            break
        tr, va = data.folds[fold]
        model = build()
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"[dfg] {n_params:,} parameters, token width {model.geno.c_tok}", flush=True)
        best_epoch, hist, cut = train_fold(model, data, alpha, tr, va, args, fold, deadline)
        va_ctrl = {d: (control[d][0][va], control[d][1]) for d in drugs}
        per, macro = per_drug(data.Y[va], predict(model, data, va), drugs, control=va_ctrl)
        rec = {"fold": fold, "best_epoch": best_epoch, "macro_auc": macro,
               "macro_auc_trained_drugs": macro, "per_drug": per, "history": hist,
               "stopped_early": cut,
               "val_ids_sha1": hashlib.sha1("\n".join(sorted(data.ids[i] for i in va))
                                            .encode()).hexdigest()[:12]}
        if not multi:
            rec.update(per[tag])
        folds.append(rec)
        print(f"[dfg] {tag} fold {fold}: val macro AUC {macro:.4f} "
              f"(best epoch {best_epoch})", flush=True)
        if macro == macro and macro > best[0]:
            best = (macro, fold, model)
    _, best_fold, best_model = best
    if best_model is None:
        if not folds:
            raise SystemExit("[dfg] FAILED: no fold ran inside the wall-clock budget")
        best_fold, best_model = folds[-1]["fold"], model

    ti = data.test_idx
    test_logits = predict(best_model, data, ti)
    test_ctrl = {d: (control[d][0][ti], control[d][1]) for d in drugs}
    test_per, test_macro = per_drug(data.Y[ti], test_logits, drugs, control=test_ctrl)
    cv_per = {d: {"cv_auc_mean": float(np.nanmean([f["per_drug"][d]["auc"] for f in folds])),
                  "cv_auc_std": float(np.nanstd([f["per_drug"][d]["auc"] for f in folds])),
                  "test": test_per[d]} for d in drugs}
    macro_cv = [f["macro_auc"] for f in folds if f["macro_auc"] == f["macro_auc"]]
    print(f"[dfg] {tag} CV macro AUC {np.mean(macro_cv):.4f} | TEST macro AUC "
          f"{test_macro:.4f} (best fold {best_fold})", flush=True)

    pred = pd.DataFrame({"New_ID": [data.ids[i] for i in ti]})
    for j, d in enumerate(drugs):
        pred[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-test_logits[:, j]))
        pred[f"y_{d}"] = data.Y[ti, j]
    pred.to_csv(out_dir / f"{tag}_test_predictions.csv", index=False)

    weights = Path(args.weights_dir) / out_dir.name / tag / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": best_model.config, "loci": data.loci.tolist(),
                "state_dict": best_model.state_dict(), "fold": best_fold,
                "drug_features": feats.config(), "args": vars(args)}, weights)

    epoch_s = [s for f in folds for s in f["history"]["epoch_seconds"]]
    result = {
        "arch": "drugfusion", "arm": args.arm, "tag": tag, "drugs": drugs,
        "trained_drugs": drugs, "held_out_drug": None, "held_out_drugs": [],
        "single_task": not multi, "n_params": n_params,
        "mask_confounders": bool(args.mask_confounders), "confound_mask": confound_info,
        "n_isolates": len(data.ids), **data.meta(),
        "drug_features": {"set": None, "shuffle_seed": args.shuffle_features,
                          **feats.config()},
        "capacity": {**capacity, **df_capacity},
        "protocol": {"epochs": args.epochs, "patience": args.patience,
                     "min_epochs": args.min_epochs, "min_delta": args.min_delta,
                     "batch_size": args.batch_size, "monitor": "auc_trained_drugs",
                     "lr": LR if args.lr is None else args.lr,
                     "weight_decay": args.weight_decay, "seed": args.seed},
        "split_file": split_file, "cv_folds": folds,
        "folds_requested": run_folds, "folds_skipped": skipped,
        "complete": not skipped and not any(f["stopped_early"] for f in folds),
        "max_hours": args.max_hours,
        "epoch_seconds_mean": float(np.mean(epoch_s)) if epoch_s else float("nan"),
        "cv_auc_mean": float(np.mean(macro_cv)) if macro_cv else float("nan"),
        "cv_auc_std": float(np.std(macro_cv)) if macro_cv else float("nan"),
        "test_model_fold": best_fold, "test_macro_auc": test_macro,
        "per_drug": cv_per, "weights": str(weights),
        "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if not multi:
        result.update(drug=tag, test=test_per[tag])
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"[dfg] wrote {out_dir / f'{tag}.json'} ({result['seconds']} s)", flush=True)
    return result


if __name__ == "__main__":
    main()
