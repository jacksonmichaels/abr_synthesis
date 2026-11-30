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
from modalities import confound as cf
from models.drugfusion import features as ft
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
    ap.add_argument("--hold-out", nargs="+", default=[], metavar="DRUG",
                    help="train on every other drug and score these from their drug "
                         "features alone. Several may be held out at once.")
    ap.add_argument("--extra-drugs", action="store_true",
                    help="add the updated phenotype table's test drugs (OFLOXACIN, "
                         "PROTHIONAMIDE, PARA-AMINOSALICYLIC_ACID, CYCLOSERINE, "
                         "AMOXICILLIN, RIFABUTIN) and hold out every one of them. "
                         "Needs ABR_PHENOTYPE_CSV pointing at the updated table.")
    ap.add_argument("--train-extra", nargs="+", default=[], metavar="DRUG",
                    help="with --extra-drugs: extras to TRAIN on rather than hold out")
    ap.add_argument("--scramble-catalogue", type=int, default=None, metavar="SEED",
                    help="the control for --mask-confounders: mask from a SCRAMBLED "
                         "catalogue, where every drug is assigned another drug's "
                         "resistance genes. Hides about as much and hides it for the "
                         "same stated reason, but points each drug at the wrong genes, "
                         "so an arm that does as well under the scramble did not gain "
                         "from the drug->locus pairing being correct "
                         "(modalities.confound.scrambled_own)")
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
    ap.add_argument("--test-every-fold", action="store_true",
                    help="also score TEST with every fold's model (not only the best "
                         "fold's): writes cv_folds[k].test, <tag>_test_predictions_fold<k>.csv "
                         "and <weights-dir>/<run>/<tag>/fold<k>.pt")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="wall-clock budget: training stops cleanly at the end of the "
                         "current epoch once it is spent, and the run is written with "
                         "the folds it finished. Set it below the job's --time")
    for k, v in {**GF_DEFAULTS, **DF_DEFAULTS}.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    args.drugs = list(ALL_DRUGS) if [d.lower() for d in args.drugs] == ["all"] else \
        [d.upper() for d in args.drugs]
    extra = ()
    if args.extra_drugs:
        extra = tuple(ft.enable_extra_drugs())
        args.drugs = list(dict.fromkeys(args.drugs + list(extra)))
        args.hold_out = list(dict.fromkeys(list(args.hold_out) + list(extra)))
    args.train_extra = [d.upper() for d in args.train_extra]
    if args.train_extra:
        if not args.extra_drugs:
            raise SystemExit("--train-extra names drugs from the extra table; pass "
                             "--extra-drugs as well")
        unknown = [d for d in args.train_extra if d not in set(extra)]
        if unknown:
            raise SystemExit(f"--train-extra {unknown} are not extra drugs; "
                             f"the six are {list(extra)}")
        args.hold_out = [d for d in args.hold_out if d not in set(args.train_extra)]
    args.hold_out = [d.upper() for d in args.hold_out]
    if args.hold_out:
        missing = [d for d in args.hold_out if d not in args.drugs]
        if missing:
            raise SystemExit(f"--hold-out {missing} not among --drugs")
        if len(args.drugs) - len(args.hold_out) < 1:
            raise SystemExit("--hold-out needs at least one other drug to train on")
        if args.arm == "A0" or args.drug_repr == "onehot":
            raise SystemExit("a one-hot representation has no row for a held-out drug, "
                             "so it cannot score one. Use --drug-repr genes_dense.")
    if args.scramble_catalogue is not None and not args.mask_confounders:
        raise SystemExit("--scramble-catalogue is the control FOR the mask; pass "
                         "--mask-confounders as well")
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


def train_fold(model, data, alpha, tr, va, args, fold, deadline=None, monitor_cols=None):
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
        # monitored on the TRAINED drugs only: a held-out drug must not steer early
        # stopping, or it is not held out
        mc = list(range(len(model.drugs))) if monitor_cols is None else monitor_cols
        _, val = per_drug(data.Y[va][:, mc], predict(model, data, va)[:, mc],
                          [model.drugs[j] for j in mc])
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
        # the catalogue: the extras are not in Table 21, so they need their genes
        # named; --scramble-catalogue then points every drug at the wrong ones
        own = {d: sorted(ft.TARGET_LOCI.get(d, [])) for d in drugs
               if d not in cf.DRUG_NAME_TO_WHO}
        if args.scramble_catalogue is not None:
            own = cf.scrambled_own(drugs, args.scramble_catalogue, own=own or None)
        own = own or None
        hidden = data.hidden_matrix(own=own)
        confound_info = {"n_loci": int(hidden.shape[1]),
                         "n_hidden": {d: int(hidden[i].sum()) for i, d in enumerate(drugs)},
                         "scramble_seed": args.scramble_catalogue,
                         "own_override": ({d: sorted(g) for d, g in sorted(own.items())}
                                          if own else None)}
        print(f"[dfg] confound mask"
              f"{' SCRAMBLED' if args.scramble_catalogue is not None else ''}: "
              f"hidden loci per drug {confound_info['n_hidden']}", flush=True)

    def build():
        return DrugFusionNet(None, None, drugs, feats, arm=args.arm, locus_mask=hidden,
                             tower=data.build_tower(capacity), **df_capacity).to(args.device)

    # a held-out drug's loss column is masked on every row
    alpha = _alpha_matrix(data.Y, data.train_idx, len(drugs))
    for d in args.hold_out:
        alpha[:, drugs.index(d)] = 0.0
    monitor_cols = [j for j, d in enumerate(drugs) if d not in set(args.hold_out)]
    control = {d: class_control_mask(data.Y, drugs, d) for d in drugs}
    if args.hold_out:
        print(f"[dfg] held out {args.hold_out}: no loss, no early stopping, scored "
              f"from drug features alone; trained on "
              f"{[drugs[j] for j in monitor_cols]}", flush=True)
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
        best_epoch, hist, cut = train_fold(model, data, alpha, tr, va, args, fold, deadline,
                                           monitor_cols)
        va_ctrl = {d: (control[d][0][va], control[d][1]) for d in drugs}
        per, macro = per_drug(data.Y[va], predict(model, data, va), drugs, control=va_ctrl)
        trained_auc = [per[drugs[j]]["auc"] for j in monitor_cols
                       if per[drugs[j]]["auc"] == per[drugs[j]]["auc"]]
        macro_trained = float(np.mean(trained_auc)) if trained_auc else float("nan")
        rec = {"fold": fold, "best_epoch": best_epoch, "macro_auc": macro,
               "macro_auc_trained_drugs": macro_trained, "per_drug": per, "history": hist,
               "stopped_early": cut,
               "val_ids_sha1": hashlib.sha1("\n".join(sorted(data.ids[i] for i in va))
                                            .encode()).hexdigest()[:12]}
        if not multi:
            rec.update(per[tag])
        if args.test_every_fold:
            ti_ = data.test_idx
            fl = predict(model, data, ti_)
            rec["test"] = per_drug(data.Y[ti_], fl, drugs,
                                   control={d: (control[d][0][ti_], control[d][1])
                                            for d in drugs})[0]
            fp = pd.DataFrame({"New_ID": [data.ids[i] for i in ti_]})
            for j, d in enumerate(drugs):
                fp[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-fl[:, j]))
                fp[f"y_{d}"] = data.Y[ti_, j]
            fp.to_csv(out_dir / f"{tag}_test_predictions_fold{fold}.csv", index=False)
            fw = Path(args.weights_dir) / out_dir.name / tag / f"fold{fold}.pt"
            fw.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": model.config, "loci": data.loci.tolist(),
                        "state_dict": model.state_dict(), "fold": fold,
                        "drug_features": feats.config(), "args": vars(args)}, fw)
            print(f"[dfg] {tag} fold {fold}: TEST macro AUC "
                  f"{np.nanmean([v['auc'] for v in rec['test'].values()]):.4f}", flush=True)
        folds.append(rec)
        print(f"[dfg] {tag} fold {fold}: val macro AUC {macro:.4f} "
              f"(trained drugs {macro_trained:.4f}, best epoch {best_epoch})", flush=True)
        # the best fold is chosen on the TRAINED drugs: picking it on a held-out
        # drug's score would select the checkpoint that happens to transfer
        if macro_trained == macro_trained and macro_trained > best[0]:
            best = (macro_trained, fold, model)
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
        "trained_drugs": [drugs[j] for j in monitor_cols],
        "held_out_drug": args.hold_out[0] if len(args.hold_out) == 1 else None,
        "held_out_drugs": list(args.hold_out),
        "extra_drugs": bool(args.extra_drugs), "train_extra": list(args.train_extra),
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
