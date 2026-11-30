"""
Train and evaluate LocusFusion v5_fixed: one drug, or all eleven jointly.

    # one drug, 19 loci, lineage 2 held out (results/splits/heldout_2/{DRUG}.csv)
    python -m models.locusfusion.train --drugs PYRAZINAMIDE --split-dir results/splits/heldout_2 --run v5_fixed_L2
    # the multi-drug model (one query per drug, one proximity channel per drug;
    # <split-dir>/MULTIDRUG.csv)
    python -m models.locusfusion.train --drugs all --split-dir results/splits/heldout_2 --run md_v5_fixed_L2

Run it through sbatch, not in an interactive session. The token cache for the
drug(s) is built on first use (a few minutes, ~4 GB RAM) and written atomically,
so concurrent jobs at worst build it twice.

Tokens: synonymous changes dropped, residue one-hot kept, the site-proximity
channel on; genes from paths.REAL_GENOTYPE_DIR, promoter windows from
paths.ATG_REGULATORY_DIR (the start-codon-anchored windows).

Protocol: the split file's TEST rows are held out, its folds 0-4 are the CV
folds (common/splits/build_holdout_splits.py); alpha class weights fit on the training rows; Adam at
exp(-9); early stopping on validation AUC (macro over drugs for the multi-drug
model) with best-weight restore; TEST = the best CV fold's model scored once.
Single-drug and multi-drug are the same code: a single-drug run is a one-column
label matrix. A single-drug run keeps the isolates with that drug's label; the
multi-drug run keeps every isolate with at least one, and each drug's loss and
metrics use only its labelled rows.

Writes <out>/<TAG>.json (TAG = the drug, or MULTIDRUG) and
<out>/<TAG>_test_predictions.csv, with <out> = paths.RESULTS_DIR/locusfusion/<run>,
and the best fold's weights to <weights-dir>/<run>/<TAG>/best.pt (with
--save-all-folds, every fold's too, as fold<k>.pt beside it).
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
from modalities.structure.binding_sites.build_distances import load_distances
from models.locusfusion.layout import (C_BASE, MODALITY_SLOTS, channel_names, describe_input,
                                       dropped_slots)
from models.locusfusion.tokenizer import ALL_DRUGS, MAX_VARIANTS, load_or_build
from models.locusfusion.network import (LF_DEFAULTS, LocusFusionNet, locus_positions,
                                        proximity_table)
from common.training.core import EarlyStopper, masked_weighted_bce
from common.training.multidrug import _alpha_matrix
from common.training.multimodal import LR, _metrics, build_optimizer

MODEL_KEYS = ("feat", "coord", "valid", "site_pos", "n_occ")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drugs", nargs="+", required=True, help="one drug, several, or 'all'")
    ap.add_argument("--input-drugs", nargs="+", default=None,
                    help="the drug set that defines the INPUT -- which promoter "
                         "windows are tokenised and how many site-proximity "
                         "channels each token carries. Defaults to --drugs. Set it "
                         "to 'all' to give a single-drug model exactly the input a "
                         "multi-drug model gets, which is what makes a per-drug "
                         "comparison against DrugFusion a comparison of models "
                         "rather than of inputs. Labels still come from --drugs.")
    ap.add_argument("--mask-confounders", action="store_true",
                    help="single-drug only: drop every locus that is a known resistance "
                         "gene for ANOTHER drug and not for this one "
                         "(modalities/confound.py), tokens, promoter window and all. "
                         "Among the 19 that leaves the drug's own loci.")
    ap.add_argument("--mask-mode", default="drop", choices=("drop", "forward"),
                    help="how --mask-confounders hides a locus. 'drop' (the default, and "
                         "what experiments/confound_mask ran) removes it from the input, "
                         "so the trained model is physically smaller and has no unmasked "
                         "score. 'forward' keeps the full locus axis and removes the "
                         "hidden loci as attention keys instead, as DrugFusion does: the "
                         "model still has every locus, so one checkpoint can be scored "
                         "with the mask on OR off, and --mask-p can thin the mask per step")
    ap.add_argument("--mask-p", type=float, default=1.0, metavar="P",
                    help="--mask-mode forward only: hide each confounding locus with "
                         "probability P on each TRAINING step, and nothing at all in eval "
                         "(dropout over loci). 1.0 (default) is the fixed mask in both. "
                         "P < 1 is the training augmentation of "
                         "experiments/confound_augment: the question is whether the "
                         "UNMASKED score holds up, not how much the confounds were worth")
    ap.add_argument("--mask-seed", type=int, default=0,
                    help="seed of the mask's own rng stream; the per-fold seed is "
                         "--mask-seed + fold, so a fold's draws are reproducible")
    ap.add_argument("--mask-eval", default="as_trained", choices=("as_trained", "both"),
                    help="'both' also scores every fold and TEST with the mask switched "
                         "the other way, from the SAME weights, into "
                         "`secondary_eval` of the result JSON, so the masked and "
                         "unmasked numbers of one run cannot drift apart. Needs "
                         "--mask-mode forward: a dropped-axis model has no second regime")
    sp = ap.add_mutually_exclusive_group()
    sp.add_argument("--split-dir", default=paths.SPLIT_DIR,
                    help="folder of split files {TAG}.csv (TAG = the drug, or MULTIDRUG)")
    sp.add_argument("--split-file", help="one split file (New_ID, role, fold)")
    ap.add_argument("--run", default="v5_fixed",
                    help="results go to paths.RESULTS_DIR/locusfusion/<run>")
    ap.add_argument("--out", default=None, help="results folder (overrides --run)")
    ap.add_argument("--weights-dir", default=str(paths.LF_WEIGHTS_DIR),
                    help="the best fold's weights go to <weights-dir>/<out folder name>/<TAG>/")
    ap.add_argument("--save-all-folds", action="store_true",
                    help="also write every CV fold's weights as fold<k>.pt next to best.pt "
                         "(same payload; best.pt is unchanged)")
    ap.add_argument("--token-cache", default=str(paths.LF_TOKEN_CACHE))
    ap.add_argument("--genotype-dir", default=paths.REAL_GENOTYPE_DIR,
                    help="aligned gene FASTAs. The token cache keys on this path string, so a"
                         " different path gets its own cache")
    ap.add_argument("--regulatory-dir", default=paths.ATG_REGULATORY_DIR,
                    help="aligned promoter FASTAs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # protocol (the lineage-split v3 cells)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-epochs", type=int, default=50)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="default exp(-9), as v3")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                    help="run only these CV folds (a canary); default all")
    # ablations. The attention stages are capacity flags below: --enc-layers 0
    # (no within-locus stage, tokens mean-pooled per locus) and --fusion-layers 0
    # (no across-locus stage), as DrugFusion's la_nofuse.
    ap.add_argument("--drop-modality", nargs="+", default=[], choices=list(MODALITY_SLOTS),
                    help="remove input modalities (layout.MODALITY_SLOTS); the gene-record "
                         "base stays. regulatory = no promoter tokens (own token cache) and "
                         "no promoter channels; protein = residue one-hot, consequence, "
                         "codon phase; biophysical = bio, d_bio; distance = no site-proximity "
                         "channel. All four = DNA only")
    # capacity
    for k, v in LF_DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    args.drugs = ALL_DRUGS if [d.lower() for d in args.drugs] == ["all"] else [d.upper() for d in args.drugs]
    if args.input_drugs:
        args.input_drugs = ALL_DRUGS if [d.lower() for d in args.input_drugs] == ["all"] \
            else [d.upper() for d in args.input_drugs]
        missing = [d for d in args.drugs if d not in args.input_drugs]
        if missing:
            raise SystemExit(f"--input-drugs must contain every drug in --drugs; "
                             f"missing {missing}")
    if args.mask_confounders and len(args.drugs) != 1:
        raise SystemExit("--mask-confounders is a per-drug locus set, so it needs exactly "
                         "one drug here; the multi-drug masked model is DrugFusion's "
                         "--mask-confounders")
    mask_flags = (args.mask_mode != "drop", args.mask_p != 1.0,
                  args.mask_seed != 0, args.mask_eval != "as_trained")
    if any(mask_flags) and not args.mask_confounders:
        raise SystemExit("--mask-mode / --mask-p / --mask-seed / --mask-eval say HOW the "
                         "confound mask applies; add --mask-confounders, or drop them")
    if args.mask_mode == "drop":
        if args.mask_p != 1.0:
            raise SystemExit("--mask-p needs --mask-mode forward: a locus dropped from the "
                             "input cannot be hidden on only some steps")
        if args.mask_eval == "both":
            raise SystemExit("--mask-eval both needs --mask-mode forward: a model whose "
                             "locus axis was shrunk has no unmasked score at all")
    return args


class Data:
    """The kept isolates' tokens, on the device, plus labels and split."""

    def __init__(self, ts, drugs, split_file, device, locus_idx=None):
        cols = [ts.drugs.index(d) for d in drugs]
        Y = ts.Y[:, cols]
        keep = np.nonzero((Y != -1).any(1))[0]
        self.ids = [ts.isolate_ids[i] for i in keep]
        self.Y = Y[keep]
        # locus_idx keeps a subset of the locus axis (axis 1 of every token array)
        take = (lambda a: a[keep]) if locus_idx is None else \
            (lambda a: a[keep][:, np.asarray(locus_idx)])
        self.t = {k: torch.as_tensor(take(getattr(ts, k)), device=device) for k in MODEL_KEYS}
        self.t["coord"] = self.t["coord"].float()
        sp = pd.read_csv(split_file, dtype={"New_ID": str}).set_index("New_ID")
        missing = [i for i in self.ids if i not in sp.index]
        if missing:
            raise ValueError(f"{split_file}: {len(missing)} of {len(self.ids)} isolates have no "
                             f"split (e.g. {missing[:3]})")
        sp = sp.loc[self.ids]
        self.test_idx = np.nonzero((sp.role == "test").values)[0]
        self.train_idx = np.nonzero((sp.role == "train").values)[0]
        fold_of = sp.fold.values[self.train_idx]
        self.folds = [(self.train_idx[fold_of != k], self.train_idx[fold_of == k])
                      for k in sorted(set(fold_of))]
        print(f"[data] {len(self.ids)} isolates, split {split_file}: train={len(self.train_idx)} "
              f"test={len(self.test_idx)} folds={[len(v) for _, v in self.folds]}", flush=True)

    def batch(self, idx):
        idx = torch.as_tensor(idx, device=self.t["feat"].device)
        return {k: v[idx] for k, v in self.t.items()}


def predict(model, data, idx, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = data.batch(idx[s:s + bs])
            out.append(model(**{k: b[k] for k in MODEL_KEYS}).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.fc_out.out_features))


def per_drug(Y, logits, drugs):
    """{drug: v3's metric dict}, macro AUC. Predictions are P(susceptible), as v3's."""
    P = 1.0 / (1.0 + np.exp(-logits))
    per = {d: _metrics(Y[:, j], P[:, j]) for j, d in enumerate(drugs)}
    aucs = [m["auc"] for m in per.values() if m["auc"] == m["auc"]]
    return per, (float(np.mean(aucs)) if aucs else float("nan"))


def train_fold(model, data, alpha, tr, va, args, fold):
    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    stopper = EarlyStopper(args.patience, args.min_delta, mode="max", min_epochs=args.min_epochs)
    alpha_t = torch.as_tensor(alpha, device=args.device)
    # train_consistency / aug_inserted are always 0 (no augmentation); kept so the
    # history, and the result JSON, has the same fields as every earlier run
    hist = {"train_loss": [], "train_consistency": [], "aug_inserted": [], "val_auc": []}
    for ep in range(args.epochs):
        model.train()
        perm = tr[np.random.permutation(len(tr))]
        tot = seen = 0.0
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            x = data.batch(b)
            a = alpha_t[torch.as_tensor(b, device=args.device)]
            logits = model(**{k: x[k] for k in MODEL_KEYS})
            loss = masked_weighted_bce(logits, a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            seen += len(b)
        hist["train_loss"].append(tot / seen)
        hist["train_consistency"].append(0.0)
        hist["aug_inserted"].append(0.0)
        _, val = per_drug(data.Y[va], predict(model, data, va), args.drugs)
        hist["val_auc"].append(val)
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"  fold {fold} ep {ep + 1:3d} loss {tot / seen:.4f} val_auc {val:.4f}", flush=True)
        if val != val:
            continue
        if stopper.step(ep + 1, val, model):
            break
    stopper.restore(model)
    return stopper.best_epoch, hist


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    multi = len(args.drugs) > 1
    tag = "MULTIDRUG" if multi else args.drugs[0]
    out_dir = Path(args.out) if args.out else paths.RESULTS_DIR / "locusfusion" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.split_file or str(Path(args.split_dir) / f"{tag}.csv")
    print(f"[lf] {tag} drugs={args.drugs} device={args.device} out={out_dir}", flush=True)
    print(f"[lf] data: geno={args.genotype_dir} pheno={paths.REAL_PHENOTYPE_CSV} "
          f"reg={args.regulatory_dir}", flush=True)

    # The input drug set decides which promoter windows are tokenised and how
    # many proximity channels a token has; the label drug set decides what the
    # model is trained to predict. They are the same thing by default, which
    # quietly gives a single-drug model LESS input than a multi-drug one.
    input_drugs = args.input_drugs or args.drugs
    ts = load_or_build(args.token_cache, input_drugs, args.genotype_dir,
                       paths.REAL_PHENOTYPE_CSV, args.regulatory_dir,
                       regulatory=[] if "regulatory" in args.drop_modality else None)
    loci, kept, mask_info = list(ts.loci), ts.kept, None
    locus_idx, locus_mask, second = None, None, None
    if args.mask_confounders:
        from modalities import confound as cf
        hidden = cf.hidden_matrix(args.drugs, ts.loci)
        if args.mask_mode == "drop":
            # the finished experiment: the hidden loci leave the input entirely,
            # so the model is smaller and has no unmasked score
            mask_info = cf.describe(args.drugs, ts.loci, hidden)
            locus_idx = np.flatnonzero(~hidden[0])
            loci, kept = [ts.loci[i] for i in locus_idx], ts.kept[locus_idx]
            print(f"[lf] confound mask: {int(hidden[0].sum())} of {len(ts.loci)} loci "
                  f"removed, kept {loci}", flush=True)
        else:
            # the full locus axis stays; the hidden loci are removed as attention
            # keys inside the forward pass, so both eval regimes are defined
            locus_mask = hidden
            policy = cf.MaskPolicy(args.mask_p, args.mask_seed)
            mask_info = cf.describe(args.drugs, ts.loci, hidden, policy=policy)
            print(f"[lf] confound mask in the forward pass: {int(hidden[0].sum())} of "
                  f"{len(ts.loci)} loci hidden with p={args.mask_p} per training step, "
                  f"eval {policy.config()['eval_mode']}", flush=True)
            # "both" is refused with --mask-mode drop in parse_args, because a
            # dropped locus axis has only one regime
            if args.mask_eval == "both":
                second = cf.OFF if policy.config()["eval_mode"] == cf.FIXED else cf.FIXED
                print(f"[lf] scoring every fold and TEST under both regimes: "
                      f"{policy.config()['eval_mode']} (primary) and {second}", flush=True)
        mask_info["mode"] = args.mask_mode
        mask_info["eval_regime"] = ("dropped" if args.mask_mode == "drop"
                                    else policy.config()["eval_mode"])
    data = Data(ts, args.drugs, split_file, args.device, locus_idx=locus_idx)
    dist_drugs = [] if "distance" in args.drop_modality else list(input_drugs)
    if list(input_drugs) != list(args.drugs):
        print(f"[lf] input drugs ({len(input_drugs)}) differ from label drugs "
              f"({len(args.drugs)}): tokens and proximity channels follow the "
              f"input set, labels follow --drugs", flush=True)
    prox = proximity_table(dist_drugs, loci, load_distances())
    capacity = {k: getattr(args, k) for k in LF_DEFAULTS}
    if args.genome_pos != "none":
        capacity["locus_pos"] = locus_positions(args.genotype_dir, loci)

    def build():
        # locus_mask is None unless --mask-mode forward, so this call is the one
        # it has always been for every other run
        return LocusFusionNet(loci, kept, args.drugs, prox=prox, dist_drugs=dist_drugs,
                              max_variants=MAX_VARIANTS, c_base=C_BASE,
                              locus_mask=locus_mask, locus_mask_p=args.mask_p,
                              locus_mask_seed=args.mask_seed,
                              drop_slots=dropped_slots(args.drop_modality),
                              **capacity).to(args.device)

    def score(model, idx, regime=None):
        """(per-drug metrics, macro) on `idx`, optionally forcing a mask regime."""
        if regime is None:
            return per_drug(data.Y[idx], predict(model, data, idx), args.drugs)
        with model.locus_mask_mode(regime):
            return per_drug(data.Y[idx], predict(model, data, idx), args.drugs)

    alpha = _alpha_matrix(data.Y, data.train_idx, len(args.drugs))
    weights = Path(args.weights_dir) / out_dir.name / tag / "best.pt"
    # --save-all-folds is left out of the checkpoint's "args" when off, so a
    # default run writes exactly the best.pt it always wrote
    saved_args = {k: v for k, v in vars(args).items()
                  if k != "save_all_folds" or args.save_all_folds}

    def save(model, fold, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": model.config, "kept": np.asarray(kept).tolist(),
                    "state_dict": model.state_dict(), "fold": fold,
                    "token_config": ts.config, "args": saved_args}, path)

    fold_weights = {}
    folds, best = [], (-np.inf, None, None)
    run_folds = args.folds if args.folds is not None else range(len(data.folds))
    n_params = None
    for fold in run_folds:
        tr, va = data.folds[fold]
        model = build()
        if model.mask_policy is not None:
            # the mask's own rng stream, per fold, like torch.manual_seed below
            model.mask_policy.reseed(args.mask_seed + fold)
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"[lf] {n_params:,} parameters, token width {model.c_tok}", flush=True)
        best_epoch, hist = train_fold(model, data, alpha, tr, va, args, fold)
        per, macro = score(model, va)
        rec = {"fold": fold, "best_epoch": best_epoch, "macro_auc": macro, "per_drug": per,
               "history": hist,
               "val_ids_sha1": hashlib.sha1("\n".join(sorted(data.ids[i] for i in va))
                                            .encode()).hexdigest()[:12]}
        if not multi:
            rec.update(per[tag])
        if second is not None:
            # the SAME weights under the other regime. Early stopping and the
            # best-fold choice stay on the primary regime, so this is a second
            # reading of one model and not a second model.
            s_per, s_macro = score(model, va, second)
            rec["secondary_eval"] = {"regime": second, "macro_auc": s_macro,
                                     "per_drug": s_per}
            print(f"[lf] {tag} fold {fold}: {second} AUC {s_macro:.4f}", flush=True)
        folds.append(rec)
        if args.save_all_folds:
            save(model, fold, weights.with_name(f"fold{fold}.pt"))
            fold_weights[str(fold)] = str(weights.with_name(f"fold{fold}.pt"))
        print(f"[lf] {tag} fold {fold}: val AUC {macro:.4f} (best epoch {best_epoch})", flush=True)
        if macro == macro and macro > best[0]:
            best = (macro, fold, model)
    best_auc, best_fold, best_model = best
    if best_model is None:
        best_fold, best_model = folds[-1]["fold"], model

    test_logits = predict(best_model, data, data.test_idx)
    test_per, test_macro = per_drug(data.Y[data.test_idx], test_logits, args.drugs)
    cv_per = {d: {"cv_auc_mean": float(np.nanmean([f["per_drug"][d]["auc"] for f in folds])),
                  "cv_auc_std": float(np.nanstd([f["per_drug"][d]["auc"] for f in folds])),
                  "test": test_per[d]} for d in args.drugs}
    macro_cv = [f["macro_auc"] for f in folds if f["macro_auc"] == f["macro_auc"]]
    print(f"[lf] {tag} CV macro AUC {np.mean(macro_cv):.4f} | TEST macro AUC {test_macro:.4f} "
          f"(best fold {best_fold})", flush=True)

    def write_predictions(logits, path):
        pred = pd.DataFrame({"New_ID": [data.ids[i] for i in data.test_idx]})
        for j, d in enumerate(args.drugs):
            pred[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-logits[:, j]))
            pred[f"y_{d}"] = data.Y[data.test_idx, j]
        pred.to_csv(path, index=False)

    write_predictions(test_logits, out_dir / f"{tag}_test_predictions.csv")

    # the second regime, from the best fold's weights -- the same model, not a
    # second selection: re-choosing the best fold on the other regime would make
    # the pair two different estimators.
    secondary = None
    if second is not None:
        with best_model.locus_mask_mode(second):
            s_logits = predict(best_model, data, data.test_idx)
        s_per, s_macro = per_drug(data.Y[data.test_idx], s_logits, args.drugs)
        write_predictions(s_logits, out_dir / f"{tag}_test_predictions_{second}.csv")
        s_macro_cv = [f["secondary_eval"]["macro_auc"] for f in folds
                      if f["secondary_eval"]["macro_auc"] == f["secondary_eval"]["macro_auc"]]
        secondary = {
            "regime": second, "test_model_fold": best_fold,
            "cv_folds": [{"fold": f["fold"], **f["secondary_eval"]} for f in folds],
            "per_drug": {d: {"cv_auc_mean": float(np.nanmean(
                                 [f["secondary_eval"]["per_drug"][d]["auc"] for f in folds])),
                             "cv_auc_std": float(np.nanstd(
                                 [f["secondary_eval"]["per_drug"][d]["auc"] for f in folds])),
                             "test": s_per[d]} for d in args.drugs},
            "cv_auc_mean": float(np.mean(s_macro_cv)) if s_macro_cv else float("nan"),
            "cv_auc_std": float(np.std(s_macro_cv)) if s_macro_cv else float("nan"),
            "test_macro_auc": s_macro,
            "predictions": str(out_dir / f"{tag}_test_predictions_{second}.csv"),
        }
        print(f"[lf] {tag} {second} CV macro AUC {secondary['cv_auc_mean']:.4f} | "
              f"TEST {s_macro:.4f}", flush=True)

    save(best_model, best_fold, weights)

    result = {
        "arch": "locusfusion_v4", "tag": tag, "drugs": args.drugs, "multidrug": multi,
        "n_params": n_params, "n_isolates": len(data.ids),
        "loci": loci, "mask_confounders": bool(args.mask_confounders),
        "confound_mask": mask_info,
        **describe_input(best_model),     # token_width, channels, distance
        "drop_modality": sorted(args.drop_modality),
        "keep_residue": True,
        "tokens": {k: v for k, v in ts.config.items() if k != "frames"},
        "capacity": capacity, "max_variants": MAX_VARIANTS,
        "augmentation": None,
        "drop_synonymous": True,
        "protocol": {"epochs": args.epochs, "patience": args.patience,
                     "min_epochs": args.min_epochs, "min_delta": args.min_delta,
                     "batch_size": args.batch_size, "monitor": "auc",
                     "lr": LR if args.lr is None else args.lr,
                     "weight_decay": args.weight_decay, "seed": args.seed},
        "split_file": split_file, "cv_folds": folds,
        "cv_auc_mean": float(np.mean(macro_cv)) if macro_cv else float("nan"),
        "cv_auc_std": float(np.std(macro_cv)) if macro_cv else float("nan"),
        "test_model_fold": best_fold, "test_macro_auc": test_macro,
        "per_drug": cv_per,
        "weights": str(weights),
        "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if not multi:
        result.update(drug=tag, test=test_per[tag])
    # added only when asked for, so a run without the new flags writes exactly
    # the JSON it always wrote
    if secondary is not None:
        result["secondary_eval"] = secondary
    if args.save_all_folds:
        result["fold_weights"] = fold_weights
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"[lf] wrote {out_dir / f'{tag}.json'} ({result['seconds']} s)", flush=True)
    return result


if __name__ == "__main__":
    main()
