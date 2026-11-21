"""Train and evaluate the three abstract models on the DrugFusion protocol.

    # design 1, all 11 drugs, lineage 2 held out
    python -m models.abstract.train --model effectfield --drugs all \
        --split-dir outputs/results/splits/heldout_2 --run ab_EF_L2
    # design 2
    python -m models.abstract.train --model graph --drugs all ... --run ab_GR_L2
    # design 3 (CPU is fine)
    python -m models.abstract.train --model metric --drugs all ... --run ab_ME_L2
    # the control that decides whether any of it is drug biology
    python -m models.abstract.train --model effectfield --shuffle-fields 0 ...
    # a held-out drug, scored from its fields alone
    python -m models.abstract.train --model effectfield --hold-out MOXIFLOXACIN ...

Run it through sbatch, not in an interactive session.

Protocol, identical to DrugFusion and LocusFusion v5_fixed so cells pair: the
split file's TEST rows are held out, its folds 0-4 are the CV folds, alpha
class weights are fit per drug on the training rows, Adam at exp(-9), early
stopping on validation macro AUC over the TRAINED drugs with best-weight
restore, TEST = the best CV fold's model scored once. Tokens come from the
same cache as LocusFusion, so the input is identical to every other model here.

Reported on every run, per drug and never pooled over pairs: AUC per CV fold
and on TEST, AUC restricted to isolates susceptible to the other drugs in the
class (the co-resistance control), and val_ids_sha1 per fold.

The three models differ in what they are handed and in how they are fitted:

  effectfield  site view, minibatch SGD over isolates
  graph        burden view, minibatch SGD over isolates
  metric       event view; the fold's TRAINING rows are the bank, the
               objective is leave-one-out over that bank (a query in the bank
               never votes for itself), and the event vocabulary is refit per
               fold on that fold's training rows alone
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
from common.training.multimodal import LR, _metrics, build_optimizer
from modalities.structure.binding_sites.build_distances import load_distances
from models.abstract import drugfields as dfields
from models.abstract import inputs as iv
from models.abstract.effectfield import EF_DEFAULTS, EffectFieldNet
from models.abstract.graph import GR_DEFAULTS, MechanismGraphNet
from models.abstract.metric import MET_DEFAULTS, ConditionalMetricNet
from models.drugfusion.features import DRUG_CLASS
from models.drugfusion.representations import gene_annotation
from models.locusfusion.network import proximity_table
from models.locusfusion.tokenizer import ALL_DRUGS, MAX_VARIANTS, load_or_build
from models.locusfusion.train import MODEL_KEYS, Data

MODELS = ("effectfield", "graph", "metric")
#: the metric model fits 145 numbers, so it converges in tens of epochs, not
#: hundreds; its per-step cost is a matmul against the whole bank instead
METRIC_PROTOCOL = {"epochs": 40, "patience": 10, "min_epochs": 10, "batch_size": 256}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--drugs", nargs="+", default=["all"])
    ap.add_argument("--shuffle-fields", type=int, default=None, metavar="SEED",
                    help="permute the drug field rows across drugs: the control "
                         "that says whether the model reads biology or identity")
    ap.add_argument("--hold-out", default=None,
                    help="a drug removed from training entirely, then scored from its fields")
    ap.add_argument("--gi-bias", default="none", choices=("none", "gi1", "gi2", "iptm"),
                    help="graph only: fill the interaction edges from the Kresse "
                         "matrix. 'none' leaves them zero, which makes the graph a "
                         "purely architectural test")
    ap.add_argument("--gi-stats", default="genome", choices=("genome", "local"))
    ap.add_argument("--gi-scale", default="clip", choices=("clip", "maxabs"))
    ap.add_argument("--max-events", type=int, default=4096,
                    help="metric only: event vocabulary cap, most frequent first")
    ap.add_argument("--min-event-count", type=int, default=2,
                    help="metric only: an event in one training isolate cannot "
                         "affect any pair's similarity, so it is dropped")
    ap.add_argument("--bank-sample", type=int, default=0,
                    help="metric only: cap the bank rows used per TRAINING step "
                         "(0 = the whole bank). Evaluation always uses all of it")
    sp = ap.add_mutually_exclusive_group()
    sp.add_argument("--split-dir", default=paths.SPLIT_DIR)
    sp.add_argument("--split-file")
    ap.add_argument("--run", default="ab_run", help="results go to RESULTS_DIR/abstract/<run>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--weights-dir", default=str(paths.RESULTS_DIR.parent / "model_weights_ab"))
    ap.add_argument("--token-cache", default=str(paths.LF_TOKEN_CACHE))
    ap.add_argument("--genotype-dir", default=paths.REAL_GENOTYPE_DIR)
    ap.add_argument("--regulatory-dir", default=paths.ATG_REGULATORY_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--min-epochs", type=int, default=None)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="default exp(-9), as v5_fixed")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    for k, v in {**EF_DEFAULTS, **GR_DEFAULTS, **MET_DEFAULTS}.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    args.drugs = ALL_DRUGS if [d.lower() for d in args.drugs] == ["all"] else \
        [d.upper() for d in args.drugs]

    base = METRIC_PROTOCOL if args.model == "metric" else \
        {"epochs": 300, "patience": 30, "min_epochs": 50, "batch_size": 128}
    for k, v in base.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.hold_out:
        args.hold_out = args.hold_out.upper()
        if args.hold_out not in args.drugs:
            raise SystemExit(f"--hold-out {args.hold_out} is not among --drugs")
        if len(args.drugs) < 2:
            raise SystemExit("--hold-out needs at least one other drug to train on")
    if args.gi_bias != "none" and args.model != "graph":
        raise SystemExit("--gi-bias is the graph model only")
    return args


def class_control_mask(Y, drugs, drug):
    """Rows to keep for the co-resistance control: isolates susceptible to every
    other drug of the same class, or non-MDR for a drug with no classmate.
    Same rule as models/drugfusion/train.py, so the numbers are comparable."""
    cls = DRUG_CLASS.get(drug)
    others = [d for d in drugs if d != drug and DRUG_CLASS.get(d) == cls]
    if not others:
        others = [d for d in ("ISONIAZID", "RIFAMPICIN") if d in drugs and d != drug]
    mask = np.ones(len(Y), bool)
    for d in others:
        mask &= Y[:, drugs.index(d)] == 1
    return mask, others


def per_drug(Y, logits, drugs, control=None):
    """{drug: metrics}, plus the macro AUC. Predictions are P(susceptible)."""
    P = 1.0 / (1.0 + np.exp(-logits))
    per = {}
    for j, d in enumerate(drugs):
        per[d] = _metrics(Y[:, j], P[:, j])
        if control is not None:
            m, used = control[d]
            per[d]["control"] = {"restricted_to_susceptible": used,
                                 "n": int((m & (Y[:, j] != -1)).sum()),
                                 **_metrics(Y[m, j], P[m, j])}
    aucs = [m["auc"] for m in per.values() if m["auc"] == m["auc"]]
    return per, (float(np.mean(aucs)) if aucs else float("nan"))


class Views:
    """The three input views, built once from the TokenSet.

    `site` is not materialised -- the full (N, L, V, 29) array is ~330 MB and
    the model builds it per batch from `feat` instead. `burden` and the event
    matrix are small enough to hold.
    """

    def __init__(self, ts, data, device, args):
        self.device = device
        self.burden = None
        self.X = self.keep = self.event_info = None
        if args.model == "graph":
            b = iv.burden_view(ts)[data.keep_rows]
            self.burden = torch.as_tensor(b, device=device)

    def fit_events(self, ts, data, train_rows, args):
        """(re)fit the event vocabulary on THIS fold's training rows."""
        rows = data.keep_rows[train_rows]
        X, keep, info = iv.event_matrix(ts, rows, min_count=args.min_event_count,
                                        max_events=args.max_events)
        self.X = torch.as_tensor(X[data.keep_rows], device=self.device)
        self.keep = keep
        self.event_info = info
        return info


def _model_inputs(model_name, data, views, idx, device):
    if model_name == "graph":
        return {"burden": views.burden[torch.as_tensor(idx, device=device)]}
    if model_name == "metric":
        return {"Xq": views.X[torch.as_tensor(idx, device=device)]}
    b = data.batch(idx)
    return {k: b[k] for k in MODEL_KEYS}


def predict(model, model_name, data, views, idx, device, bs=512, drug_idx=None):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            kw = _model_inputs(model_name, data, views, idx[s:s + bs], device)
            out.append(model(**kw, drug_idx=drug_idx).float().cpu().numpy())
    n_q = len(model.drugs) if drug_idx is None else len(drug_idx)
    return np.concatenate(out) if out else np.zeros((0, n_q))


def train_fold(model, args, data, views, alpha, tr, va, fold, monitor_cols, bank_pos=None):
    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    stopper = EarlyStopper(args.patience, args.min_delta, mode="max",
                           min_epochs=args.min_epochs)
    alpha_t = torch.as_tensor(alpha, device=args.device)
    hist = {"train_loss": [], "val_auc": []}
    rng = np.random.default_rng(args.seed + fold)

    for ep in range(args.epochs):
        model.train()
        perm = tr[np.random.permutation(len(tr))]
        tot = seen = 0.0
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            kw = _model_inputs(args.model, data, views, b, args.device)
            if args.model == "metric":
                # leave-one-out: a query row sits in the bank, so it must not
                # vote for itself or the objective is a lookup
                kw["exclude"] = torch.as_tensor(bank_pos[b], device=args.device)
                if args.bank_sample:
                    keep = rng.choice(len(tr), size=min(args.bank_sample, len(tr)),
                                      replace=False)
                    model.set_bank(views.X[torch.as_tensor(tr[keep], device=args.device)],
                                   torch.as_tensor(data.Y[tr[keep]], device=args.device))
                    remap = np.full(len(data.Y), -1, np.int64)
                    remap[tr[keep]] = np.arange(len(keep))
                    kw["exclude"] = torch.as_tensor(remap[b], device=args.device)
            a = alpha_t[torch.as_tensor(b, device=args.device)]
            loss = masked_weighted_bce(model(**kw), a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            seen += len(b)
        if args.model == "metric" and args.bank_sample:
            model.set_bank(views.X[torch.as_tensor(tr, device=args.device)],
                           torch.as_tensor(data.Y[tr], device=args.device))
        hist["train_loss"].append(tot / seen)
        _, val = per_drug(data.Y[va][:, monitor_cols],
                          predict(model, args.model, data, views, va,
                                  args.device)[:, monitor_cols],
                          [model.drugs[j] for j in monitor_cols])
        hist["val_auc"].append(val)
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"  fold {fold} ep {ep + 1:3d} loss {tot / seen:.4f} val_auc {val:.4f}",
                  flush=True)
        if val != val:
            continue
        if stopper.step(ep + 1, val, model):
            break
    stopper.restore(model)
    return stopper.best_epoch, hist


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    drugs = args.drugs
    multi = len(drugs) > 1
    tag = "MULTIDRUG" if multi else drugs[0]
    out_dir = Path(args.out) if args.out else paths.RESULTS_DIR / "abstract" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.split_file or str(Path(args.split_dir) / f"{tag}.csv")
    print(f"[ab] model={args.model} drugs={drugs} hold_out={args.hold_out} "
          f"device={args.device} out={out_dir}", flush=True)

    trained = [d for d in drugs if d != args.hold_out]
    fields = dfields.build(drugs, fit_drugs=trained, shuffle_seed=args.shuffle_fields)
    print(f"[ab] drug fields: {fields.d_feat} per drug, blocks {fields.spans}, "
          f"shuffle={args.shuffle_fields}", flush=True)

    ts = load_or_build(args.token_cache, drugs, args.genotype_dir, paths.REAL_PHENOTYPE_CSV,
                       args.regulatory_dir)
    data = Data(ts, drugs, split_file, args.device)
    # Data drops isolates with no label at all; the views are built on the
    # TokenSet, so they need the surviving rows' positions in it
    pos = {v: i for i, v in enumerate(ts.isolate_ids)}      # .index() here is O(N^2)
    data.keep_rows = np.array([pos[i] for i in data.ids])
    views = Views(ts, data, args.device, args)

    gi, gi_info = None, None
    if args.gi_bias != "none":
        from modalities.gene_interaction.load import locus_bias
        gi, gi_info = locus_bias(experiment=args.gi_bias, stats=args.gi_stats,
                                 scale=args.gi_scale, return_info=True)
        # locus_bias returns the matrix in ITS OWN locus order; a silent
        # mismatch here would wire every interaction edge to the wrong gene
        src = [str(x) for x in gi_info["loci"]]
        if src != list(ts.loci):
            order = [src.index(l) for l in ts.loci]
            gi = gi[np.ix_(order, order)]
        print(f"[ab] gi edges {args.gi_bias}: {int((np.abs(gi) > 0).sum())} nonzero "
              f"of {gi.size}, absent loci {gi_info.get('absent_loci')}", flush=True)

    prox = proximity_table(list(drugs), ts.loci, load_distances())
    distances = load_distances()
    caps = {"effectfield": {k: getattr(args, k) for k in EF_DEFAULTS},
            "graph": {k: getattr(args, k) for k in GR_DEFAULTS},
            "metric": {k: getattr(args, k) for k in MET_DEFAULTS}}[args.model]

    def build(event_ann=None, vocab_info=None):
        if args.model == "effectfield":
            m = EffectFieldNet(ts.loci, ts.kept, drugs, fields, prox=prox, **caps)
        elif args.model == "graph":
            m = MechanismGraphNet(ts.loci, drugs, fields, distances=distances,
                                  gi=gi, **caps)
        else:
            m = ConditionalMetricNet(event_ann, fields, drugs,
                                     vocab_info=vocab_info, **caps)
        return m.to(args.device)

    alpha = _alpha_matrix(data.Y, data.train_idx, len(drugs))
    if args.hold_out:
        alpha[:, drugs.index(args.hold_out)] = 0.0
    monitor_cols = [j for j, d in enumerate(drugs) if d != args.hold_out]
    control = {d: class_control_mask(data.Y, drugs, d) for d in drugs}
    ann_table, _, _ = gene_annotation(ts.loci)

    folds, best = [], (-np.inf, None, None)
    run_folds = args.folds if args.folds is not None else range(len(data.folds))
    n_params, event_info = None, None
    for fold in run_folds:
        tr, va = data.folds[fold]
        bank_pos = None
        event_ann = None
        if args.model == "metric":
            # the vocabulary is refit on THIS fold's training rows, so no event
            # that only the validation rows carry can enter the model
            event_info = views.fit_events(ts, data, tr, args)
            counts = views.X[torch.as_tensor(tr, device=args.device)].sum(0).cpu().numpy()
            event_ann = iv.event_annotation(ts, views.keep, ann_table, ts.loci,
                                            counts=counts)
            print(f"[ab] fold {fold} events: {event_info['n_events_kept']:,} kept of "
                  f"{event_info['n_events_total']:,}, "
                  f"{event_info['mean_events_per_isolate']:.1f} per isolate", flush=True)
            bank_pos = np.full(len(data.Y), -1, np.int64)
            bank_pos[tr] = np.arange(len(tr))
        model = build(event_ann, event_info)
        if args.model == "metric":
            model.set_bank(views.X[torch.as_tensor(tr, device=args.device)],
                           torch.as_tensor(data.Y[tr], device=args.device))
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"[ab] {n_params:,} parameters", flush=True)
        best_epoch, hist = train_fold(model, args, data, views, alpha, tr, va,
                                      fold, monitor_cols, bank_pos)
        va_ctrl = {d: (control[d][0][va], control[d][1]) for d in drugs}
        per, macro = per_drug(data.Y[va],
                              predict(model, args.model, data, views, va, args.device),
                              drugs, control=va_ctrl)
        monitored = float(np.mean([per[drugs[j]]["auc"] for j in monitor_cols
                                   if per[drugs[j]]["auc"] == per[drugs[j]]["auc"]]))
        rec = {"fold": fold, "best_epoch": best_epoch, "macro_auc": macro,
               "macro_auc_trained_drugs": monitored, "per_drug": per, "history": hist,
               "val_ids_sha1": hashlib.sha1("\n".join(sorted(data.ids[i] for i in va))
                                            .encode()).hexdigest()[:12]}
        if not multi:
            rec.update(per[tag])
        folds.append(rec)
        print(f"[ab] {tag} fold {fold}: val macro AUC {macro:.4f} "
              f"(trained drugs {monitored:.4f}, best epoch {best_epoch})", flush=True)
        if monitored == monitored and monitored > best[0]:
            best = (monitored, fold, model)
    best_auc, best_fold, best_model = best
    if best_model is None:
        best_fold, best_model = folds[-1]["fold"], model

    if args.model == "metric":
        # score TEST against the BEST fold's bank, which is that fold's training
        # rows -- the same bank the fold was fitted with
        tr_best = data.folds[best_fold][0]
        best_model.set_bank(views.X[torch.as_tensor(tr_best, device=args.device)],
                            torch.as_tensor(data.Y[tr_best], device=args.device))
    ti = data.test_idx
    test_logits = predict(best_model, args.model, data, views, ti, args.device)
    test_ctrl = {d: (control[d][0][ti], control[d][1]) for d in drugs}
    test_per, test_macro = per_drug(data.Y[ti], test_logits, drugs, control=test_ctrl)
    cv_per = {d: {"cv_auc_mean": float(np.nanmean([f["per_drug"][d]["auc"] for f in folds])),
                  "cv_auc_std": float(np.nanstd([f["per_drug"][d]["auc"] for f in folds])),
                  "test": test_per[d]} for d in drugs}
    macro_cv = [f["macro_auc_trained_drugs"] for f in folds
                if f["macro_auc_trained_drugs"] == f["macro_auc_trained_drugs"]]

    heldout = None
    if args.hold_out:
        j = drugs.index(args.hold_out)
        S = fields.cosine()[j]
        cand = [i for i, d in enumerate(drugs) if d != args.hold_out]
        near = max(cand, key=lambda i: S[i])
        sub = predict(best_model, args.model, data, views, ti, args.device,
                      drug_idx=torch.tensor([near], device=args.device))
        heldout = {"drug": args.hold_out, "nearest_trained_drug": drugs[near],
                   "nearest_cosine": float(S[near]),
                   "own_fields": test_per[args.hold_out],
                   "nearest_classmate_baseline": _metrics(
                       data.Y[ti, j], 1.0 / (1.0 + np.exp(-sub[:, 0]))),
                   "cv_auc_mean": cv_per[args.hold_out]["cv_auc_mean"]}
        print(f"[ab] HELD OUT {args.hold_out}: own fields TEST AUC "
              f"{heldout['own_fields']['auc']:.4f} vs {drugs[near]}-substitute "
              f"{heldout['nearest_classmate_baseline']['auc']:.4f}", flush=True)

    print(f"[ab] {tag} CV macro AUC {np.mean(macro_cv):.4f} | TEST macro AUC "
          f"{test_macro:.4f} (best fold {best_fold})", flush=True)

    pred = pd.DataFrame({"New_ID": [data.ids[i] for i in ti]})
    for j, d in enumerate(drugs):
        pred[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-test_logits[:, j]))
        pred[f"y_{d}"] = data.Y[ti, j]
    pred.to_csv(out_dir / f"{tag}_test_predictions.csv", index=False)

    weights = Path(args.weights_dir) / out_dir.name / tag / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": best_model.config, "state_dict": best_model.state_dict(),
                "fold": best_fold, "drug_fields": fields.config(),
                "event_vocab": (None if views.keep is None else views.keep.tolist()),
                "token_config": ts.config, "args": vars(args)}, weights)

    result = {
        "arch": "abstract", "model": args.model, "tag": tag, "drugs": drugs,
        "trained_drugs": trained, "held_out_drug": args.hold_out,
        "single_task": not multi, "n_params": n_params, "n_isolates": len(data.ids),
        "drug_fields": fields.config(),
        "events": event_info,
        "gi_bias": (None if gi_info is None else
                    {k: gi_info[k] for k in gi_info if k != "matrix"}),
        "tokens": {k: v for k, v in ts.config.items() if k != "frames"},
        "capacity": caps, "max_variants": MAX_VARIANTS,
        "protocol": {"epochs": args.epochs, "patience": args.patience,
                     "min_epochs": args.min_epochs, "min_delta": args.min_delta,
                     "batch_size": args.batch_size, "monitor": "auc_trained_drugs",
                     "lr": LR if args.lr is None else args.lr,
                     "weight_decay": args.weight_decay, "seed": args.seed},
        "split_file": split_file, "cv_folds": folds,
        "cv_auc_mean": float(np.mean(macro_cv)) if macro_cv else float("nan"),
        "cv_auc_std": float(np.std(macro_cv)) if macro_cv else float("nan"),
        "test_model_fold": best_fold, "test_macro_auc": test_macro,
        "per_drug": cv_per, "held_out": heldout, "weights": str(weights),
        "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if not multi:
        result.update(drug=tag, test=test_per[tag])
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"[ab] wrote {out_dir / f'{tag}.json'} ({result['seconds']} s)", flush=True)
    return result


if __name__ == "__main__":
    main()
