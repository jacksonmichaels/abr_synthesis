"""
Train and evaluate DrugFusion: one model over (isolate, drug) pairs.

    # the pair model over all 11 drugs, lineage 2 held out, drug vector as query
    python -m models.drugfusion.train --drugs all --arm A2 --split-dir outputs/results/splits/heldout_2 --run df_A2_L2
    # the single-task gate: the same architecture on one drug's rows only
    python -m models.drugfusion.train --drugs PYRAZINAMIDE --arm A2 --split-dir outputs/results/splits/heldout_2 --run df_S1_PZA_L2
    # a held-out drug: moxifloxacin never appears in training, then is scored
    python -m models.drugfusion.train --drugs all --arm A2 --hold-out MOXIFLOXACIN --split-dir outputs/results/splits/heldout_2 --run df_H_MOXI_L2
    # the shuffled-feature control, and the frozen-tower arm
    python -m models.drugfusion.train --drugs all --arm A2 --shuffle-features 0 ...
    python -m models.drugfusion.train --drugs all --arm A2 --freeze-tower --tower-weights <v5_fixed best.pt> ...

Run it through sbatch, not in an interactive session.

Protocol, identical to LocusFusion v5_fixed so cells pair: the split file's TEST
rows are held out, its folds 0-4 are the CV folds, alpha class weights are fit
per drug on the training rows, Adam at exp(-9), early stopping on validation
macro AUC with best-weight restore, TEST = the best CV fold's model scored once.
Tokens come from the same cache as LocusFusion.

What differs from LocusFusion. There is one output, not one per drug: a logit is
produced from the genotype and a drug feature vector, so drugs are rows. A
missing phenotype is simply an absent pair. `--hold-out` removes a drug from
training entirely (its loss column is masked and the feature scaler is fit
without it), then scores it from its features alone, against the baseline of
substituting its nearest trained drug's vector.

Reported on every run, per drug and never pooled over pairs:
  - AUC on each CV fold and on TEST
  - AUC restricted to isolates susceptible to the other drugs in the drug's
    class (the co-resistance control; for a drug with no classmate, to isolates
    susceptible to both isoniazid and rifampicin, i.e. non-MDR)
  - val_ids_sha1 per fold, so cells pair against existing results

Writes <out>/<TAG>.json and <out>/<TAG>_test_predictions.csv with
<out> = paths.RESULTS_DIR/drugfusion/<run>, and the best fold's weights to
<weights-dir>/<run>/<TAG>/best.pt.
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
from models.drugfusion import extra_drugs as xd
from models.drugfusion import features as ft
from models.drugfusion import representations as reps
from models.drugfusion.network import ARMS, DF_DEFAULTS, DrugFusionNet, parse_drug_blocks
from models.locusfusion.layout import DIST_MISSING, describe_input
from models.locusfusion.network import (LF_DEFAULTS, locus_positions, proximity_groups,
                                        proximity_table, shuffle_proximity_rows)
from models.locusfusion.tokenizer import ALL_DRUGS, MAX_VARIANTS, load_or_build
from models.locusfusion.train import MODEL_KEYS, Data


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drugs", nargs="+", default=["all"], help="one drug, several, or 'all'")
    ap.add_argument("--arm", default="A2", choices=ARMS, help="where the drug vector joins")
    ap.add_argument("--drug-repr", default="genes_dense", choices=sorted(reps.REGISTRY),
                    help="how the drug is represented. 'genes_dense' (default) = one DENSE "
                         "token per target gene, with drug class and chemistry as context "
                         "on every token; 'genes' = the sparse one-hot version, which also "
                         "spends a token each on class and chemistry; '*_id' adds gene "
                         "identity; 'vector' = the flat 64-dim feature vector; 'onehot' = "
                         "drug identity (A0's control, cannot score a held-out drug)")
    ap.add_argument("--features", default="all", choices=sorted(ft.FEATURE_SETS),
                    help="feature blocks; only the 'vector' representation uses this")
    ap.add_argument("--shuffle-features", type=int, default=None, metavar="SEED",
                    help="permute drug vectors across drugs: the I-SHUF control")
    ap.add_argument("--shuffle-distance", type=int, default=None, metavar="SEED",
                    help="permute the per-drug binding-site DISTANCE rows across drugs: "
                         "the shuffle control for a distance-only drug input "
                         "(experiments/drug_arbitrary). Drugs that shared a distance row "
                         "still share one, so the shuffle is no finer an identifier than "
                         "the unshuffled table, and held-out drugs keep their own row. "
                         "Off by default; needs distance channels")
    ap.add_argument("--extra-drug-sites", action="store_true",
                    help="--extra-drugs only: give OFLOXACIN, RIFABUTIN and PROTHIONAMIDE "
                         "the per-residue distance channel of the site they bind "
                         "(models/drugfusion/extra_drugs.EXTRA_DRUG_SITES), so a "
                         "never-trained drug has a structure-derived input instead of 'no "
                         "distance anywhere'. Those rows are bit-identical to LEVOFLOXACIN, "
                         "RIFAMPICIN and ETHIONAMIDE respectively -- read the docstring "
                         "there before reading a result off this flag. Off by default")
    ap.add_argument("--no-distance", action="store_true",
                    help="drop the binding-site distance channels from the genotype "
                         "token entirely: 49 channels, not 51 or 60. The genotype "
                         "tower then carries nothing indexed by the drug set, so "
                         "stage 1 is drug-independent again (one pass per isolate, "
                         "not one per (isolate, drug)) and an unseen drug needs no "
                         "new channel. Only 25 of 209 (drug, locus) pairs have a "
                         "distance at all, and the drug tower still carries "
                         "prox_closest and frac_within_8A per (drug, gene) -- what "
                         "is lost is residue-level resolution.")
    ap.add_argument("--mask-confounders", action="store_true",
                    help="arms A0/A2/A3/A6: hide from each drug every locus that is a "
                         "known resistance gene for ANOTHER drug and not for it "
                         "(modalities/confound.py). One model for all drugs still; the "
                         "mask is per (drug, locus) and applied wherever loci are read")
    ap.add_argument("--mask-p", type=float, default=1.0, metavar="P",
                    help="--mask-confounders only: hide each of a drug's confounding loci "
                         "with probability P on each TRAINING step, and nothing at all in "
                         "eval (dropout over loci, the shape of --drug-block-dropout). "
                         "1.0 (default) is the fixed mask in training and in eval, and "
                         "draws no random numbers. P < 1 is the training augmentation of "
                         "experiments/confound_augment, where the question is whether the "
                         "UNMASKED score holds up and not how much the confounds were worth")
    ap.add_argument("--mask-seed", type=int, default=0,
                    help="seed of the mask's own rng stream (not the global one, so the "
                         "dropout draws do not move); per fold it is --mask-seed + fold")
    ap.add_argument("--mask-eval", default="as_trained", choices=("as_trained", "both"),
                    help="'both' also scores every fold and TEST with the mask switched "
                         "the other way, from the SAME weights, into `secondary_eval` of "
                         "the result JSON. The model has every locus either way, so both "
                         "regimes are defined for any --mask-confounders run here")
    ap.add_argument("--target-mask", default="ec", choices=("ec", "targets"),
                    help="arm A5 only: which loci a drug may read. 'targets' is its "
                         "own genes; 'ec' (default) widens that by shared EC class, "
                         "so an unseen drug's unseen target still selects loci")
    ap.add_argument("--mask-floor", type=float, default=0.0,
                    help="arm A5 only: attention weight left on a disallowed locus. "
                         "0 (default) is a hard mask; a small value makes it a strong "
                         "prior that strong evidence can still overcome")
    ap.add_argument("--gi-bias", default="none",
                    choices=("none", "gi1", "gi2", "iptm"),
                    help="arm A4 only: fill locus_feat from the Kresse genetic-"
                         "interaction matrix, so the drug-by-locus attention bias "
                         "carries real interaction data. 'none' (default) leaves it "
                         "zero, which makes A4 a purely architectural test. Needs "
                         "the parse: python -m modalities.gene_interaction.parse_gi")
    ap.add_argument("--gi-stats", default="genome", choices=("genome", "local"),
                    help="mean/sd for the GI rescale: over all 289,941 screened "
                         "pairs ('genome') or only the 210 among the 19 loci")
    ap.add_argument("--gi-scale", default="clip", choices=("clip", "maxabs"),
                    help="map the standardised GI onto [-1, 1] by clipping at 3 sd "
                         "('clip') or by dividing by the largest |z| ('maxabs')")
    ap.add_argument("--hold-out", nargs="+", default=[], metavar="DRUG",
                    help="drugs removed from training entirely, then scored from their "
                         "features. Several may be held out at once.")
    ap.add_argument("--rotate-holdout", type=int, default=0, metavar="K",
                    help="each epoch, K of the TRAINED drugs leave the loss (their alpha "
                         "column is zeroed for that epoch), cycling in drug order so every "
                         "trained drug sits out equally often. Validation and early "
                         "stopping still score every trained drug. 0 = off.")
    ap.add_argument("--train-extra", nargs="+", default=[], metavar="DRUG",
                    help="with --extra-drugs: extras to TRAIN on rather than hold out, so "
                         "the drug axis is wider than the eleven (14 trained / 3 held out)")
    ap.add_argument("--extra-drugs", action="store_true",
                    help="add the updated phenotype table's test drugs (OFLOXACIN, "
                         "PROTHIONAMIDE, PARA-AMINOSALICYLIC_ACID, CYCLOSERINE, "
                         "AMOXICILLIN, RIFABUTIN) and hold out every one of them. "
                         "Needs ABR_PHENOTYPE_CSV pointing at the updated table.")
    ap.add_argument("--freeze-tower", action="store_true",
                    help="train the drug side only (use with --tower-weights)")
    ap.add_argument("--tower-weights", default=None,
                    help="a trained LocusFusion v5_fixed best.pt to initialise the tower from")
    sp = ap.add_mutually_exclusive_group()
    sp.add_argument("--split-dir", default=paths.SPLIT_DIR)
    sp.add_argument("--split-file", help="one split file (New_ID, role, fold)")
    ap.add_argument("--run", default="df_A2", help="results go to RESULTS_DIR/drugfusion/<run>")
    ap.add_argument("--out", default=None, help="results folder (overrides --run)")
    ap.add_argument("--weights-dir", default=str(paths.RESULTS_DIR.parent / "model_weights_df"))
    ap.add_argument("--token-cache", default=str(paths.LF_TOKEN_CACHE))
    ap.add_argument("--genotype-dir", default=paths.REAL_GENOTYPE_DIR)
    ap.add_argument("--regulatory-dir", default=paths.ATG_REGULATORY_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-epochs", type=int, default=50)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="default exp(-9), as v5_fixed")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="only these CV folds")
    for k, v in {**LF_DEFAULTS, **DF_DEFAULTS}.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    args.drugs = ALL_DRUGS if [d.lower() for d in args.drugs] == ["all"] else \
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
    # fail here, not after the token cache is built, on a bad block name
    args.drug_block_ablate = ",".join(parse_drug_blocks(args.drug_block_ablate))
    if (args.drug_block_ablate or args.drug_block_dropout > 0) \
            and (args.drug_repr not in ("genes_dense", "genes_dense_norole")
                 or args.arm == "A0"):
        raise SystemExit("--drug-block-ablate / --drug-block-dropout gate the three blocks "
                         "of a dense drug vector; they need --drug-repr genes_dense or genes_dense_norole "
                         "(and not arm A0, which forces a one-hot representation)")
    if args.hold_out:
        missing = [d for d in args.hold_out if d not in args.drugs]
        if missing:
            raise SystemExit(f"--hold-out {missing} not among --drugs")
        if len(args.drugs) - len(args.hold_out) < 1:
            raise SystemExit("--hold-out needs at least one other drug to train on")
        if args.arm == "A0" or args.drug_repr == "onehot":
            raise SystemExit("a one-hot representation has no row for a held-out drug, so it "
                             "cannot score one. Use the nearest-classmate baseline this run "
                             "reports, or pass --drug-repr genes.")
    n_trained = len(args.drugs) - len(args.hold_out)
    if not 0 <= args.rotate_holdout < max(n_trained, 1):
        raise SystemExit(f"--rotate-holdout {args.rotate_holdout} must leave at least one "
                         f"of the {n_trained} trained drugs in the loss each epoch")
    if args.no_distance and args.prox_mode != "per_drug":
        raise SystemExit("--no-distance removes the distance channels, so "
                         "--prox-mode single has nothing to select; drop one of them")
    if args.shuffle_distance is not None and args.no_distance:
        raise SystemExit("--shuffle-distance permutes the distance rows and "
                         "--no-distance removes them; drop one of them")
    if args.extra_drug_sites and not args.extra_drugs:
        raise SystemExit("--extra-drug-sites gives the SIX extra drugs a distance row; "
                         "add --extra-drugs, or drop it")
    if args.extra_drug_sites and args.no_distance:
        raise SystemExit("--extra-drug-sites fills distance rows and --no-distance "
                         "removes the channels that would read them; drop one of them")
    if not 0.0 <= args.mask_p <= 1.0:
        raise SystemExit(f"--mask-p must be in [0, 1], got {args.mask_p}")
    if (args.mask_p != 1.0 or args.mask_seed != 0 or args.mask_eval != "as_trained") \
            and not args.mask_confounders:
        raise SystemExit("--mask-p / --mask-seed / --mask-eval say HOW the confound mask "
                         "applies; add --mask-confounders, or drop them")
    if args.freeze_tower and not args.tower_weights:
        print("[df] WARNING: --freeze-tower without --tower-weights freezes an untrained tower",
              flush=True)
    return args


def class_control_mask(Y, drugs, drug):
    """Rows of Y to keep for the co-resistance control on `drug`: isolates
    susceptible (1) to every other drug of the same class. A drug with no
    classmate falls back to susceptible to isoniazid and rifampicin (non-MDR).

    Returns (mask, the drugs the restriction used)."""
    cls = ft.DRUG_CLASS.get(drug)
    others = [d for d in drugs if d != drug and ft.DRUG_CLASS.get(d) == cls]
    if not others:
        others = [d for d in ("ISONIAZID", "RIFAMPICIN") if d in drugs and d != drug]
    mask = np.ones(len(Y), bool)
    for d in others:
        mask &= Y[:, drugs.index(d)] == 1
    return mask, others


def per_drug(Y, logits, drugs, control=None):
    """{drug: metrics}, plus the macro AUC over the drugs with a valid AUC.
    Predictions are P(susceptible), as everywhere else in the repo."""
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


#: the split builder's feasibility rule (`build_holdout_splits --min-class`):
#: a drug is scorable on TEST only with this many resistant AND susceptible
#: isolates there. LEVOFLOXACIN in lineage 2 has 24 resistant, so it fails.
MIN_TEST_CLASS = 50


def scorable_macro(per, drugs, min_class=MIN_TEST_CLASS):
    """(macro AUC, drugs) over `drugs` whose TEST set has at least `min_class`
    isolates of each class. `test_macro_auc` averages every drug with a valid
    AUC, which lets a 24-resistant LEVOFLOXACIN cell move the macro; this is
    the same number with that cell left out. Class counts are symmetric, so
    the R/S labelling convention does not matter."""
    keep = [d for d in drugs
            if min(per[d].get("n_R", 0), per[d].get("n_S", 0)) >= min_class
            and per[d]["auc"] == per[d]["auc"]]
    return (float(np.mean([per[d]["auc"] for d in keep])) if keep else float("nan")), keep


def distance_table(drugs, loci, args, verbose=True):
    """(proximity table, what it holds) for the genotype token's distance
    channel, honouring `--extra-drug-sites` and `--shuffle-distance`.

    The description travels into the result JSON so a run cannot be read as
    distance-conditioned when its rows were empty or permuted: it records the
    groups of drugs sharing one row (indistinguishable to a model whose only
    drug input is this channel), the drugs with no distance anywhere, and the
    shuffle map.
    """
    drugs = list(drugs)
    distances = load_distances()
    info = {"extra_drug_sites": bool(args.extra_drug_sites),
            "shuffle_seed": args.shuffle_distance}
    if args.extra_drug_sites:
        distances, added = xd.extra_drug_distances(distances, drugs)
        info["added"] = [{"drug": d, "locus": l, "same_as": s} for d, l, s in added]
        if verbose:
            print("[df] extra-drug sites: "
                  + ", ".join(f"{d}|{l} (= {s})" for d, l, s in added), flush=True)
    prox = proximity_table(drugs, list(loci), distances)
    groups = [[drugs[i] for i in g] for g in proximity_groups(prox)]
    info["row_groups"] = groups
    info["n_distinct_rows"] = len(groups)
    # drugs whose row is DIST_MISSING everywhere: the channel tells the model
    # nothing about them, whatever the flags say
    info["no_distance_drugs"] = [d for j, d in enumerate(drugs)
                                 if float(prox[j].max()) <= DIST_MISSING]
    if verbose and not args.no_distance:
        print(f"[df] distance rows: {len(groups)} distinct over {len(drugs)} drugs; "
              f"groups {groups}; no distance at all for "
              f"{info['no_distance_drugs'] or 'none'}", flush=True)
    if args.shuffle_distance is not None:
        held = [j for j, d in enumerate(drugs) if d in set(args.hold_out)]
        prox, rows = shuffle_proximity_rows(prox, args.shuffle_distance, keep=held)
        info["shuffle_rows"] = {drugs[i]: drugs[s] for i, s in sorted(rows.items())}
        if verbose:
            print("[df] distance rows PERMUTED: "
                  + ", ".join(f"{drugs[i]}<-{drugs[s]}" for i, s in sorted(rows.items())
                              if i != s), flush=True)
    return prox, info


def _drug_input(model, distance_info):
    """What the drug actually entered the model through, read off the trained
    model and the distance table -- never off the command line.

    `--drug-block-ablate genes,class,chem` makes `u_d` constant, so the drug
    tower stops being a drug input; the genotype-side `site_proximity` channel
    is a drug input only under `prox_mode="single"`, where the token carries
    the QUERIED drug's distance (under `per_drug` every drug's channel is in
    every token, so the token is the same whichever drug is asked about). A run
    with neither is a drug-blind floor, and `conditioned_by == []` says so
    however the run is named.
    """
    tower = getattr(model, "drug_tower", None)
    blocks = list(getattr(tower, "BLOCKS", ()) or ())
    ablated = list(getattr(model, "drug_block_ablate", ()) or ())
    live = [b for b in blocks if b not in ablated]
    # a representation with no gateable blocks (`vector`, `onehot`, the sparse
    # `genes`) is wholly live: no block flag can switch it off
    tower_on = bool(live) if blocks else True
    geno = model.geno
    single = getattr(geno, "prox_mode", "per_drug") == "single"
    dist_on = bool(getattr(geno, "dist_drugs", ())) and single
    # a permuted or empty table is still a drug input; an all-missing row for a
    # given drug is not, which is why the per-drug list travels with it
    return {"repr": model.repr_name,
            "blocks": blocks, "blocks_ablated": ablated, "blocks_live": live,
            "drug_tower_is_a_drug_input": tower_on,
            "prox_mode": getattr(geno, "prox_mode", None),
            "distance_is_a_drug_input": dist_on,
            "conditioned_by": ([f"drug tower ({', '.join(live) or model.repr_name})"]
                               if tower_on else [])
                              + (["genotype site_proximity channel"] if dist_on else []),
            "distance_table": distance_info}


def predict(model, data, idx, bs=512, drug_idx=None):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = data.batch(idx[s:s + bs])
            out.append(model(**{k: b[k] for k in MODEL_KEYS},
                             drug_idx=drug_idx).float().cpu().numpy())
    n_q = len(model.drugs) if drug_idx is None else len(drug_idx)
    return np.concatenate(out) if out else np.zeros((0, n_q))


def rotation_cols(epoch, k, cols):
    """The `k` columns of `cols` that sit out of the loss in `epoch` (0-based):
    a window of k moving k places per epoch around `cols`, so every drug is
    out exactly k times in every len(cols) epochs."""
    n = len(cols)
    return [cols[(epoch * k + i) % n] for i in range(k)] if k else []


def train_fold(model, data, alpha, tr, va, args, fold, monitor_cols):
    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay) \
        if len(params) == sum(1 for _ in model.parameters()) else \
        torch.optim.Adam(params, lr=LR if args.lr is None else args.lr,
                         weight_decay=args.weight_decay)
    stopper = EarlyStopper(args.patience, args.min_delta, mode="max", min_epochs=args.min_epochs)
    alpha_t = torch.as_tensor(alpha, device=args.device)
    hist = {"train_loss": [], "val_auc": []}
    for ep in range(args.epochs):
        model.train()
        out_cols = rotation_cols(ep, getattr(args, "rotate_holdout", 0), monitor_cols)
        perm = tr[np.random.permutation(len(tr))]
        tot = seen = 0.0
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            x = data.batch(b)
            a = alpha_t[torch.as_tensor(b, device=args.device)]
            if out_cols:                 # --rotate-holdout: this epoch's drugs carry no loss
                a[:, out_cols] = 0.0
            loss = masked_weighted_bce(model(**{k: x[k] for k in MODEL_KEYS}), a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            seen += len(b)
        hist["train_loss"].append(tot / seen)
        # monitored on the TRAINED drugs only: a held-out drug must not steer
        # early stopping, or it is not held out
        _, val = per_drug(data.Y[va][:, monitor_cols], predict(model, data, va)[:, monitor_cols],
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
    out_dir = Path(args.out) if args.out else paths.RESULTS_DIR / "drugfusion" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.split_file or str(Path(args.split_dir) / f"{tag}.csv")
    print(f"[df] arm={args.arm} drugs={drugs} hold_out={args.hold_out} "
          f"features={args.features} device={args.device} out={out_dir}", flush=True)

    # drug features. The scaler is fit on the TRAINED drugs only, so a held-out
    # drug's chemistry never reaches the z-scores.
    trained = [d for d in drugs if d not in set(args.hold_out)]
    repr_name = "onehot" if args.arm == "A0" else args.drug_repr
    kw = {"fit_drugs": trained, "shuffle_seed": args.shuffle_features}
    if repr_name == "vector":
        kw["blocks"] = args.features
    elif repr_name == "onehot":
        kw = {}
    feats = reps.build(repr_name, drugs, **kw)
    print(f"[df] drug repr {feats.name}: kind={feats.kind} d_feat={feats.d_feat} "
          f"n_tokens={feats.n_tokens}", flush=True)
    if feats.kind == "tokens":
        for d in drugs:
            print(f"[df]   {d:14s} {', '.join(feats.token_labels[feats.index[d]])}", flush=True)

    ts = load_or_build(args.token_cache, drugs, args.genotype_dir, paths.REAL_PHENOTYPE_CSV,
                       args.regulatory_dir)
    data = Data(ts, drugs, split_file, args.device)
    # the genotype token's distance channel. `distance_info` records what the
    # table actually held, so a run cannot be read as distance-conditioned when
    # its rows were empty or permuted.
    prox, distance_info = distance_table(drugs, ts.loci, args)
    capacity = {k: getattr(args, k) for k in LF_DEFAULTS}
    if args.genome_pos != "none":
        capacity["locus_pos"] = locus_positions(args.genotype_dir, ts.loci)
    df_capacity = {k: getattr(args, k) for k in DF_DEFAULTS}

    # arm A4's drug-by-locus attention bias. Zero unless --gi-bias names an
    # experiment, in which case A4 is testing the GI data and not just the
    # architecture. The loader zeroes unmeasured pairs and the diagonal.
    locus_feat, gi_info = None, None
    if args.gi_bias != "none":
        if args.arm != "A4":
            raise SystemExit(f"--gi-bias is arm A4 only, got arm {args.arm}")
        from modalities.gene_interaction.load import drug_locus_bias
        locus_feat, gi_info = drug_locus_bias(
            list(drugs), experiment=args.gi_bias,
            stats=args.gi_stats, scale=args.gi_scale)
        empty = [d for k, d in enumerate(drugs) if not locus_feat[k].any()]
        print(f"[df] gi bias {args.gi_bias} stats={args.gi_stats} "
              f"scale={args.gi_scale} mean={gi_info['mean']:+.4f} "
              f"sd={gi_info['sd']:.4f} over {gi_info['n_stat']:,} pairs; "
              f"absent loci {gi_info['absent_loci']}; "
              f"all-zero rows {empty or 'none'}", flush=True)

    # arm A5's fixed locus prior, built from the same annotation the drug tower
    # reads -- no phenotype, no resistance catalogue, so it is safe for a
    # held-out drug.
    tmask, mask_info = None, None
    if args.arm == "A5":
        from models.drugfusion.target_mask import mask_bias
        tmask, mask_info = mask_bias(list(drugs), ts.loci, scope=args.target_mask,
                                     floor=args.mask_floor)
        print(f"[df] A5 target mask scope={args.target_mask} floor={args.mask_floor} "
              f"mean allowed {mask_info['mean_allowed']:.1f}/{len(ts.loci)} loci; "
              f"unrestricted {mask_info['unrestricted_drugs'] or 'none'}", flush=True)

    hidden, confound_info, second = None, None, None
    if args.mask_confounders:
        from modalities import confound as cf
        hidden = cf.hidden_matrix(list(drugs), ts.loci)
        policy = cf.MaskPolicy(args.mask_p, args.mask_seed)
        confound_info = cf.describe(list(drugs), ts.loci, hidden, policy=policy)
        confound_info["eval_regime"] = policy.config()["eval_mode"]
        print(f"[df] confound mask: hidden loci per drug {confound_info['n_hidden']}; "
              f"p={args.mask_p} per training step, eval "
              f"{confound_info['eval_regime']}", flush=True)
        if args.mask_eval == "both":
            second = cf.OFF if confound_info["eval_regime"] == cf.FIXED else cf.FIXED
            print(f"[df] scoring every fold and TEST under both regimes: "
                  f"{confound_info['eval_regime']} (primary) and {second}", flush=True)

    def build():
        m = DrugFusionNet(ts.loci, ts.kept, drugs, feats, arm=args.arm, locus_mask=hidden,
                          locus_mask_p=args.mask_p, locus_mask_seed=args.mask_seed,
                          prox=(None if args.no_distance else prox),
                          dist_drugs=() if args.no_distance else list(drugs),
                          max_variants=MAX_VARIANTS,
                          locus_feat=locus_feat, target_mask=tmask,
                          **df_capacity, **capacity).to(args.device)
        if args.tower_weights:
            ck = torch.load(args.tower_weights, map_location=args.device, weights_only=False)
            missing, unexpected = m.load_genotype_tower(ck["state_dict"])
            print(f"[df] tower from {args.tower_weights}: {len(missing)} missing, "
                  f"{len(unexpected)} unexpected", flush=True)
        if args.freeze_tower:
            m.freeze_genotype_tower()
        return m

    # a held-out drug's loss column is masked on every row
    alpha = _alpha_matrix(data.Y, data.train_idx, len(drugs))
    for d in args.hold_out:
        alpha[:, drugs.index(d)] = 0.0
    monitor_cols = [j for j, d in enumerate(drugs) if d not in set(args.hold_out)]
    control = {d: class_control_mask(data.Y, drugs, d) for d in drugs}

    folds, best = [], (-np.inf, None, None)
    run_folds = args.folds if args.folds is not None else range(len(data.folds))
    n_params = None
    def score(model, idx, regime=None):
        """(per-drug metrics, macro) on `idx`, optionally forcing a mask regime."""
        ctrl = {d: (control[d][0][idx], control[d][1]) for d in drugs}
        if regime is None:
            return per_drug(data.Y[idx], predict(model, data, idx), drugs, control=ctrl)
        with model.locus_mask_mode(regime):
            return per_drug(data.Y[idx], predict(model, data, idx), drugs, control=ctrl)

    for fold in run_folds:
        tr, va = data.folds[fold]
        model = build()
        if model.mask_policy is not None:
            # the mask's own rng stream, per fold, like the torch seed in train_fold
            model.mask_policy.reseed(args.mask_seed + fold)
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[df] {n_params:,} parameters ({trainable:,} trainable), "
                  f"token width {model.geno.c_tok}", flush=True)
        best_epoch, hist = train_fold(model, data, alpha, tr, va, args, fold, monitor_cols)
        per, macro = score(model, va)
        monitored = float(np.mean([per[drugs[j]]["auc"] for j in monitor_cols
                                   if per[drugs[j]]["auc"] == per[drugs[j]]["auc"]]))
        rec = {"fold": fold, "best_epoch": best_epoch, "macro_auc": macro,
               "macro_auc_trained_drugs": monitored, "per_drug": per, "history": hist,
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
            print(f"[df] {tag} fold {fold}: {second} macro AUC {s_macro:.4f}", flush=True)
        folds.append(rec)
        print(f"[df] {tag} fold {fold}: val macro AUC {macro:.4f} "
              f"(trained drugs {monitored:.4f}, best epoch {best_epoch})", flush=True)
        if monitored == monitored and monitored > best[0]:
            best = (monitored, fold, model)
    best_auc, best_fold, best_model = best
    if best_model is None:
        best_fold, best_model = folds[-1]["fold"], model

    ti = data.test_idx
    test_logits = predict(best_model, data, ti)
    test_ctrl = {d: (control[d][0][ti], control[d][1]) for d in drugs}
    test_per, test_macro = per_drug(data.Y[ti], test_logits, drugs, control=test_ctrl)
    cv_per = {d: {"cv_auc_mean": float(np.nanmean([f["per_drug"][d]["auc"] for f in folds])),
                  "cv_auc_std": float(np.nanstd([f["per_drug"][d]["auc"] for f in folds])),
                  "test": test_per[d]} for d in drugs}
    macro_cv = [f["macro_auc_trained_drugs"] for f in folds
                if f["macro_auc_trained_drugs"] == f["macro_auc_trained_drugs"]]

    # the second regime, from the best fold's weights -- the same model, not a
    # second selection: re-choosing the best fold on the other regime would make
    # the pair two different estimators.
    secondary = None
    if second is not None:
        with best_model.locus_mask_mode(second):
            s_logits = predict(best_model, data, ti)
        s_per, s_macro = per_drug(data.Y[ti], s_logits, drugs, control=test_ctrl)
        s_cv = [f["secondary_eval"]["macro_auc"] for f in folds
                if f["secondary_eval"]["macro_auc"] == f["secondary_eval"]["macro_auc"]]
        s_pred = out_dir / f"{tag}_test_predictions_{second}.csv"
        sp = pd.DataFrame({"New_ID": [data.ids[i] for i in ti]})
        for j, d in enumerate(drugs):
            sp[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-s_logits[:, j]))
            sp[f"y_{d}"] = data.Y[ti, j]
        sp.to_csv(s_pred, index=False)
        secondary = {
            "regime": second, "test_model_fold": best_fold,
            "cv_folds": [{"fold": f["fold"], **f["secondary_eval"]} for f in folds],
            "per_drug": {d: {"cv_auc_mean": float(np.nanmean(
                                 [f["secondary_eval"]["per_drug"][d]["auc"] for f in folds])),
                             "cv_auc_std": float(np.nanstd(
                                 [f["secondary_eval"]["per_drug"][d]["auc"] for f in folds])),
                             "test": s_per[d]} for d in drugs},
            "cv_auc_mean": float(np.mean(s_cv)) if s_cv else float("nan"),
            "cv_auc_std": float(np.std(s_cv)) if s_cv else float("nan"),
            "test_macro_auc": s_macro, "predictions": str(s_pred),
        }
        print(f"[df] {tag} {second} CV macro AUC {secondary['cv_auc_mean']:.4f} | "
              f"TEST {s_macro:.4f}", flush=True)

    # the held-out-drug baseline, no extra training: score the held-out drug by
    # substituting its nearest TRAINED drug's feature vector. Beating this is
    # the claim; tying it means the features carry only class membership.
    heldout, heldout_all = None, []
    held = set(args.hold_out)
    # the substitute must come from a TRAINED drug: with several drugs held out
    # at once, the nearest neighbour may itself be held out and would carry no
    # training signal either.
    cand = [i for i, d in enumerate(drugs) if d not in held]
    for ho in args.hold_out:
        j = drugs.index(ho)
        S = feats.cosine()[j]
        near = max(cand, key=lambda i: S[i])
        sub = predict(best_model, data, ti, drug_idx=torch.tensor([near], device=args.device))
        rec = {
            "drug": ho,
            "nearest_trained_drug": drugs[near],
            "nearest_cosine": float(S[near]),
            "own_features": test_per[ho],
            "nearest_classmate_baseline": _metrics(data.Y[ti, j],
                                                   1.0 / (1.0 + np.exp(-sub[:, 0]))),
            "cv_auc_mean": cv_per[ho]["cv_auc_mean"],
        }
        heldout_all.append(rec)
        own = (rec["own_features"] or {}).get("auc")
        base = (rec["nearest_classmate_baseline"] or {}).get("auc")
        fmt = lambda v: "n/a" if v is None or v != v else f"{v:.4f}"
        print(f"[df] HELD OUT {ho}: own features TEST AUC {fmt(own)} vs "
              f"{drugs[near]}-substitute {fmt(base)}", flush=True)
    # one held-out drug keeps the original scalar shape, so every existing
    # reader of "held_out" still works
    if len(heldout_all) == 1:
        heldout = heldout_all[0]

    print(f"[df] {tag} CV macro AUC {np.mean(macro_cv):.4f} | TEST macro AUC {test_macro:.4f} "
          f"(best fold {best_fold})", flush=True)

    pred = pd.DataFrame({"New_ID": [data.ids[i] for i in ti]})
    for j, d in enumerate(drugs):
        pred[f"P_S_{d}"] = 1.0 / (1.0 + np.exp(-test_logits[:, j]))
        pred[f"y_{d}"] = data.Y[ti, j]
    pred.to_csv(out_dir / f"{tag}_test_predictions.csv", index=False)

    weights = Path(args.weights_dir) / out_dir.name / tag / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": best_model.config, "kept": ts.kept.tolist(),
                "state_dict": best_model.state_dict(), "fold": best_fold,
                "drug_features": feats.config(), "token_config": ts.config,
                "args": vars(args)}, weights)

    # additive: the same macro over trained drugs with enough of both classes
    # on TEST (held-out and never-trained drugs are reported under held_out)
    scorable = scorable_macro(test_per, trained)
    result = {
        "arch": "drugfusion", "arm": args.arm, "tag": tag, "drugs": drugs,
        "trained_drugs": trained,
        "held_out_drug": (args.hold_out[0] if len(args.hold_out) == 1 else None),
        "held_out_drugs": list(args.hold_out),
        "held_out_all": heldout_all,
        "single_task": not multi, "n_params": n_params,
        "n_isolates": len(data.ids),
        # token_width / channels / distance, read off the model that was trained
        **describe_input(best_model.geno),
        "drug_features": {"set": args.features if feats.kind == "vector" else None,
                          "shuffle_seed": args.shuffle_features, **feats.config()},
        # WHAT THE DRUG INPUT ACTUALLY WAS, read off the trained model and the
        # distance table rather than off the command line. `channels` names the
        # drug blocks still alive in the drug tower, `distance` the genotype-side
        # channel; `conditioned_by` is the short answer, and "nothing" means the
        # run is a drug-blind floor whatever its name says.
        "drug_input": _drug_input(best_model, distance_info),
        "frozen_tower": bool(args.freeze_tower), "tower_weights": args.tower_weights,
        "mask_confounders": bool(args.mask_confounders),
        "confound_mask": confound_info,
        "target_mask": (None if mask_info is None else
                        {k: mask_info[k] for k in ("scope", "floor", "mean_allowed",
                                                   "allowed_per_drug",
                                                   "unrestricted_drugs")}),
        "gi_bias": (None if gi_info is None else
                    {k: gi_info[k] for k in ("experiment", "stats", "scale", "mean",
                                             "sd", "n_stat", "divisor", "clip_sd",
                                             "n_measured", "absent_loci")}),
        "tokens": {k: v for k, v in ts.config.items() if k != "frames"},
        "capacity": {**capacity, **df_capacity}, "max_variants": MAX_VARIANTS,
        "drop_synonymous": True, "keep_residue": True,
        "protocol": {"epochs": args.epochs, "patience": args.patience,
                     "min_epochs": args.min_epochs, "min_delta": args.min_delta,
                     "batch_size": args.batch_size, "monitor": "auc_trained_drugs",
                     "lr": LR if args.lr is None else args.lr,
                     "weight_decay": args.weight_decay, "seed": args.seed,
                     "rotate_holdout": args.rotate_holdout},
        "split_file": split_file, "cv_folds": folds,
        "cv_auc_mean": float(np.mean(macro_cv)) if macro_cv else float("nan"),
        "cv_auc_std": float(np.std(macro_cv)) if macro_cv else float("nan"),
        "test_model_fold": best_fold, "test_macro_auc": test_macro,
        "test_macro_auc_scorable": scorable[0], "test_scorable_drugs": scorable[1],
        "per_drug": cv_per, "held_out": heldout,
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
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"[df] wrote {out_dir / f'{tag}.json'} ({result['seconds']} s)", flush=True)
    return result


if __name__ == "__main__":
    main()
