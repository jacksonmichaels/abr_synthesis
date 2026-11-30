"""
The GenomeFusion input for DrugFusion (`--tower gf`).

`GenomeData` gives `models.drugfusion.train` the same surface LocusFusion's
`Data` does -- `ids`, `Y`, `train_idx`, `test_idx`, `folds`, `batch(idx)` --
over GenomeFusion's token store, plus the two things a sparse input needs and a
dense one does not:

    train_batches(idx, batch_size, rng)   length-grouped, capped by the locus
                                          budget (batch x widest isolate)
    eval_batches(idx)                     sorted by width, same cap

Every index is LOCAL (0 .. n kept isolates), exactly as in `Data`; the mapping
to store rows stays in here.

Labels follow the rest of the repo, R=0 / S=1, so the sigmoid is P(susceptible).
GenomeFusion's own `Labels` is on the same convention since 2026-11-22; it
encoded R=1 / S=0 before that and was flipped here on the way in.

The locus set is one set for every drug (`19r`, `19p`, `lab64r`, `genome`,
`size:N`, ...). The per-drug sets (`who_t12r`) are refused: a per-drug locus
list is itself drug information, and here the drug is supposed to enter through
its features.
"""
import numpy as np
import pandas as pd

from common import paths
from models.genomefusion.data import (BatchBuilder, Labels, TokenStore, budget_batches,
                                      length_grouped_batches)
from models.genomefusion.layout import channel_names
from models.genomefusion.network import GenomeFusionNet
from models.genomefusion.partition import load_or_build
from models.genomefusion.train import NAMED_SETS, locus_subset


def split_indices(ids, split_file):
    """(train_idx, test_idx, folds) over `ids`, read as LocusFusion's Data does."""
    sp = pd.read_csv(split_file, dtype={"New_ID": str}).drop_duplicates("New_ID")
    sp = sp.set_index("New_ID").loc[list(ids)]
    test_idx = np.nonzero((sp.role == "test").values)[0]
    train_idx = np.nonzero((sp.role == "train").values)[0]
    fold_of = sp.fold.values[train_idx]
    folds = [(train_idx[fold_of != k], train_idx[fold_of == k]) for k in sorted(set(fold_of))]
    return train_idx, test_idx, folds


class GenomeData:
    def __init__(self, drugs, split_file, device, locus_set="19r", ladder_seed=0,
                 tokens=None, partition_cache=None, locus_budget=32768,
                 eval_batch_size=64, regulated_features=True):
        if locus_set in NAMED_SETS and NAMED_SETS[locus_set] == "who_t12":
            raise ValueError(f"--locus-set {locus_set} is a per-drug list; DrugFusion "
                             "reads one locus set for every drug")
        self.drugs = list(drugs)
        self.locus_set, self.locus_budget = locus_set, int(locus_budget) or None
        self.eval_batch_size = int(eval_batch_size)
        tokens = tokens or str(paths.GF_TOKENS / "tokens.npz")
        self.partition = load_or_build(partition_cache or str(paths.GF_CACHE))
        store = TokenStore(tokens)
        # lab64r needs a drug name only to satisfy the signature; it is not per-drug
        self.loci = locus_subset(self.partition, locus_set, ladder_seed, drug=self.drugs[0])
        self.bb = BatchBuilder(store, self.partition, loci=self.loci, device=device)

        Y = Labels(store, self.drugs, paths.REAL_PHENOTYPE_CSV).Y
        sp = pd.read_csv(split_file, dtype={"New_ID": str}).drop_duplicates("New_ID")
        in_split = set(sp["New_ID"])
        keep = np.asarray([i for i, s in enumerate(store.ids)
                           if s in in_split and (Y[i] != -1).any()], np.int64)
        self.rows = keep                                   # local index -> store row
        self.ids = [store.ids[i] for i in keep]
        self.Y = Y[keep]
        self.n_active = self.bb.n_active[keep]
        self.train_idx, self.test_idx, self.folds = split_indices(self.ids, split_file)

        # isolates the split trains or tests on that the token store does not hold:
        # a cohort difference from the LocusFusion-tower runs, reported, not fatal
        used = sp[sp.role.isin(["train", "test"])]["New_ID"]
        self.n_split_not_in_store = int((~used.isin(store.index)).sum())
        self.store_stats, self.tokens_path = store.stats, tokens
        self.regulated_features = bool(regulated_features)
        self.feats = self.partition.feature_matrix(
            with_regulated=self.regulated_features)[self.loci]
        reg_full = self.partition.regulated_index()
        remap = np.full(len(self.partition.loci), -1, np.int64)
        remap[self.loci] = np.arange(len(self.loci))
        self.reg_lid = np.where(reg_full[self.loci] >= 0,
                                remap[reg_full[self.loci].clip(0)], -1)
        print(f"[data] genome tower: {len(self.loci):,} loci ({locus_set}), "
              f"{len(self.ids)} isolates, mean {self.n_active.mean():.0f} active loci "
              f"(max {int(self.n_active.max())}); split {split_file}: "
              f"train={len(self.train_idx)} test={len(self.test_idx)} "
              f"folds={[len(v) for _, v in self.folds]}; "
              f"{self.n_split_not_in_store} split isolates not in the token store",
              flush=True)

    # ---- the confound mask --------------------------------------------------
    def hidden_matrix(self, own=None):
        """(n_drugs, n_loci) bool over this locus set's compact ids: True where
        the drug may not read the locus (models.genomefusion.train.confound_loci).

        `own` is the catalogue override: it names the resistance genes of a drug
        Table 21 does not list (the never-trained drugs), or replaces them for
        the scrambled control."""
        from models.genomefusion.train import confound_loci
        M = np.zeros((len(self.drugs), len(self.loci)), bool)
        for i, d in enumerate(self.drugs):
            M[i] = np.isin(self.loci, confound_loci(self.partition, d, own))
        return M

    # ---- the tower ----------------------------------------------------------
    def build_tower(self, capacity):
        return GenomeFusionNet(self.feats, self.drugs, c_tok=self.bb.c_tok,
                               regulated_lid=self.reg_lid, **capacity)

    # ---- batches --------------------------------------------------------------
    def batch(self, idx):
        return self.bb.build(self.rows[np.asarray(idx, np.int64)])

    def train_batches(self, idx, batch_size, rng):
        return length_grouped_batches(self.n_active, np.asarray(idx, np.int64), batch_size,
                                      rng, locus_budget=self.locus_budget)

    def eval_batches(self, idx):
        return budget_batches(self.n_active, np.asarray(idx, np.int64),
                              self.eval_batch_size, self.locus_budget)

    def meta(self):
        """What the run JSON records about the genotype input."""
        return {"tower": "genomefusion", "locus_set": self.locus_set,
                "n_loci": int(len(self.loci)), "token_width": int(self.bb.c_tok),
                "channels": channel_names(), "n_feat": int(self.feats.shape[1]),
                "regulated_features": self.regulated_features,
                "n_regulated_edges": int((self.reg_lid >= 0).sum()),
                "active_loci_mean": float(self.n_active.mean()),
                "active_loci_max": int(self.n_active.max()),
                "locus_budget": self.locus_budget,
                "eval_batch_size": self.eval_batch_size,
                "n_split_isolates_not_in_store": self.n_split_not_in_store,
                "tokens": self.store_stats, "tokens_path": str(self.tokens_path),
                "partition": self.partition.meta}
