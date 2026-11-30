"""
The token store -> padded batches.

The store holds one row per token, concatenated over isolates, with the offsets
that cut it back apart. Channels are stored as compact integer codes (a residue
index, not a 23-wide one-hot), because 17.9k isolates x ~800 tokens x 57 float
channels is 3 GB while the codes are ~90 MB.

`BatchBuilder` expands every token ONCE into one (n_tokens, C) float16 matrix on
the device, so building a batch is a gather and a scatter, with no Python loop
over tokens. At ~14M tokens that matrix is about 1.6 GB in fp16.

A batch is packed (see `BatchBuilder.build`), never padded to the 6,776 loci or
to a fixed token count. A length-grouped sampler keeps the padding small: isolates are shuffled inside
buckets of similar active-locus count, so one isolate with 1,500 active loci
does not pad a whole batch of isolates with 300.
"""
import json

import numpy as np
import pandas as pd
import torch

from models.genomefusion.layout import (C_BASE, SLOTS, UPSTREAM_LENGTH, UPSTREAM_MISSING,
                                 residue_property_table)

TOKEN_FIELDS = ("locus", "pos", "base", "residue", "ref_residue", "consequence", "phase",
                "span", "region", "up_plus", "up_minus", "truncation", "flags", "codon")


class TokenStore:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.ids = [str(x) for x in z["ids"]]
        self.index = {s: i for i, s in enumerate(self.ids)}
        self.tok = {k: z[k] for k in TOKEN_FIELDS}
        self.sum_locus, self.sum_n = z["sum_locus"], z["sum_n"]
        self.sum_span, self.sum_frame, self.sum_oof = z["sum_span"], z["sum_frame"], z["sum_oof"]
        self.tok_off, self.sum_off = z["tok_off"], z["sum_off"]
        self.stats = json.loads(str(z["stats"]))
        self.path = str(path)

    def __len__(self):
        return len(self.ids)


def _run_index(keys):
    """Index of each element within its run of equal keys (keys sorted in runs)."""
    if len(keys) == 0:
        return np.zeros(0, np.int64)
    new = np.empty(len(keys), bool)
    new[0] = True
    new[1:] = keys[1:] != keys[:-1]
    run_start = np.flatnonzero(new)
    starts = np.repeat(run_start, np.diff(np.append(run_start, len(keys))))
    return np.arange(len(keys), dtype=np.int64) - starts


class BatchBuilder:
    """Expands the store once, then builds packed batches by gather/scatter."""

    def __init__(self, store, partition, loci, device="cpu"):
        self.store, self.device = store, device
        self.c_tok = C_BASE

        # per-locus lookups, so nothing below loops in Python over 15.8M tokens
        self.locus_start = np.asarray([L.start for L in partition.loci], np.int64)
        self.locus_len = np.maximum(
            np.asarray([L.end - L.start for L in partition.loci], np.float32), 1.0)
        keep = np.zeros(len(partition.loci), bool)
        keep[np.asarray(list(loci), np.int64)] = True
        kept_loci = np.flatnonzero(keep)
        remap = np.full(len(partition.loci), -1, np.int32)
        remap[kept_loci] = np.arange(len(kept_loci), dtype=np.int32)

        T = store.tok
        tok_keep = keep[T["locus"]]
        sum_keep = keep[store.sum_locus]

        # --- per-isolate offsets after filtering to the kept loci -------------
        n_iso = len(store)
        tok_iso = np.repeat(np.arange(n_iso), np.diff(store.tok_off))
        sum_iso = np.repeat(np.arange(n_iso), np.diff(store.sum_off))
        self.tok_rows = np.flatnonzero(tok_keep)
        self.sum_rows = np.flatnonzero(sum_keep)
        tki, ski = tok_iso[self.tok_rows], sum_iso[self.sum_rows]
        self.tok_off = np.concatenate([[0], np.cumsum(np.bincount(tki, minlength=n_iso))])
        self.sum_off = np.concatenate([[0], np.cumsum(np.bincount(ski, minlength=n_iso))])
        self.n_active = np.diff(self.sum_off)

        # --- each token's slot: which of its isolate's active loci it is in ----
        sl = store.sum_locus[self.sum_rows]
        tl = T["locus"][self.tok_rows]
        # the summary lists each isolate's active loci in ascending locus order,
        # and the tokens are sorted the same way, so a token's locus slot is the
        # run index of its locus within the isolate
        lslot = _run_index_of_locus(tl, tki)
        self.tok_lslot = lslot
        self._check(sl, tl, tki, lslot)

        # --- the expanded feature matrix, built once --------------------------
        feat, coord = self._expand(self.tok_rows)
        self.feat = torch.as_tensor(feat, device=device)
        self.coord = torch.as_tensor(coord, device=device)

        # --- the [NULL] stats, per active locus -------------------------------
        lens = self.locus_len[sl]
        nn = store.sum_n[self.sum_rows].astype(np.float32)
        st = np.stack([np.log1p(nn), nn / lens,
                       store.sum_frame[self.sum_rows] / 3.0,
                       store.sum_oof[self.sum_rows]], 1).astype(np.float32)
        self.sum_stats = torch.as_tensor(st, device=device)
        self.sum_lid = torch.as_tensor(remap[sl].astype(np.int64), device=device)

    def _check(self, sl, tl, tki, lslot):
        """A token's locus slot must point at the same locus the summary lists."""
        if not len(tl):
            return
        n = min(len(tl), 100_000)
        want = sl[self.sum_off[tki[:n]] + lslot[:n]]
        if not np.array_equal(want, tl[:n]):
            bad = int(np.flatnonzero(want != tl[:n])[0])
            raise AssertionError(
                f"token/summary mismatch at {bad}: token locus {tl[bad]} but summary slot "
                f"{lslot[bad]} of isolate {tki[bad]} is {want[bad]}")

    def _expand(self, rows):
        T = self.store.tok
        n, C = len(rows), self.c_tok
        feat = np.zeros((n, C), np.float16)
        prop = residue_property_table()
        a, _ = SLOTS["base"]
        feat[np.arange(n), a + T["base"][rows].astype(np.int64)] = 1.0
        res = T["residue"][rows].astype(np.int64)
        hr = res >= 0
        a, _ = SLOTS["residue"]
        feat[np.flatnonzero(hr), a + res[hr]] = 1.0
        a, _ = SLOTS["bio"]
        feat[hr, a:a + 3] = prop[res[hr]]
        rres = T["ref_residue"][rows].astype(np.int64)
        hrr = hr & (rres >= 0)
        a, _ = SLOTS["d_bio"]
        feat[hrr, a:a + 3] = prop[res[hrr]] - prop[rres[hrr]]
        cons = T["consequence"][rows].astype(np.int64)
        hc = cons >= 0
        a, _ = SLOTS["consequence"]
        feat[np.flatnonzero(hc), a + cons[hc]] = 1.0
        a, _ = SLOTS["truncation"]
        feat[:, a] = T["truncation"][rows]
        a, _ = SLOTS["region"]
        feat[np.arange(n), a + T["region"][rows].astype(np.int64)] = 1.0
        a, _ = SLOTS["upstream"]
        for j, k in enumerate(("up_plus", "up_minus")):
            d = T[k][rows].astype(np.float32)
            feat[:, a + j] = np.where(d < 0, UPSTREAM_MISSING, np.exp(-np.abs(d) / UPSTREAM_LENGTH))
        a, _ = SLOTS["span"]
        feat[:, a] = np.log1p(T["span"][rows].astype(np.float32))
        ph = T["phase"][rows].astype(np.int64)
        hp = ph >= 0
        a, _ = SLOTS["phase"]
        feat[np.flatnonzero(hp), a + ph[hp]] = 1.0
        a, _ = SLOTS["flags"]
        fl = T["flags"][rows].astype(np.int64)
        for j in range(3):
            feat[:, a + j] = (fl >> j) & 1
        coord = (T["pos"][rows] - self.locus_start[T["locus"][rows]]).astype(np.float32)
        return feat, coord

    def build(self, rows):
        """rows: store row indices -> a PACKED batch.

        Nothing is padded to (B, n_loci, max_tokens): the median locus carries
        one token and the busiest carries ~90, so that tensor would be ~80x the
        real data. Instead every (isolate, active locus) pair in the batch is one
        row of a flat pair list, and the tokens are a flat list pointing into it.
        The model buckets pairs by token count, so the within-locus encoder pads
        each bucket only to its own width. Only the across-loci stage uses a
        (B, Lmax, d) tensor, which is small.

            tok_*   (N,)    one row per token, in pair order
            pair_*  (P,)    one row per (isolate, active locus)
            Lmax            slots per isolate, slot 0 = the reference token
        """
        rows = np.asarray(rows, np.int64)
        B = len(rows)
        dev = self.device
        ss, se = self.sum_off[rows], self.sum_off[rows + 1]
        sc = se - ss
        P = int(sc.sum())
        Lmax = (int(sc.max()) if B else 0) + 1           # +1 for the reference slot
        if P:
            sgi = np.repeat(ss, sc) + (np.arange(P) - np.repeat(
                np.concatenate([[0], np.cumsum(sc)])[:-1], sc))
            pair_bi = np.repeat(np.arange(B), sc)
            pair_slot = _run_index(pair_bi) + 1
        else:
            sgi = pair_bi = pair_slot = np.zeros(0, np.int64)

        ts, te = self.tok_off[rows], self.tok_off[rows + 1]
        tc = te - ts
        N = int(tc.sum())
        if N:
            gi = np.repeat(ts, tc) + (np.arange(N) - np.repeat(
                np.concatenate([[0], np.cumsum(tc)])[:-1], tc))
            tok_bi = np.repeat(np.arange(B), tc)
            # pair index = where this isolate's pairs start + the token's locus slot
            pair_start = np.concatenate([[0], np.cumsum(sc)])[:-1]
            tok_pair = pair_start[tok_bi] + self.tok_lslot[gi]
        else:
            gi = tok_bi = tok_pair = np.zeros(0, np.int64)

        t = lambda a, dt=torch.long: torch.as_tensor(np.asarray(a), device=dev, dtype=dt)  # noqa: E731
        t_gi = t(gi)
        t_sgi = t(sgi)
        return {
            "B": B, "Lmax": Lmax, "P": P,
            "tok_feat": self.feat[t_gi],
            "tok_coord": self.coord[t_gi],
            "tok_pair": t(tok_pair),
            "pair_bi": t(pair_bi),
            "pair_slot": t(pair_slot),
            "pair_lid": self.sum_lid[t_sgi],
            "pair_stats": self.sum_stats[t_sgi],
            # counted from the tokens actually in this batch, so the locus
            # filter cannot leave it stale
            "pair_n": t(np.bincount(tok_pair, minlength=P) if P else np.zeros(0)),
        }


def _run_index_of_locus(tl, tki):
    """Each token's index among its isolate's distinct loci (both sorted)."""
    if not len(tl):
        return np.zeros(0, np.int64)
    key = tl.astype(np.int64) + (tki.astype(np.int64) << 32)
    new = np.empty(len(key), bool)
    new[0] = True
    new[1:] = key[1:] != key[:-1]
    # restart the count at each new isolate
    iso_new = np.empty(len(key), bool)
    iso_new[0] = True
    iso_new[1:] = tki[1:] != tki[:-1]
    idx = np.cumsum(new) - 1
    base = np.maximum.accumulate(np.where(iso_new, idx, 0))
    return idx - base


def length_grouped_batches(n_active, rows, batch_size, rng, bucket=8, locus_budget=None):
    """Batches of `rows` holding isolates of similar active-locus count.

    Isolates differ enormously in how much of the genome they change: in this
    cohort the mean is ~707 active loci and the maximum 2,466. The across-loci
    attention is quadratic in the batch's widest isolate, so a fixed batch size
    would make the memory swing by ~12x between batches and run out on the worst
    one. `locus_budget` caps `batch x Lmax` instead, so a batch of unusually
    broad isolates simply holds fewer of them.
    """
    order = rows[np.argsort(n_active[rows], kind="stable")]
    big = max(batch_size * bucket, 1)
    chunks = []
    for s in range(0, len(order), big):
        c = order[s:s + big]
        c = c[rng.permutation(len(c))]
        bs = batch_size
        if locus_budget:
            widest = int(n_active[c].max()) + 1
            bs = int(np.clip(locus_budget // max(widest, 1), 1, batch_size))
        chunks.extend(c[i:i + bs] for i in range(0, len(c), bs))
    rng.shuffle(chunks)
    return chunks


def budget_batches(n_active, rows, batch_size, locus_budget=None):
    """Evaluation batches: sorted by width, so padding and memory stay bounded."""
    order = rows[np.argsort(n_active[rows], kind="stable")]
    out, i = [], 0
    while i < len(order):
        bs = batch_size
        if locus_budget:
            widest = int(n_active[order[i:i + batch_size]].max()) + 1
            bs = int(np.clip(locus_budget // max(widest, 1), 1, batch_size))
        out.append(order[i:i + bs])
        i += bs
    return out


#: stamped into every run JSON so a file says which convention it was written
#: under: GenomeFusion encoded R=1 / S=0 before 2026-11-22, and a file without
#: this key predates the change and is the complement of one with it
LABEL_CONVENTION = "R=0/S=1"
#: what GenomeFusion wrote before 2026-11-22
LEGACY_LABEL_CONVENTION = "R=1/S=0"


def predictions_convention(pred_csv):
    """Which label convention a GenomeFusion prediction CSV was written under.

    The run JSON beside it carries `label_convention` since 2026-11-22. A file
    without that key predates the change, so its `y` and its `P_S` are both the
    complement of what they are called.
    """
    from pathlib import Path as _P
    f = _P(pred_csv)
    stem = f.name[:-len("_test_predictions.csv")] if \
        f.name.endswith("_test_predictions.csv") else f.stem
    try:
        return json.loads((f.parent / f"{stem}.json").read_text()).get(
            "label_convention", LEGACY_LABEL_CONVENTION)
    except (OSError, json.JSONDecodeError):
        return LEGACY_LABEL_CONVENTION


def to_repo_convention(df, drugs, convention):
    """A prediction frame on the repo's R=0 / S=1, flipping a legacy one.

    Both columns move together: `y` 0<->1 (-1 stays missing) and `P_S` to
    1 - `P_S`, which is what makes AUC identical either way and every
    threshold-based metric differ.
    """
    if convention == LABEL_CONVENTION:
        return df
    df = df.copy()
    for d in drugs:
        if f"y_{d}" in df.columns:
            y = df[f"y_{d}"].to_numpy()
            df[f"y_{d}"] = np.where(y < 0, -1, 1 - y)
        if f"P_S_{d}" in df.columns:
            df[f"P_S_{d}"] = 1.0 - df[f"P_S_{d}"].to_numpy(float)
    return df


class Labels:
    def __init__(self, store, drugs, pheno_csv):
        df = pd.read_csv(pheno_csv, dtype={"New_ID": str}, low_memory=False)
        df = df.drop_duplicates("New_ID").set_index("New_ID")
        Y = np.full((len(store), len(drugs)), -1, np.int8)
        for j, d in enumerate(drugs):
            if d not in df.columns:
                raise KeyError(f"{d} not a column of {pheno_csv}")
            col = df[d].reindex(store.ids)
            v = col.astype("string").str.strip().str.upper()
            # the repo convention (modalities.sequences.numeric_labels, which
            # matches BIG-TB): R=0, S=1, -1 missing, so a sigmoid is P(susceptible)
            # and the shared `_metrics` reads it correctly. GenomeFusion encoded
            # R=1 until 2026-11-22; prediction CSVs written before that are the
            # complement of these, on both `y` and `P_S` (see LABEL_CONVENTION).
            # a missing label is NA, not False, so fill before indexing
            Y[(v == "R").fillna(False).to_numpy(dtype=bool), j] = 0
            Y[(v == "S").fillna(False).to_numpy(dtype=bool), j] = 1
        self.Y = Y
        self.drugs = list(drugs)


def split_rows(store, split_file):
    """(train rows, test rows, [(train, val)] per fold) for a lineage split file."""
    sp = pd.read_csv(split_file, dtype={"New_ID": str}).drop_duplicates("New_ID")
    sp = sp[sp["New_ID"].isin(store.index)]
    rows = np.asarray([store.index[i] for i in sp["New_ID"]], np.int64)
    role, fold = sp["role"].values, sp["fold"].values
    train, test = rows[role == "train"], rows[role == "test"]
    tf = fold[role == "train"]
    folds = [(train[tf != k], train[tf == k]) for k in sorted(set(tf))]
    return train, test, folds
