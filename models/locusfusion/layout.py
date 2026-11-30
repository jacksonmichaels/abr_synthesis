"""
The LocusFusion token: one changed base pair, every channel a named quantity.

Fixed layout, the same for every run. The binding-site distance channels are
not in this table: there is one per drug the model reads distances for (one for
a single-drug model, eleven for the multi-drug model), appended after C_BASE by
the model at batch time from each token's `site_pos` (see models/locusfusion/network.py).

    channel   width  what
    dna         6    A C T G - N    the isolate's base, at a gene-record column
    regulatory  6    A C T G - N    the isolate's base, at a promoter column
    bio         3    MW / pI / hydrophobicity (z-scored) of the residue the
                     isolate's codon now reads; 0 for STOP, a deleted codon and
                     an unreadable one
    d_bio       3    bio minus H37Rv's residue at that codon
    consequence 4    synonymous / missense / nonsense / other; all zero for a
                     non-coding token (promoter, flank, rRNA)
    phase       3    position within the codon (0/1/2); zero off a codon
    is_null     1    the per-locus [NULL] summary token
    residue    23    one-hot of the residue the codon now reads: 20 residues,
                     STOP, deleted codon, unreadable (tokenizer.RESIDUES order)
    ---------------
    C_BASE     49    + n_dist distance channels: exp(-d / 10 A), -1 = no distance
"""
NT_SYMBOLS = ("A", "C", "T", "G", "-", "N")          # modalities.sequences order + N
CONSEQUENCES = ("synonymous", "missense", "nonsense", "other")
PROPERTY_NAMES = ("molecular_weight", "isoelectric_point", "hydrophobicity")
RESIDUE_SYMBOLS = tuple("ACDEFGHIKLMNPQRSTVWY*-X")   # 20 + STOP + deleted + unreadable

SLOTS = {
    "dna": (0, 6),
    "regulatory": (6, 12),
    "bio": (12, 15),
    "d_bio": (15, 18),
    "consequence": (18, 22),
    "phase": (22, 25),
    "is_null": (25, 26),
    "residue": (26, 49),
}
C_BASE = 49
SYN, MISSENSE, NONSENSE, OTHER = range(4)        # index within the consequence slot

#: The modality ablation (`train.py --drop-modality`): which channel groups each
#: droppable modality owns. `dna` (the record base, plus the structural
#: `is_null` flag) is the floor and cannot be dropped. `regulatory` also removes
#: the promoter TOKENS at the tokenizer (`load_or_build(regulatory=[])`), not
#: just their channels. `distance` owns no slot: it is the per-drug proximity
#: block appended by the network, removed by building it with no `dist_drugs`.
MODALITY_SLOTS = {
    "regulatory": ("regulatory",),
    "protein": ("consequence", "phase", "residue"),
    "biophysical": ("bio", "d_bio"),
    "distance": (),
}


def dropped_slots(drop_modality=()):
    """The SLOTS a `--drop-modality` list removes from the token, in layout order."""
    bad = [m for m in drop_modality if m not in MODALITY_SLOTS]
    if bad:
        raise ValueError(f"unknown modality {bad}; droppable: {list(MODALITY_SLOTS)}")
    gone = {s for m in drop_modality for s in MODALITY_SLOTS[m]}
    return tuple(s for s in SLOTS if s in gone)


def kept_channels(drop_slots=()):
    """Indices into the C_BASE-wide cached token of the channels left after
    removing the `drop_slots` groups, in layout order."""
    return [i for s, (a, b) in SLOTS.items() if s not in drop_slots for i in range(a, b)]


# binding-site distance -> channel value
DIST_LENGTH = 10.0      # A; proximity = exp(-d / DIST_LENGTH)
DIST_MISSING = -1.0     # no distance: promoter, no site on this locus for this drug, ...


def channel_names(dist_drugs=(), prox_mode="per_drug", drop_slots=()):
    """Every channel's name, in order, for a model reading `dist_drugs`.

    `prox_mode="single"` replaces the per-drug block with two channels: the
    distance for whichever drug is being scored, and a flag saying whether we
    have one. The names then no longer mention any drug, which is the point --
    a genotype token that names the training drugs cannot be handed an unseen
    drug.
    """
    names = [f"dna:{s}" for s in NT_SYMBOLS] + [f"regulatory:{s}" for s in NT_SYMBOLS]
    names += [f"bio:{p}" for p in PROPERTY_NAMES] + [f"d_bio:{p}" for p in PROPERTY_NAMES]
    names += [f"consequence:{c}" for c in CONSEQUENCES]
    names += [f"phase:{i}" for i in range(3)] + ["is_null"]
    names += [f"residue:{r}" for r in RESIDUE_SYMBOLS]
    if drop_slots:                       # the modality ablation: a narrower token
        names = [names[i] for i in kept_channels(drop_slots)]
    c_base = len(names)
    if prox_mode == "single":
        names += ["site_proximity", "site_proximity_known"]
        assert len(names) == c_base + 2
    else:
        names += [f"site_proximity:{d}" for d in dist_drugs]
        assert len(names) == c_base + len(dist_drugs)
    return names


def describe_input(net):
    """What a built LocusFusionNet's genotype token actually holds, for the
    result JSON: read off the model, never recomputed from the command line.
    (A runner that wrote `C_BASE + len(drugs)` by hand recorded width 60 and
    eleven distance channels for `--no-distance` runs that had neither.)

    Returns the `token_width`, `channels` and `distance` entries. A model with
    no distance channels reports `distance["drugs"] == []`.
    """
    names = channel_names(net.dist_drugs, net.prox_mode, getattr(net, "drop_slots", ()))
    width = int(net.tok_proj.in_features)
    assert len(names) == width, f"{len(names)} channel names for a width-{width} token"
    return {"token_width": width, "channels": names,
            "distance": {"drugs": list(net.dist_drugs), "prox_mode": net.prox_mode,
                         "length_A": DIST_LENGTH, "missing": DIST_MISSING}}
