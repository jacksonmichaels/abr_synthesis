"""Where DrugFusion's parameters are, for the canonical model and every arm here.

    python -m experiments.capacity.param_table          # CPU, seconds, no data

Builds each model from the canonical checkpoint's own config (so the locus list,
the kept-column counts and the drug representation are the trained ones) with
one capacity knob changed, and counts trainable parameters per module group. No
token store is read and nothing is trained.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.capacity.readout import ARMS                              # noqa: E402
from models.drugfusion import representations as reps                      # noqa: E402
from models.drugfusion.network import DF_DEFAULTS, DrugFusionNet           # noqa: E402
from models.locusfusion.network import LF_DEFAULTS                         # noqa: E402

CKPT = ROOT / "outputs" / "model_weights_df" / "df_Z_LEAN_L2" / "MULTIDRUG" / "best.pt"

#: module group -> state-dict prefixes, in forward order
GROUPS = {
    "token input (tok/pos/null proj, locus + null emb, norm)":
        ("geno.tok_proj", "geno.pos_proj", "geno.null_proj", "geno.locus_emb",
         "geno.null_emb", "geno.tok_norm", "geno.film_s", "geno.summ_norm"),
    "stage 1: per-locus encoder": ("geno.encoders",),
    "drug tower": ("drug_tower",),
    "drug -> FiLM (film) and query (q_proj)": ("film", "q_proj"),
    "stage 2: across-locus encoder": ("geno.fusion",),
    "readout: pooling attention + norm": ("geno.pool_attn", "geno.norm", "geno.drug_queries"),
    "head: fc1 + fc_out": ("geno.fc1", "geno.fc_out"),
}


def build(overrides=None):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    drugs = list(cfg["drugs"])
    feats = reps.build(cfg["drug_repr"]["repr"], drugs, fit_drugs=drugs, shuffle_seed=None)
    cap = {k: cfg[k] for k in {**LF_DEFAULTS, **DF_DEFAULTS} if k in cfg}
    cap.update(overrides or {})
    return DrugFusionNet(cfg["loci"], np.asarray(ck["kept"]), drugs, feats, arm=cfg["arm"],
                         prox=None, dist_drugs=(), max_variants=cfg["max_variants"], **cap)


def grouped(net):
    out, seen = {g: 0 for g in GROUPS}, 0
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        for g, prefixes in GROUPS.items():
            if name.startswith(prefixes):
                out[g] += p.numel()
                seen += p.numel()
                break
        else:
            out.setdefault("other: " + name, p.numel())
            seen += p.numel()
    out["TOTAL"] = seen
    return out


def table():
    import pandas as pd
    cols = {"lean": grouped(build())}
    for name, (_, _, overrides) in ARMS.items():
        cols[name] = grouped(build(overrides))
    return pd.DataFrame(cols).fillna(0).astype(int)


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    t = table()
    print(t.to_string(formatters={c: "{:,}".format for c in t.columns}))
    print("\nratio to lean:",
          {c: round(t.loc["TOTAL", c] / t.loc["TOTAL", "lean"], 2) for c in t.columns})
