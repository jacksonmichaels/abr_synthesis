"""Parse the Kresse Mtb genetic-interaction table into arrays we can load.

Source: Nature supplementary table 3, "Gene interaction scores and size-corrected
ipTMs for all pairs of genes targeted in M. tuberculosis"
(`41586_2026_11212_MOESM5_ESM.xlsx`, sheet `Mtb GIs and ipTMs`).

Why this is a script and not a notebook cell: the sheet is ~445 MB of
uncompressed XML (290,703 data rows x 42 columns). It streams here with
`iterparse` and never materialises the tree, but it is still a minute of
single-core XML parsing and a few hundred MB, so it runs under SLURM, not on a
login node. Measured on bounded runs: ~0.1 ms and ~0.76 kB of resident memory
per row, on top of ~2 s and ~120 MB of fixed cost.

    sbatch -c 1 --mem=4G -t 00:20:00 job.sbatch python -m modalities.gene_interaction.parse_gi

Writes, under --out (default paths.GI_PARSED, outputs/gene_interaction/parsed/):
  gi_pairs.npz   every pair, as parallel arrays + the gene index
  gi_loci.npz    dense (n_loci, n_loci) slices for the 19 curated loci
  summary.json   coverage counts, and which loci are missing

Join key: the table's `orf1`/`orf2` are locus tags in RVBD form (RVBD0001).
They are mapped to H37Rv tags (Rv0001) and matched to gene names through
Mycobrowser's Locus/Name columns. Gene NAMES in the table itself are never used
as the join key -- 223 of the 761 mapped genes carry a name that disagrees with
Mycobrowser, and joining on names would lose gid (the table calls Rv3919c
"gidB"), i.e. 14 of the 19 curated loci instead of 15.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from common import paths  # noqa: E402
from modalities.loader import LOCI_19  # noqa: E402

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SHEET = "xl/worksheets/sheet2.xml"

#: columns we keep, by header name -> output array name
WANT = {
    "orf1": "orf1", "orf2": "orf2", "name1": "name1", "name2": "name2",
    "self": "self", "possible_polar": "possible_polar",
    "gi_score_experiment1": "gi1", "gi_score_experiment2": "gi2",
    "prob_gi_experiment1": "p1", "prob_gi_experiment2": "p2",
    "joint_prob_negative": "joint_neg", "joint_prob_positive": "joint_pos",
    "joint_prob_discordant": "joint_disc", "joint_call": "joint_call",
    "gi_call_experiment1": "call1", "gi_call_experiment2": "call2",
    "sc_iptm_local": "iptm", "ppi_confidence_local": "ppi",
}
#: kept as text, by HEADER name. ppi_confidence_local is categorical
#: ("none"/"low"/"med"/"high"/"NA", thresholds on sc_iptm per the Legend sheet),
#: and the two gi_call_* columns are the same vocabulary -- none are numbers.
STR_COLS = {"orf1", "orf2", "name1", "name2", "joint_call",
            "gi_call_experiment1", "gi_call_experiment2",
            "ppi_confidence_local"}
#: parsed with flag(); everything in WANT that is neither text nor a flag is numeric.
FLAG_COLS = {"self", "possible_polar"}
NUM_NAMES = tuple(name for src, name in WANT.items()
                  if src not in STR_COLS and src not in FLAG_COLS)


def rvbd_to_rv(tag):
    """RVBD0001 -> Rv0001, RVBD2535C -> Rv2535c. Returns None if not RVBD form."""
    t = (tag or "").strip()
    if not t.upper().startswith("RVBD"):
        return None
    rest = t[4:]
    if not rest:
        return None
    return "Rv" + (rest[:-1] + rest[-1].lower() if rest[-1].isalpha() else rest)


def shared_strings(z):
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, el in iterparse(f):
            if el.tag == NS + "si":
                out.append("".join(t.text or "" for t in el.iter(NS + "t")))
                el.clear()
    return out


def rows(z, ss):
    """Yield each sheet row as a list of cell strings, positioned by column."""
    with z.open(SHEET) as f:
        for _, el in iterparse(f):
            if el.tag != NS + "row":
                continue
            vals = []
            for c in el.iter(NS + "c"):
                ref = c.get("r") or ""
                col = "".join(ch for ch in ref if ch.isalpha())
                i = 0
                for ch in col:                       # A->0, Z->25, AA->26
                    i = i * 26 + (ord(ch) - 64)
                i -= 1
                v = c.find(NS + "v")
                if v is None or v.text is None:
                    x = ""
                elif c.get("t") == "s":
                    x = ss[int(v.text)]
                else:
                    x = v.text
                while len(vals) <= i:
                    vals.append("")
                vals[i] = x
            yield vals
            el.clear()


def name_to_tag():
    """Mycobrowser gene name -> Rv tag, from the file already in the repo."""
    import csv
    path = Path(paths.GF_REFS) / "mycobrowser" / "H37Rv_r5.txt"
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n, locus = (r.get("Name") or "").strip(), (r.get("Locus") or "").strip()
            if n and locus:
                out.setdefault(n, locus)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", default=str(paths.GI_XLSX))
    ap.add_argument("--out", default=str(paths.GI_PARSED))
    ap.add_argument("--max-rows", type=int, default=None,
                    help="stop after N data rows (smoke test)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.xlsx)
    print(f"[gi] {args.xlsx}", flush=True)
    ss = shared_strings(z)
    print(f"[gi] {len(ss)} shared strings", flush=True)

    it = rows(z, ss)
    header = next(it)
    idx = {h: i for i, h in enumerate(header)}
    missing = [h for h in WANT if h not in idx]
    if missing:
        raise SystemExit(f"columns absent from the sheet: {missing}")
    cols = {src: idx[src] for src in WANT}

    acc = {name: [] for name in WANT.values()}
    n = 0
    for r in it:
        for src, name in WANT.items():
            i = cols[src]
            acc[name].append(r[i] if i < len(r) else "")
        n += 1
        if n % 500_000 == 0:
            print(f"[gi] {n:,} rows", flush=True)
        if args.max_rows and n >= args.max_rows:
            break
    print(f"[gi] {n:,} data rows", flush=True)

    def num(name):
        a = np.full(n, np.nan, np.float32)
        for i, v in enumerate(acc[name]):
            if v not in ("", "NA", "NaN", "None"):
                try:
                    a[i] = float(v)
                except ValueError:
                    pass
        return a

    def flag(name):
        return np.array([str(v).strip() in ("1", "TRUE", "True", "true")
                         for v in acc[name]], bool)

    tag1 = np.array([rvbd_to_rv(v) or "" for v in acc["orf1"]])
    tag2 = np.array([rvbd_to_rv(v) or "" for v in acc["orf2"]])
    unmapped = int((tag1 == "").sum() + (tag2 == "").sum())

    genes = sorted(set(tag1[tag1 != ""]) | set(tag2[tag2 != ""]))
    gi_of = {g: i for i, g in enumerate(genes)}
    i1 = np.array([gi_of.get(t, -1) for t in tag1], np.int32)
    i2 = np.array([gi_of.get(t, -1) for t in tag2], np.int32)

    payload = dict(genes=np.array(genes), i1=i1, i2=i2,
                   self=flag("self"), possible_polar=flag("possible_polar"),
                   joint_call=np.array(acc["joint_call"]),
                   call1=np.array(acc["call1"]), call2=np.array(acc["call2"]),
                   ppi=np.array(acc["ppi"]))
    for name in NUM_NAMES:
        payload[name] = num(name)
    np.savez_compressed(out / "gi_pairs.npz", **payload)
    print(f"[gi] wrote {out / 'gi_pairs.npz'} ({len(genes):,} genes)", flush=True)

    # ---- dense slice over the 19 curated loci --------------------------------
    n2t = name_to_tag()
    loci_tags = {g: n2t.get(g) for g in LOCI_19}
    have = [g for g in LOCI_19 if loci_tags[g] in gi_of]
    absent = [g for g in LOCI_19 if loci_tags[g] not in gi_of]
    L = len(LOCI_19)
    pos = {loci_tags[g]: k for k, g in enumerate(LOCI_19) if loci_tags[g]}

    dense = {k: np.full((L, L), np.nan, np.float32)
             for k in ("gi1", "gi2", "joint_neg", "joint_pos", "iptm")}
    pairs_in = 0
    for r in range(n):
        a, b = tag1[r], tag2[r]
        ka, kb = pos.get(a), pos.get(b)
        if ka is None or kb is None:
            continue
        pairs_in += 1
        for k in dense:
            v = payload[k][r]
            dense[k][ka, kb] = v
            dense[k][kb, ka] = v
    np.savez_compressed(out / "gi_loci.npz", loci=np.array(LOCI_19),
                        tags=np.array([loci_tags[g] or "" for g in LOCI_19]), **dense)

    summary = dict(
        rows=n, genes=len(genes), unmapped_tag_cells=unmapped,
        loci_19_present=have, loci_19_absent=absent,
        loci_19_pair_rows=pairs_in,
        called_joint=int(sum(1 for v in acc["joint_call"]
                             if v and v.strip().lower() not in ("none", "no-interaction", "na"))),
        joint_call_values=sorted({v.strip() for v in acc["joint_call"] if v.strip()})[:20],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[gi] {len(have)}/{L} curated loci present; absent: {absent}", flush=True)
    print(f"[gi] wrote {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
