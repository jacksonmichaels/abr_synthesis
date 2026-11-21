"""Gate the stacked-CNN fan-out: did the canary really produce a usable cell?

    python -m models.drugfusion.auto.verify_cnn <run> <drug>

Prints one VERDICT line and exits 0 only if every check passes, so a shell can
gate on it. Checks, in order:

  1. the canary's JSON exists and parses
  2. its CV and TEST AUCs are finite
  3. its per-fold `val_ids_sha1` equal the LocusFusion specialist's for the same
     drug -- the repo's rule for whether two results may be paired at all

(3) is the one that matters: identical fold hashes mean the CNN scored the same
isolates in the same folds as every other family, so its bars sit beside theirs
honestly. A mismatch means the fan-out would produce 10 unpairable cells.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "outputs" / "results"


def load(model, run, tag):
    p = RESULTS / model / run / f"{tag}.json"
    if not p.exists():
        return None, f"missing {p}"
    try:
        return json.loads(p.read_text()), None
    except json.JSONDecodeError as e:
        return None, f"unparseable {p}: {e}"


def hashes(r):
    return [f.get("val_ids_sha1") for f in (r or {}).get("cv_folds", [])]


def main(run, drug):
    fails = []

    # the CNN tag is the modality set joined by "+": find whichever landed
    d = RESULTS / "stacked_cnn" / run
    cands = sorted(d.glob(f"{drug}__*.json")) if d.exists() else []
    if not cands:
        print(f"VERDICT FAIL  no {drug}__*.json in {d}")
        return 1
    tag = cands[0].stem
    cnn, err = load("stacked_cnn", run, tag)
    if err:
        print(f"VERDICT FAIL  {err}")
        return 1
    print(f"canary file      {cands[0].name}")
    print(f"modalities       {cnn.get('modalities')}")
    print(f"n_params         {cnn.get('n_params')}")

    cv = cnn.get("cv_auc_mean")
    test = (cnn.get("test") or {}).get("auc", cnn.get("test_macro_auc"))
    print(f"CV   {cv}")
    print(f"TEST {test}")
    for name, v in (("cv_auc_mean", cv), ("test auc", test)):
        if v is None or not (isinstance(v, (int, float)) and v == v):
            fails.append(f"{name} is not a finite number ({v!r})")

    # fold pairing against the LocusFusion specialist for the same drug
    lf, err = load("locusfusion", "v5_fixed_match_L2", drug)
    if err:
        fails.append(f"cannot read the LF specialist to compare folds: {err}")
    else:
        hc, hl = hashes(cnn), hashes(lf)
        print(f"CNN fold hashes  {hc}")
        print(f"LF  fold hashes  {hl}")
        if not hc:
            fails.append("the CNN wrote no val_ids_sha1 -- cannot verify pairing")
        elif hc != hl:
            same = sum(1 for a, b in zip(hc, hl) if a == b)
            fails.append(f"fold hashes differ from the LF specialist "
                         f"({same}/{max(len(hc), len(hl))} equal)")

    if fails:
        for f in fails:
            print(f"  FAIL: {f}")
        print("VERDICT FAIL  do not fan out")
        return 1
    print("VERDICT PASS  folds pair with LocusFusion; safe to fan out")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
