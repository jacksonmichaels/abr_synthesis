"""Render a map module, then cut the review crops.

    sbatch --job-name=map_<model> --mem=16G -t 00:30:00 job.sbatch \
        python -m common.matrix_map.render models.<model>.arch.fig_map

Imports the module, calls its `main()` (which must save through
`save_poster`), then writes `whole.png` and full-resolution tiles of every
region to `<figure dir>/<stem>_crops/` (or `--crops DIR`). Those tiles are what
to look at before the map is handed over. Options this script does not know
are passed on to the module's own `main()`.

A job, not the login node, for any real model: the module loads a checkpoint
and a sample, and a poster-sized savefig takes a minute or two.
"""
import argparse
import importlib
import sys
from pathlib import Path

from . import poster


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("module", help="dotted module with a main(), e.g. "
                                   "models.drugfusion.arch.fig_map")
    ap.add_argument("--crops", default=None,
                    help="directory for the review images "
                         "(default: <figure dir>/<stem>_crops)")
    ap.add_argument("--tile-px", type=int, default=2200)
    ap.add_argument("--no-crops", action="store_true")
    a, rest = ap.parse_known_args(argv)

    before = len(poster.SAVED)
    sys.argv = [a.module, *rest]             # unknown options go to the module
    importlib.import_module(a.module).main()
    saved = poster.SAVED[before:]
    if not saved:
        raise SystemExit(f"[FAILED] {a.module}.main() saved nothing through "
                         f"common.matrix_map.save_poster")
    if a.no_crops:
        return
    for rec in saved:
        out = Path(a.crops) if a.crops else rec["png"].parent / f"{rec['stem']}_crops"
        poster.crops(rec["png"], out, regions=rec["regions"], dpi=rec["dpi"],
                     tile_px=a.tile_px)


if __name__ == "__main__":
    main()
