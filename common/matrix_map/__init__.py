"""Matrix maps: a model's forward pass drawn as its real matrices.

    capture   Capture (hooks), Audit (assert + record), memmap_npz, npz_row
    canvas    Canvas (a poster in inches), Theme, heat, lim, annotate, ...
    flow      Map / Lane: place panels by what follows what
    poster    save_poster, crops, check_conventions, apply_style
    render    python -m common.matrix_map.render <module>   (figure + crops)
    demo      a complete toy map; copy it to start a new model's

README.md in this folder is the procedure.
"""
from .canvas import (NEUTRAL, Canvas, Theme, annotate, diverging, heat, lim,
                     outline, separators, sequential)
from .capture import Audit, Capture, dense, memmap_npz, npz_row, to_np
from .flow import Lane, Map
from .poster import SAVED, apply_style, check_conventions, crops, save_poster

__all__ = ["NEUTRAL", "Canvas", "Theme", "annotate", "diverging", "heat", "lim",
           "outline", "separators", "sequential", "Audit", "Capture", "dense",
           "memmap_npz", "npz_row", "to_np", "Lane", "Map", "SAVED",
           "apply_style", "check_conventions", "crops", "save_poster"]
