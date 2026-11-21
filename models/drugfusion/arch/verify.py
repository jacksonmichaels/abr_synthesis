"""Check the executed `architecture.ipynb` contains what it is supposed to contain.

    python -m models.drugfusion.arch.verify

Exit status is the number of problems found. The checks exist because every
previous failure of this notebook passed a weaker one:

  * a cell that raises                      -- the obvious check
  * a cell that calls `plt.show()` and embeds no image -- how the notebook
    silently lost all 11 figures when a module called `matplotlib.use("Agg")`
    at import, and how it lost one more when a rewrite dropped the `draw()` call
  * a `[FAILED]` line in a cell's stdout    -- `show()` reports a broken figure
    without raising, so the notebook executes clean while a figure is missing
  * a figure cell whose stem has no `.png` and `.pdf` on disk
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "models" / "drugfusion" / "architecture.ipynb"
FIGDIR = ROOT / "outputs" / "results" / "figures" / "drugfusion"


def main():
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    problems, shown, images = [], 0, 0

    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        outs = c.get("outputs", [])
        n_img = sum(1 for o in outs if "image/png" in o.get("data", {}))
        images += n_img
        text = "".join("".join(o.get("text", [])) for o in outs
                       if o.get("output_type") == "stream")
        text += "".join("".join(o.get("data", {}).get("text/plain", []))
                        for o in outs if o.get("output_type") == "execute_result")

        if any(o.get("output_type") == "error" for o in outs):
            err = next(o for o in outs if o.get("output_type") == "error")
            problems.append(f"cell {i}: raised {err.get('ename')}: {err.get('evalue')}")
        if c.get("execution_count") is None:
            problems.append(f"cell {i}: never executed")
        if "[FAILED]" in text:
            for line in text.splitlines():
                if "[FAILED]" in line:
                    problems.append(f"cell {i}: {line.strip()}")
        if src.startswith("show("):
            shown += 1
            stem = src.split('"')[1]
            if n_img == 0:
                problems.append(f"cell {i}: show({stem}) embedded no figure")
            for ext in ("png", "pdf"):
                if not (FIGDIR / f"{stem}.{ext}").exists():
                    problems.append(f"cell {i}: {stem}.{ext} not on disk")

    print(f"{NB.relative_to(ROOT)}: {len(cells)} cells, {shown} figure cells, "
          f"{images} embedded images")
    if shown and images < shown:
        problems.append(f"{shown} figure cells but only {images} embedded images")
    for p in problems:
        print(f"  [FAILED] {p}")
    print("verify: clean" if not problems else f"verify: {len(problems)} problem(s)")
    return len(problems)


if __name__ == "__main__":
    sys.exit(min(main(), 125))
