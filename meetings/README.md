# meetings/

One folder per meeting read-out: `meetings/<date>/`, holding a notebook and the
figures it draws. A meeting folder owns **no runs** — that is what
`experiments/<name>/` is for. It reads results that already exist and arranges
them into an argument, so it can be regenerated at any time and thrown away
afterwards.

Where a section repeats a comparison that an existing notebook already makes,
the generator imports that notebook's code block rather than re-deriving it, so
a number cannot drift between the two.

```
meetings/<date>/
    README.md         what the meeting is about
    make_notebook.py  writes the notebook
    meeting.ipynb     the read-out
    figures/          what the notebook saves
```

| folder | subject |
|---|---|
| `2026-11-20/` | DrugFusion baselines, the held-out-drug runs, and why the canonical model is still 19 loci rather than the whole genome |
