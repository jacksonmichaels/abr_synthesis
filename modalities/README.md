# Modality notebooks

One notebook per input modality, in that modality's folder (`modalities/<modality>/`). Each answers the
same four questions in the same order, so they can be read side by side.

| section | content |
|---|---|
| 1. What it is | the modality in a paragraph: what one value means |
| 2. Provenance | the source file or computation, with the command that produced it, and what it is NOT |
| 3. Representation | a real slice loaded live: array shape, dtype, bytes, and a figure of the literal array |
| 4. Characteristics | size, coverage, sparsity, distribution — whatever is load-bearing for that modality |
| 5. Caveats | consolidated at the end, per the house style |

## The set

**In the models today**

| notebook | modality | representation |
|---|---|---|
| `dna.ipynb` | DNA sequence | one-hot nucleotide, 5 channels (A,C,T,G,-), one block per locus |
| `protein.ipynb` | translated protein | one-hot residue, one block per locus |
| `regulatory.ipynb` | promoter windows | one-hot nucleotide over WHO Table-22 windows, start-codon anchored |
| `biophysical.ipynb` | residue properties | MW / pI / hydrophobicity, and the delta from H37Rv |
| `structure_distance.ipynb` | 3D and binding-site distance | AlphaFold Ca distances; per-token proximity exp(-d/10 A) to a drug's site |
| `drug.ipynb` | drug characteristics | the 64-dim drug vector (class, targets, activator, prodrug, binding sites, pathway, chemistry) |

**Not in any model yet**

| notebook | modality | status |
|---|---|---|
| `gene_interaction.ipynb` | Kresse GI scores | the notebook reads a bounded sample; the full `parse_gi.py` batch job has since run and `load.py` feeds the model-ready matrix, so the notebook under-states what is available |
| `pathway.ipynb` | Mycobrowser functional category | data in repo, not wired into a model |
| `phylogenetics.ipynb` | lineage calls | used only to build splits, never as a feature |

All nine are written and executed. `drug.ipynb` is the only copy of the drug
notebook; the duplicate under `models/drugfusion/` has been removed.

## Rules these notebooks follow

- **Load a real slice, not a mock.** Every representation figure comes from the
  actual loader on actual data, so the shapes are the shapes.
- **Stay inside the session.** This session is a 16 GB job and the multi-drug
  loader peaks near 14 GB, so notebooks load one locus or one drug, never the
  full cohort across all modalities. Anything heavier is a batch job.
- **Say what the data is not.** Each provenance section names the thing it is
  most likely to be mistaken for.
- Figure titles name the subject, never the finding. Colours come from
  `common/paper_style.py`.
