# experiments/

One folder per self-contained investigation that is not part of the four-model
main line (stacked CNN, LocusFusion, GenomeFusion, LASSO) and not a sweep of an
existing model. Each folder owns its submission script, its results and its
notebook, so an experiment can be read, re-run or thrown away as one unit.

```
experiments/<name>/
    README.md       what the question is, and what was decided before running
    submit.sh       the jobs for this experiment (DRY=1 by default)
    results/<run>/  the JSON and test predictions, written by --out
    results.ipynb   reads results/, completion table first
```

Model *code* still lives in `models/<model>/` — an experiment folder holds the
question, the runs and the read-out, never the architecture. Weights stay in
`outputs/model_weights_*`, which is untracked; only the JSON and the test
predictions land here, and both are small.

| folder | question |
|---|---|
| `abstract_models/` | Can the drug change how genotype features are extracted, rather than how a fixed summary is read out? Three designs that share no architecture. |
| `drug_latent_read/` | Can DrugFusion drop the across-locus stage (arm A6: a few drug queries read the locus vectors directly) and keep performance, so the GenomeFusion tower becomes affordable per drug? |
| `drug_generalisation/` | Does a drug vector carry anything a NEW drug can be scored through, and can a training-time change make it carry more? Eight arms on 17 drugs (six never trained) plus a scoring-time probe of existing checkpoints. |
| `drug_arbitrary/` | Can binding-site distance alone be the whole drug representation — the one drug input that is content rather than identity? Three eleven-drug arms (distance only, its shuffled control, the drug-blind floor). The never-trained-drug gate is **undefined** for this representation and the README says why before any arm runs. |
| `confound_mask/` | How much of each model's score comes from another drug's resistance loci? GenomeFusion (19r, genome), LocusFusion and DrugFusion with those loci hidden per drug. |
| `confound_augment/` | The other three cells of that 2x2: hide a RANDOM SUBSET of a drug's confounding loci per training step and score with every locus present. Measurement against regularisation — the unmasked score must not fall. |
| `capacity/` | Is there a module of the lean DrugFusion model where more parameters (wider or deeper, no new input or module) buy AUC? Six single-knob arms against `df_Z_LEAN_L2`. |
| `lean_ablations/` | Which single changes to the canonical DrugFusion (`df_Z_LEAN_L2`) are free? Three families, each arm lean plus one thing: an explicit per-locus codebook with and without `locus_emb`, the lean stack below 615k parameters, and a locus-level genome position after the FiLM. |
| `insilico_who/` | Does LocusFusion generalise to catalogued resistance mutations it has never seen? Write one WHO-graded variant into susceptible TEST isolates, re-tokenise, score the same checkpoints again. Seven arms; nothing trains. |
| `regularisation/` | The lean DrugFusion model over-fits (validation AUC ends 0.013 below its peak). Does more dropout or weight decay raise the peak that early stopping selects? Seven arms against `df_Z_LEAN_L2`, existing flags only. |
