# DrugFusion: a single-probit, drug-conditioned resistance model

Design document. The model, the features and the training script are **built
and unit-tested**. The first jobs are running (two v5_fixed baselines and a
canary); apart from those, every number below is an expectation, not a result.

Companion notebooks, both rebuilt around the current design:
`modalities/drug/drug.ipynb` (the drug representation, its provenance and its
figures) and `models/drugfusion/architecture.ipynb` (the six joins, parameter
counts and a real forward-pass trace). `models/drugfusion/results.ipynb` reads
results as they land, completion table first.

## 1. What the model is

One model over **(isolate, drug) pairs**, emitting a single logit per pair:

```
P(resistant | isolate, drug) = sigmoid( f( genotype(isolate), u_drug ) )
```

The drug is described by features and enters as an *input*. It is not an output
column and not a learned-by-index query.

This is the change your note asks for, and it is the whole of the novelty. Today
both LocusFusion and GenomeFusion know a drug only as one row of
`drug_queries` — a free embedding indexed by drug id. The multi-drug arms emit 11
logits, so drugs are output columns. Making drugs rows instead buys three things:

1. **A drug absent from training can be scored**, because the model consumes a
   feature vector rather than an index. This is the only setting in which drug
   features can be shown to do real work.
2. **One shared output head** trained by all 11 drugs' labels, instead of 11
   heads each trained by one drug's.
3. **Ragged labels become trivial.** A missing phenotype is an absent row, not a
   masked column. It also removes the cross-drug consistency term that collapsed
   `md_aug` on ETO, PZA and LEVO.

### Design priority: smaller than what we have

The genotype side is **LocusFusion v5_fixed, unchanged** — same tokenizer, same
channel layout, same two encoder stages. It already scores 0.9147 (55-fold CV,
old lineage split) and is the fair 19-locus baseline. The only new code is the
drug tower and the join. Nothing here needs GenomeFusion, whose
whole-genome arm sits 0.040 below the 19-locus arm (0.8491 vs 0.9146) at 25x the
GPU cost.

## 2. Where this sits in the literature

A systematic search found **no published model that predicts *M. tuberculosis*
resistance by taking drug features as an input.** Every TB model found is
per-drug, or multi-label with the drug as an output index. That is the claim this
design exists to make, and it appears to be defensible.

The one published precedent in any bacterium is **Ryu, Jeon & Kim (2024)**,
*Sci Rep* 14:25951, DOI 10.1038/s41598-024-75973-2, in *K. pneumoniae*: training
samples are (genome, antibiotic) pairs, the antibiotic enters as a one-hot
isomeric SMILES matrix tiled into the genomic feature matrix, one model covers 20
antibiotics. It carries exactly the ablation we will be asked for — 20 per-drug
models trained without SMILES — and reports the joint model ahead on 12 of 20.
It does **not** test held-out antibiotics. Treat it as both the precedent and the
protocol template.

Architecturally the shape is a standard two-tower drug-target model. The
canonical simple design is **DeepDTA** (Öztürk, Özgür & Ozkirimli 2018,
*Bioinformatics* 34(17):i821, DOI 10.1093/bioinformatics/bty593): one tower per
side, concatenate, MLP. **DrugCell** (Kuenzi et al. 2020, *Cancer Cell*
38(5):672, DOI 10.1016/j.ccell.2020.09.014) is the precedent for the overall
shape, though it conditions the genotype side rather than the drug side.
**Pahikkala et al. 2015** (*Brief Bioinform* 16(2):325, DOI 10.1093/bib/bbu010)
is why the held-out-drug split matters: results change markedly depending on
whether train and test share drugs, targets, both or neither.

**The honest expectation, from the literature.** Çandır et al. 2026
(*Bioinformatics* 42(3):btag040, DOI 10.1093/bioinformatics/btag040, "One-hot
news: drug synergy models shortcut molecular features") replaced drug and
cell-line representations with one-hot ids across published synergy models and
got comparable or slightly better performance; they argue models use these inputs
as identifiers and exploit label covariation. Baptista et al. 2022
(DOI 10.1515/jib-2022-0006) and Xiao et al. 2025 (DOI 10.1038/s41598-024-84711-7)
likewise find no decisive win for learned chemistry. **With 11 drugs all present
in training, expect features to tie the one-hot.** The value is in the held-out
drug, so that arm is load-bearing rather than a bonus.

> Citations above come from a literature search run in-session and should be
> spot-checked before any of them reach the paper. Two items were flagged as
> unverified by the search and are deliberately excluded here.

## 3. Drug features

Four families, matching your note. The live counts are in the notebook; what
follows is what exists and what does not.

| family | concretely | status |
|---|---|---|
| mechanism of action | drug class, target genes (`bigtb.DRUG_TO_LOCI`), activating enzyme (katG, ethA, pncA), prodrug flag | **have** |
| drug–protein interaction | binding-site residues and AlphaFold/drug-bound distances, `modalities/structure/binding_sites/` | **have**, 1–4 loci per drug |
| biological pathway | Mycobrowser functional category of the target loci | **have** — 7 categories, all 19 loci covered |
| chemistry | PubChem descriptors (MW, XLogP, TPSA, HBD, HBA, rotatable bonds) | **have** — literal table, no RDKit |

Assembled from what exists, the vector is **64 dimensions in seven blocks**: 8
drug class, 19 target loci, 4 activating enzyme, 1 prodrug flag, 19 binding-site
loci, 7 target pathway, 6 chemistry. Drug class and activating enzyme are
hand-coded from Dookie 2018; the rest are computed from files in the repo or
read from PubChem by CID.

### 3.1 Resolved since the first draft

**Pathway is no longer blocked.** All 19 loci carry a Mycobrowser
`Functional_Category` (7 distinct) in `models/genomefusion/refs/mycobrowser/H37Rv_r5.txt`,
already in the repo. A drug's pathway block is the category set of its target
loci. The `Drug Resistance Mutations` column in that file is **not** read: it is
curated resistance knowledge and would breach the no-leak rule.

**Chemistry needs no RDKit.** For 11 drugs a computed fingerprint is
unnecessary; six published descriptors (MW, XLogP, TPSA, HBD, HBA, rotatable
bonds) are read from PubChem by CID and committed as a literal table. `Charge`
is 0 for all 11 and is dropped. Two provenance notes:

- PubChem's `capreomycin` record (CID 3000502) is the **IA+IB mixture** and its
  descriptors are *sums* over two molecules (MW 1321, HBD 27, TPSA 737) — a
  different scale from every other row. The table uses the mean of the two
  congener records (IA 135564597, IB 135508550). PubChem states only that IA and
  IB are jointly ~80% of the clinical drug and gives **no ratio between them**,
  so the mean is a recorded convention, not a fact from the source.
- `kanamycin` resolves to kanamycin A (CID 6032), the single congener, not the
  clinical mixture.

Both blocks' redundancies are tested in Stage 4: `target loci` and
`binding-site loci` are multi-hot over the same 19 loci and agree for most
drugs (the binding-site block adds something only where a structure exists for a
locus that is not a BIG-TB target — amikacin and kanamycin pick up `rrl` and
`rpsL`), and `prodrug flag` is a strict function of `activating enzyme`, kept
only because it is one dimension.

Use target-gene *membership* only. Never WHO's variant grades: those are built
partly from data overlapping our cohort.

**Mechanism-of-action references for the feature table itself.** Dookie et al.
2018, *JAC* 73(5):1138, DOI 10.1093/jac/dkx506, is organised around drug targets
and drug-activating enzymes and covers all 11 of our drugs. Gygli et al. 2017,
*FEMS Microbiol Rev* 41(3):354, DOI 10.1093/femsre/fux011, covers blocked prodrug
activation specifically, which is what the activating-enzyme feature encodes.
Plus the WHO 2023 catalogue (ISBN 9789240082410) for the tier 1+2 gene lists.

On published backing: mechanism of action and target identity are strongest,
chemistry weakest, pathway thinnest. No paper benchmarks class/mechanism labels
against chemical structure at a small drug count — that gap is worth stating as
motivation.

### Genetic interactions

The Kresse data is present but **unparsed**: the xlsx lives at
`<workspace>/data/gene_interaction/41586_2026_11212_MOESM5_ESM.xlsx`, outside git,
and the parser is `modalities/gene_interaction/parse_gi.py` (written, smoke-tested on
2,000 rows, full parse not run). Sheet `Mtb GIs and ipTMs` is **445 MB uncompressed
XML** in long form — columns `orf1, orf2, name1, name2, orf1_homolog, orf2_homolog,
orf1_homolog_name, orf2_homolog_name, self, possible_polar,
raw_deviation_experiment1, l_raw_deviation_experiment1, ...`.

Parsing it is a batch job, not a login-node task. The 762-genes / 15-of-19-loci
figure quoted in earlier sessions is carried forward **unverified**; coverage over
the WHO tier 1+2 lists is unknown. Join on the RVBD → Rv tag, never on gene name.

GI is gene–gene, so it becomes a *drug* feature only via drug → target genes → GI
edge to each locus. It is thin: only four drugs (EMB, INH, MOXI, RIF) had a called
WHO-named pair co-active in ≥50 training isolates. **It is one feature inside A4,
not an arm of its own.** Keep the bias sign-free: both signs of GI mean "these
genes interact", so a negative score must never lower attention.

## 4. Architecture and the insertion variants

```
genotype tower (LocusFusion v5_fixed, unchanged)
    variant tokens -> stage 1 (within-locus) -> locus vectors z_l
                   -> stage 2 (across-locus) -> readout -> one logit

drug tower
    drug representation -> drug tower -> drug vector u_d
        default `genes_dense`: one dense token per target gene, drug class and
        chemistry as a context term on every token, one transformer layer, a
        masked mean (section 13). The flat 64-dim `vector` gets an MLP with one
        linear per block instead; `onehot` is the control.
```

Six arms. All keep the genotype tower identical; only the join differs.

| arm | join | note |
|---|---|---|
| **A0** | drug **one-hot** at the readout query | control; ≈ today's multi-drug model. **Cannot score a held-out drug** — a one-hot has no entry for one. |
| **A1** | pool locus vectors, concatenate `u_d`, MLP | the DeepDTA-style late join; the simplest thing in the grid |
| **A2** | `u_d` replaces the learned readout query | a near one-line change |
| **A3** | FiLM scale/shift on `z_l` from `u_d` | standard block; both existing models already use FiLM for locus identity |
| **A4** | attention bias `s(u_d, l)` at stage 2 and the readout | where GI enters |
| **A5** | A2 + a **fixed** locus mask at stage 2 and the readout | the drug's targets, widened by shared EC level-2 class (`target_mask.py`); stated, not learned, and **no new parameters** |

**Expect little from A2.** LocusFusion's drug query attends almost uniformly over
loci — 0.049–0.055 per locus against 1/19 = 0.053, for resistant and susceptible
isolates alike. The selectivity lives earlier (katG `[NULL]` puts 0.966 on S315T
in stage 1). A3 and A4 act where that selectivity is; A2 acts where it is not.

**Two controls decide whether any of this means anything.** Shuffle the drug
feature vectors across drugs; and compare against A0. If features do not beat
shuffled features, the model is reading drug identity, not drug biology.

## 5. Locus-set arms

| arm | loci a pair sees | shared across drugs? |
|---|---|---|
| per-drug | the drug's BIG-TB loci (1–3) | no — a mask over the 19 |
| 19 loci | all 19, every drug | **yes** |
| WHO tier 1+2 | the drug's WHO t1+2 genes (6–14) | no — a mask over their union |

Use `who_t12_sai`, not `who_t12`: four genes (whiB6, dnaA, PPE35, rpoA) have no
FASTA in Sai's folder, and `who_t12_sai` also drops pepQ because her `pepQ.fasta`
is Rv3698 rather than WHO's Rv2535c.

Implement per-drug and WHO as **masks over a union**, not as different input
shapes — one shared model cannot take a different locus count per drug, and
masking keeps a single locus embedding table.

### The confound

**A per-drug locus mask is itself drug information.** In the per-drug and WHO arms
the model knows which drug it is being asked about before any feature reaches it.
Those arms therefore cannot cleanly measure what drug features add. **The
19-locus arm is the only one where every pair sees identical input**, so it is the
arm in which the insertion ablation is interpretable. Treat 19 as the primary
arm; per-drug and WHO are accuracy arms.

### A specific trap for held-out drugs

**On membership features alone the two fluoroquinolones are identical** — 0 of 58
dimensions differ, giving 10 unique rows for 11 drugs. `DRUG_NAME_TO_WHO` also
maps both to `FQ`, so their WHO tier 1+2 gene lists are byte-identical
(`gyrB, gyrA, Rv1129c, Rv2477c, Rv2752c, glpK`). No locus set fixes this: the
collision is in the drug vector, not the input mask.

**The chemistry block fixes it.** With the six PubChem descriptors added
(section 3.1) all 11 rows are distinct — levofloxacin and moxifloxacin differ on
5 of 6 — so no held-out drug is scored with a vector another drug also owns.

**But cosine similarity only moves 1.00 → 0.98, which constrains the encoder.**
58 binary dimensions swamp 6 standardised ones, so a single flat MLP over the
concatenated 64-dim vector sees mostly membership. **Give each block its own
small linear layer and concatenate the outputs**, rather than one MLP over a
flat vector; otherwise the only block that separates same-target drugs is the
one the geometry drowns. This changes the drug tower in section 4.

Amikacin and kanamycin remain at 0.90 with chemistry included — both
aminoglycosides, similar descriptors, overlapping targets. **H-AMK and H-KAN are
therefore within-class transfer, not drug-level generalisation**, and should be
labelled that way now. Capreomycin (0.81) and streptomycin (0.76) are the
separable aminoglycoside-adjacent holdouts.

## 6. Sweep

The full grid is 3 locus sets x 6 insertions x 2 (frozen / end-to-end), plus
held-out-drug arms. Do not run it. Stage it. The numbering here is the one in
section 11.3, which lists every cell:

**Stage 1 — single-task equivalence, the gate.** The identical architecture on
one drug's rows only, against v5_fixed on the same folds. If the pair model
cannot reproduce the per-drug model, no multi-drug number is readable.

**Stage 2 — insertion, at 19 loci, end-to-end.** A0–A4, plus the
shuffled-feature control. Pick the winner on CV. (A5 came later, as its own
cell against I-A2.)

**Stage 3 — frozen vs end-to-end**, winner only, plus A1. Freezing a trained
v5_fixed and training only the drug side is much cheaper and makes the ablation
cleaner, but caps performance; this measures the cost of freezing once rather
than at every cell.

**Stage 4 — feature families**, by removal from the full vector at the winning
insertion. Nothing here is blocked: pathway comes from the Mycobrowser file
already in the repo and chemistry from six published PubChem descriptors, so no
fingerprint and no RDKit.

**Stage 5 — locus sets.** Winner carried to per-drug and WHO t1+2.

**Stage 6 — held-out drugs** (below).

## 7. Single-task comparison

Train the identical architecture on one drug's rows only, then compare:

1. **Against v5_fixed** on the same folds. Does the pair model reproduce the
   per-drug model? This must pass before any multi-drug number is readable.
2. **Against the shared model's per-drug AUC.** That difference is exactly what
   training across drugs buys, per drug.

Canaries: PZA (cheap, well-behaved) and ETO (most sensitive to promoter and
mechanism information). Then all 11 if those hold.

Expect the cross-drug gain to be small. Kouchaki et al. 2020
(DOI 10.3389/fmicb.2020.00667) measured multi-label over single-label at **0.91%**
on four first-line drugs.

## 8. Evaluation

**Splits.** Sai's leave-one-major-lineage-out design, folds from
`outputs/results/splits/heldout_L/MULTIDRUG.csv`. The per-drug split files disagree on
folds (47–74% agreement between drugs), so pairs built from them would leak. Use
the feasible cells only: lineages 2 and 4 qualify for 10 drugs; lineages 1 and 3
only for EMB, INH, PZA, RIF, STR; **LEVO has no feasible cell at all.**

**Report per-drug AUC, never pooled over pairs.** A pooled AUC is dominated by
the easy drugs and is what hid the `md_aug` collapse.

**Significance.** Exact paired Wilcoxon over folds, Hodges–Lehmann CI, Holm. Note
the ~0.002 CV drift between identical runs from first-fold nondeterminism (CNN,
LF and GF alike), so differences at that scale are noise.

### Co-resistance

This is the main threat and it is worse here than in the per-drug models, because
a pair model sees each isolate up to 11 times. An MDR isolate is resistant to many
drugs at once, so a katG mutation predicts EMB resistance with no EMB mechanism
involved.

The literature is explicit. Libiseller-Egger et al. 2020 (*PLoS Comput Biol*
16(12):e1008518, DOI 10.1371/journal.pcbi.1008518) show GWAS, treeWAS and ML
models all picking up variants that cause resistance to *other* drugs —
specifically katG S315 producing strong signals for drugs other than INH — and
argue reported ML performance is inflated by it. Deelder et al. 2019
(DOI 10.3389/fgene.2019.00922) quantify the same by fitting with and without
co-occurring-resistance markers. Green et al. 2022 (*Nat Commun* 13:3817,
DOI 10.1038/s41467-022-31236-0) — the MD-CNN we benchmark against — attributes its
own multi-task gain to drugs sharing mechanisms **and/or** to loci correlated
with but not causal for the drug in question.

**Control:** per-drug AUC restricted to isolates susceptible to the other drugs in
the class. Run it on every arm, not just the winner.

### Held-out drugs

Only within-class holdouts are meaningful at 11 drugs, and LEVO's missing test
cell narrows it further:

| held out | trained classmate(s) | note |
|---|---|---|
| MOXI | LEVO | LEVO trainable but never testable, so this runs one way only |
| AMK | KAN, CAP | |
| KAN | AMK, CAP | |
| CAP | AMK, KAN | |
| ETO | INH | shared inhA/fabG1 mechanism rather than shared class |

RIF, EMB, PZA, INH and STR have no classmate. Holding them out tests cross-class
generalisation; run it as a **stated negative result**, decided before the run,
not quietly dropped.

**Baseline for these arms.** A0 cannot compete here at all. The comparator is a
nearest-drug substitute — score the held-out drug using its closest trained
classmate's query — which is the strong test: beating it means the features carry
something past "it is a fluoroquinolone". A mean-over-trained-drugs query is the
weak fallback.

Remember the WHO/FQ trap above: for MOXI, run the held-out arm at **19 loci**,
where the input does not hand over LEVO's gene list.

## 9. What must be built first

| item | why | state |
|---|---|---|
| drug feature table | the four families assembled per drug | **built**, `models/drugfusion/features.py` |
| pathway table | Mycobrowser categories in `models/genomefusion/refs/` | **built**, inside `features.py` |
| chemistry table | six PubChem descriptors, committed as literals | **built**, inside `features.py`; no RDKit |
| model + training | drug tower, the six joins, CV / held-out / single-task | **built**, `network.py` + `train.py` |
| v5_fixed baselines on Sai's splits | the Stage-1 gate compares against them | **not run** — nothing in `outputs/results/` yet |
| GI parse → gene×gene matrix | 445 MB sheet, one feature inside A4 | parser written, **parse not run** (batch job, ~1 h) |

Only two things are outstanding, and neither blocks a first run: the v5_fixed
baseline numbers (needed to read Stage 1, not to execute it) and the GI parse
(one feature inside A4; A4 runs without it on locus features alone).

## 10. Risks

1. **Features tie the one-hot on trained drugs.** Likely, per Çandır 2026. The
   design survives this only if the held-out-drug arms work; plan to report that
   tie rather than bury it.
2. **Held-out drugs are too few.** Five meaningful holdouts, each a single
   number. There is no multiple-comparison power here; this is a demonstration,
   not a significance test.
3. **Co-resistance inflates everything.** Mitigated, not solved, by the
   susceptible-subset control.
4. **The pair model underperforms v5_fixed on single drugs.** If the single-task
   comparison fails, stop; the architecture is wrong before any drug feature
   matters.

## 11. Readiness, arms, and every configuration to test

### 11.1 What exists and what must be written

Reusable as-is: the tokenizer and its multi-drug cache (one cache carries all 11
site-proximity channels, so a pair model selects the queried drug's channel);
`common.training.multimodal._metrics`, `LR`, `build_optimizer`, `masked_weighted_bce`,
`EarlyStopper`; the split builder and `MULTIDRUG.csv`; `job.sbatch`.

New code required, none of it written:

All of it is now written:

| component | what | state |
|---|---|---|
| `models/drugfusion/features.py` | the 64-dim vector per drug, blocks, the held-out-safe scaler, the one-hot control and the shuffle control | built |
| `models/drugfusion/network.py` | drug tower (per representation) + the six joins; one logit per pair instead of 11 columns | built |
| `models/drugfusion/train.py` | CV loop, held-out-drug / single-task / frozen modes, co-resistance control, result JSON in the existing schema | built |
| `models/drugfusion/tests/` | feature builder, subset-equals-full-pass, frozen tower, checkpoint load, a training loop | built, 45 tests / 65 cases pass |

No `data.py` was needed. The pair model keeps LocusFusion's `(N, n_drugs)`
label matrix and its `Data` class unchanged: pair-ness lives in the model, which
produces each logit from the genotype and a drug feature vector, so a missing
phenotype is already an absent pair under `masked_weighted_bce` and the
existing per-drug `_alpha_matrix` already balances each drug's own rows. A
held-out drug is that drug's alpha column zeroed.

Three stage boundaries in LocusFusion were given names (`encode_loci`, `fuse`,
`readout`) so DrugFusion could reuse them rather than copy them. The refactor is
bit-identical to the committed version in train and eval mode, checked against
`git show HEAD:models/locusfusion.py`.

**The one architectural decision that controls cost.** A0 and A2 condition only
the readout, so one genotype forward pass serves all 11 drugs. A1, A3, A4 and A5
condition at or before stage 2, so their forward pass is drug-dependent — but
**stage 1 is drug-independent as long as the token carries every drug's
proximity channel** (`prox_mode="per_drug"`, the default). Run stage 1 once per
isolate (19 x 17 = 323 tokens, the expensive part), then repeat only stage 2 and
the readout per drug (19 tokens each, cheap). Without this, A3/A4/A5 cost ~11x
A0.

**`prox_mode="single"` (`--prox-mode single`) gives that up deliberately.** There
the token carries only
the queried drug's distance plus a known/unknown flag, so stage 1 itself is
per-(isolate, drug) and *every* arm — A0, A1 and A2 included — repeats the whole
chain per drug, at ~11x the stage-1 cost. What it buys is a genotype input that
is not indexed by the training drug set, which is what a genuinely unseen drug
needs.

### 11.2 Blocked vs unblocked

| blocked on | blocks |
|---|---|
| GI parse (batch job) | the GI feature inside A4 — **A4 itself runs without it**, on locus features |

Nothing else. The pathway and chemistry blocks are built, so **every arm A0–A5
can run today**, on any representation in the registry.

### 11.3 Every configuration

Fixed across all arms unless stated: 19 loci; lineage-held-out splits with folds
from `MULTIDRUG.csv`; 300 epochs, patience 30, `min_epochs` 50; lr exp(-9);
genotype tower = v5_fixed; 5 CV folds per cell.

**Stage 1 — single-task equivalence (gate; 2 arms)**

| id | config | passes if |
|---|---|---|
| S1-PZA | A2, pyrazinamide rows only | within ~0.002 of v5_fixed PZA |
| S1-ETO | A2, ethionamide rows only | within ~0.002 of v5_fixed ETO |

If this fails, stop: the architecture is wrong before drug features matter.

**Stage 2 — insertion point (6 arms, 19 loci, end-to-end, default
`genes_dense` representation)**

| id | join |
|---|---|
| I-A0 | one-hot query (control) |
| I-A1 | concat, pooled genotype |
| I-A2 | drug vector as query |
| I-A3 | FiLM on locus vectors |
| I-A4 | drug-locus attention bias |
| I-SHUF | winner, drug vectors shuffled across drugs (control) |

A5 arrived after this stage was run and has its own `submit.sh` cell (`a5`,
`SCOPE=`/`FLOOR=`) at the same arm settings, so it reads against I-A2.

**Stage 3 — tower frozen vs end-to-end (2 arms)**

| id | config |
|---|---|
| T-FROZEN-W | stage-2 winner, genotype tower frozen from trained v5_fixed |
| T-FROZEN-A1 | A1, frozen |

**Stage 4 — feature families (6 arms, at the stage-2 winner)**

| id | vector |
|---|---|
| F-MOA | class + target loci + activator + prodrug (32 dims), `--features moa` |
| F-NOCLASS | 64 minus drug class, `--features no_class` |
| F-NOTARGET | 64 minus target loci, `--features no_target` |
| F-NOSITE | 64 minus binding-site loci, `--features no_site` |
| F-NOPATH | 64 minus pathway, `--features no_pathway` |
| F-NOCHEM | 64 minus chemistry, `--features no_chem` — the arm that collapses the two fluoroquinolones onto one vector |

The families are ablated by removal from the full 64 dims, not by accumulation
onto 51: every cell is then comparable to the same Stage-2 winner.

**Stage 5 — locus sets (2 arms, winner config)**

| id | locus set |
|---|---|
| L-PERDRUG | the drug's BIG-TB loci, as a mask over the 19 |
| L-WHO | `who_t12_sai`, as a mask over their union |

**Stage 6 — held-out drugs (10 arms, winner config, 19 loci)**

Each trains with that drug's rows removed entirely and scores it from its
feature vector alone.

| id | held out | trained classmate | what it tests |
|---|---|---|---|
| H-MOXI | moxifloxacin | levofloxacin | **class transfer only** — vectors identical |
| H-AMK | amikacin | kanamycin, capreomycin | within-class |
| H-KAN | kanamycin | amikacin, capreomycin | within-class |
| H-CAP | capreomycin | amikacin, kanamycin | within-class |
| H-ETO | ethionamide | isoniazid | shared inhA/fabG1 mechanism |
| H-RIF, H-EMB, H-PZA, H-INH, H-STR | one each | none | cross-class; stated negative result |

Baseline for every Stage 6 arm, no extra training: score the held-out drug with
its nearest trained classmate's vector. Beating that is the claim; tying it means
the features carry only class membership.

**Totals: 28 training arms, 140 fold-runs.** Rough estimate 2-3 GPU-h per arm
(one model over ~7x the rows of a single-drug run, but one run instead of 11),
so **~60-85 GPU-h for the whole programme** — the canary measures this properly.
Compare 4.1 GPU-h for the existing 19-locus arm over 55 cells.

### 11.4 Reported on every arm, no extra training

- Per-drug AUC on the held-out lineage. **Never a pooled AUC over pairs.**
- Per-drug AUC restricted to isolates susceptible to the other drugs in the class
  (the co-resistance control).
- Paired Wilcoxon over folds vs I-A0 and vs v5_fixed, Hodges-Lehmann CI, Holm.
- `val_ids_sha1` per fold, so cells pair against existing results.

### 11.5 Not run

The full 3 x 6 x 2 grid (36 arms before holdouts). Insertion and freezing are
decided once at 19 loci and carried; only the winner reaches Stages 5 and 6.

## 12. Decisions taken while the code was written

The design above left these open. Each is now fixed in code; change them here and
in the module together.

**Drug tower.** For the flat `vector` representation: one `Linear(width_b, 32)`
+ GELU per feature block, concatenated (7 x 32 = 224), then LayerNorm →
`Linear(224, 128)` → GELU → dropout 0.1 → `Linear(128, d_model)`. This is the
section-5 requirement: a flat MLP over the 64 dims would see mostly the 58
binary ones. A0 is the same tower over a one-block one-hot, so the control
differs from A2 only in what the tower reads. The **default** representation is
no longer the flat vector but `genes_dense`, whose tower is a different object
(section 13); the tower is chosen by the representation's `kind`, and nothing
downstream of `drug_vectors` can tell which ran.

**The arms are cumulative from A2, not independent.** A2 is `q = W u_d`. A3 is
A2 plus FiLM; A4 is A2 plus the attention bias; A5 is A2 plus the fixed locus
mask. A3's and A4's new terms are zero-initialised, so they *start* at exactly
A2's function — a unit test asserts this. A5 does not start there and never
moves from where it starts: its mask is a constant, adds no parameters, and a
unit test asserts the parameter count equals A2's. The alternative, giving A3 and A4 their own query scheme, would
confound the insertion point with the query.

**FiLM acts channel-wise and is shared across loci** (`u_d → 2 d_model`), not
per locus: a per-locus modulation would be 19x the parameters, and locus
identity is already in the token embedding, so a channel-wise gate does land
differently on each locus.

**A4's bias** is bilinear, `s(u_d, l) = (u_d · e_l) / sqrt(d_model)` over the
head's own locus embedding (its own table, so the arm works with a frozen
tower), scaled by a learned scalar. It is added to the readout's cross-attention
logits and, as the same per-key bias for every query locus, to stage 2's
self-attention. **The GI feature enters as `softplus(w) · |gi|`** — sign-free by
construction, so a negative interaction score can never lower attention, which
is the rule in the GI notebook. `locus_feat` is the slot; it is zeros until the
parse lands, and zeros are exactly "no GI information".

**Loss and class balance** are LocusFusion's unchanged: `masked_weighted_bce`
over the `(N, n_drugs)` label matrix with the existing per-drug `_alpha_matrix`,
fit on the training rows. Each drug's own resistant/susceptible ratio therefore
sets its weight, which is what stops isoniazid and rifampicin — the two largest
drugs — from dominating the pooled objective.

**Early stopping monitors the macro AUC over the TRAINED drugs only**, so a
held-out drug cannot steer when training stops (otherwise it is not held out).
The best CV fold, whose model is scored on TEST, is chosen on the same quantity.

**The co-resistance control** restricts a drug's AUC to isolates susceptible to
every other drug *of its own class*. Five drugs have no classmate (RIF, EMB,
PZA, INH, STR); for those the restriction is to isolates susceptible to both
isoniazid and rifampicin, i.e. non-MDR. Both the drugs used and the surviving n
are recorded per drug per fold, since the restriction can leave too few
resistant isolates for an AUC to mean anything.

**Batching** reuses LocusFusion's: a batch is isolates, stage 1 runs once for
the batch, and stage 2 plus the readout repeat per drug. A0, A1 and A2 do not
condition stage 2, so they fuse once for every drug; A3, A4 and A5 fuse per drug
(19 tokens, cheap) and so cost more, but never 11x the per-locus encoder. Under
`prox_mode="single"` none of that holds: stage 1 depends on the drug, so every
arm runs the whole chain per drug (see 11.1).

**Scoring a drug subset is exact.** `forward(..., drug_idx=...)` returns
precisely the columns of the full pass (a unit test asserts it for every
arm), which is what lets the held-out-drug baseline score moxifloxacin's rows
through levofloxacin's vector without retraining.

## 13. The drug representation is a swappable component

The representation is expected to keep changing, so it sits behind one
interface (`models/drugfusion/representations.py`) and is chosen by name,
`--drug-repr`. `DrugFusionNet.drug_vectors` is the only place it is read:
the six arms, the training loop, the held-out machinery and the result schema
depend on nothing else, so a new representation is a new entry in `REGISTRY`
and no change anywhere downstream.

| name | kind | per drug | a held-out drug is scored |
|---|---|---|---|
| `onehot` | vector | one dimension per trained drug | **impossible** — no row exists |
| `vector` | vector | the 64-dim feature vector, 7 blocks | via class / pathway / chemistry only |
| `genes` | tokens | one token per target gene, + chemistry, + class | via gene **annotation** |
| `genes_dense` | dense_tokens | **the default.** One token per target gene and nothing else; class and chemistry ride as a context term added to every token | via gene **annotation** |

`genes_dense_id` adds a gene-identity embedding; `genes_min` and
`genes_min_frac` drop the fields that re-encode gene identity (`MIN_DROP` in
`representations.py`) for the `simplify` stage. All four share one builder.

`kind="vector"` gives `(n_drugs, d_feat)` and a per-block linear tower;
`kind="tokens"` gives `(n_drugs, n_tokens, d_tok)` with a mask and per-token
types, read by a token tower; `kind="dense_tokens"` gives index arrays plus
continuous fields (`cat`, `cont`, `ctx_cat`, `ctx_cont`) read by
`DenseDrugTokenTower`, which sums learned embeddings rather than projecting a
sparse one-hot layout, and keeps `X` only as a readable view for cosine, audits
and figures. Adding a representation means returning one of the three; nothing
else in the model cares which.

### 13.1 Why gene tokens are the default

The decisive weakness of `vector` is that it carries its targets as 19 one-hot
dimensions — gene **identity**. A drug held out of training contributes nothing
through a dimension that was never active, so identity cannot generalise. A
gene token instead says what *kind* of gene the target is, in fields shared
with trained genes:

    [type 3] [gene annotation 44] [chemistry 6] [class 8]   = 61 per token

    gene annotation: EC class (7) + EC level 2 (9) + EC level 3 (9)
                     + Mycobrowser functional category (7)
                     + DeJesus essentiality (7)
                     + is_target, is_activator, has_structure
                     + proximity at the closest residue, fraction within 8 A

Each token type writes its own field group and leaves the rest at zero, so one
linear layer reads every token and a token-type embedding says which it is.
Three to five tokens per drug (at most three BIG-TB target genes, plus
chemistry, plus class).

**EC is the field that generalises**, because it is hierarchical: an unseen
target shares its first level with every trained enzyme of the same class even
when no trained drug touched that gene. The functional category carries the six
loci with no EC number at all (eis, ethR, rpsL, rrl, rrs, tlyA).

**Chemistry is its own token** rather than six columns among 58 binary ones. It
is the only field that separates two drugs with the same target, and as a token
it cannot be swamped. In `genes_dense` — the shipped default — chemistry and
class stop being tokens and become a drug CONTEXT vector added to every gene
token, which is the same argument carried further: they are drug-level facts,
they were 2 non-zero fields of 61 in a slot of their own, and as context they
are visible on every token instead of one.

**The activating enzyme becomes one flag, not a block.** In the `vector`
representation the activator cost 4 + 1 dimensions to express a three-drug fact,
and was redundant anyway: the activator is always already in the drug's target
list (INH → inhA + **katG**, ETO → inhA + **ethA** + ethR, PZA → **pncA**). As a
token field, `is_activator` marks *which of this drug's gene tokens activates
it*, which is the actual content, in one dimension.

**Gene Ontology is deliberately refused.** It is available in the same
Mycobrowser file and would add 15 terms appearing on two or more loci, but
`GO:0046677` is "response to antibiotic" and sits on 8 of the 19 loci. That is
published gene-level annotation rather than anything from this cohort, so it
does not breach the no-leak rule, but it is close enough to curated resistance
knowledge to be worth refusing openly.

### 13.2 What the representation did to drug similarity

Nearest other drug by cosine, which is also the Stage-6 comparator:

| held out | `vector` | `genes` | what changed |
|---|---|---|---|
| MOXIFLOXACIN | LEVOFLOXACIN 0.98 | LEVOFLOXACIN 0.994 | unchanged: same targets, chemistry alone separates them |
| AMIKACIN | KANAMYCIN 0.90 | CAPREOMYCIN 0.920 | the three aminoglycoside-adjacent drugs now form one neighbourhood |
| KANAMYCIN | AMIKACIN 0.90 | AMIKACIN 0.905 | |
| ETHIONAMIDE | ISONIAZID 0.62 | ISONIAZID 0.876 | the shared inhA mechanism is now visible in the representation |
| PYRAZINAMIDE | ETHIONAMIDE 0.56 | ETHIONAMIDE 0.702 | |

The ETO/INH move is the one to watch: these two share a target but not a class,
and under `vector` that similarity was carried only by one shared one-hot
dimension. Whether a *closer* comparator makes the held-out arm easier or
harder to beat is exactly what Stage 6 measures — a strong baseline is the
point, not a problem.

**Similarity over tokens must be permutation-invariant.** Cosine over the
slot-ordered token matrix is positional: amikacin (eis, rrs, chem, class) and
kanamycin (rrs, chem, class) hold rrs in different slots and came out at 0.365,
which picked capreomycin as amikacin's nearest drug. `DrugRepr.summary` is the
masked mean over a drug's tokens and is what cosine uses; `flat` keeps the
slot-ordered view for figures only. A unit test pins this.

### 13.3 Not built, and what it would take

- **SMILES or substructure tokens.** The 11 SMILES strings would be committed
  as literals and tokenized per character or per atom (~20-60 tokens), the
  Ryu 2024 precedent. It is the only option that scores a held-out drug from its
  molecule rather than its class, and the one most at risk of fitting 11 drugs.
  It is a new `REGISTRY` entry and nothing else.
- **A GI field on the gene token.** `locus_feat` is the A4 slot and is zeros
  until the parse lands, which is exactly "no GI information".
- **WHO tier 1+2 gene tokens.** `gene_token_repr(drug_to_genes=...)` already
  takes any drug-to-gene map, so the WHO locus arm is a different argument, not
  different code. Note the token count grows to 6-14 genes per drug, and the EC
  vocabulary is fit to the gene universe passed in, so it is recorded in the
  checkpoint config.
