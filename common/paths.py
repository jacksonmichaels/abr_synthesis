"""
Every input and output location, in one place. Each one can be overridden with
the environment variable named next to it.

ROOT is the repository root. Inputs live with the model or modality that
uses them; everything a run writes goes under outputs/.

Shared data comes from Sai's curation folder (SAI), which is the source of
record: the aligned gene MSAs, the phenotype table and the GenBank reference.
/project is not mounted on every compute node; to run from a local mirror of
that folder, set ABR_SAI to it. This repo only adds the inputs her folder does
not have: regulatory promoter windows (modalities/regulatory/msa/), AlphaFold structures and
binding-site distances (modalities/structure/, modalities/structure/binding_sites/), and the
GenomeFusion references (models/genomefusion/refs/).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def _env(name, default):
    return Path(os.environ.get(name) or default)


SAI = _env("ABR_SAI", "/project/pi_annagreen_umass_edu/saishradha/project_data_curation")

# Per-gene aligned FASTAs (one record per isolate + MT_H37Rv; 64 loci) and the
# phenotype table, joined on New_ID.
REAL_GENOTYPE_DIR = str(_env("ABR_GENOTYPE_DIR", SAI / "genomic_data" / "aligned"))
REAL_PHENOTYPE_CSV = str(_env("ABR_PHENOTYPE_CSV",
                              SAI / "phenotype_data" / "master_resistance_table.csv"))
GENBANK = str(_env("ABR_GENBANK", SAI / "make_msa" / "genbank_reference_data" / "genome.gbff"))

# Per-region promoter FASTAs for the regulatory modality: WHO Table-22 windows
# anchored on the start codon, extracted from the BIG-TB VCFs by modalities/regulatory/msa/.
REAL_REGULATORY_DIR = str(_env("ABR_REGULATORY_DIR", ROOT / "modalities" / "regulatory" / "aligned_atg"))
ATG_REGULATORY_DIR = REAL_REGULATORY_DIR

# AlphaFold models of the H37Rv proteins on the H37Rv codon grid (tracked in git).
REAL_STRUCTURE_DIR = str(ROOT / "modalities" / "structure" / "alphafold")

# Sai's lineage calls (ROLLINGDB_ID = New_ID, top-level `Lineage`), used by common/splits/.
LINEAGE_CSV = str(_env("ABR_LINEAGE_CSV", "/project/pi_annagreen_umass_edu/saishradha/"
                       "Data-Curation-for-MTB__sm_lineage_aware_sdcnn/BIG_TB_isolates_with_lineages.csv"))

# Leave-one-major-lineage-out splits: heldout_{L}/{DRUG}.csv (New_ID, role, fold) and
# heldout_{L}/MULTIDRUG.csv (common/splits/build_holdout_splits.py).
SPLIT_DIR = str(_env("ABR_SPLIT_DIR", OUTPUTS / "results" / "splits"))

RESULTS_DIR = OUTPUTS / "results"

# Stacked-CNN checkpoints (common/training/checkpoint.py). LocusFusion and GenomeFusion
# write theirs to outputs/model_weights_{lf,gf}.
MODEL_WEIGHTS_DIR = str(_env("ABR_MODEL_WEIGHTS_DIR", OUTPUTS / "model_weights_cnn"))

# GenomeFusion. The partition cache holds partition.npz (built from GENBANK and
# GF_REFS on first use); runs read models/genomefusion/cache_v3, the build with tlyA in
# the 19. GF_TOKENS is the token store directory (tokens.npz, built from the
# BIG-TB VCFs in GF_VCF_DIR by models.genomefusion.build_tokens). Results go to
# GF_RESULTS_DIR/<arm>/, weights to GF_WEIGHTS_DIR/<arm>/<drug>/best.pt.
GF_REFS = _env("ABR_GF_REFS", ROOT / "models" / "genomefusion" / "refs")
# WHO Table-22 promoter regions in absolute coordinates, anchored on the start
# codon (modalities/regulatory/msa/build_promoter_coords.py). Not the TSS-anchored
# promoter_windows.json, which shifts katG's window by 481 bp.
GF_PROMOTERS = _env("ABR_GF_PROMOTERS", ROOT / "modalities" / "regulatory" / "msa" / "windows" / "promoter_windows_atg.json")
GF_CACHE = _env("ABR_GF_CACHE", ROOT / "models" / "genomefusion" / "cache_v3")
GF_TOKENS = _env("ABR_GF_TOKENS", ROOT / "models" / "genomefusion" / "tokens")
GF_VCF_DIR = _env("ABR_GF_VCF_DIR", "/project/pi_annagreen_umass_edu/anna/BIG-TB_v2/isolates/"
                                    "BIG-TB_download_2025_07_01")
GF_RESULTS_DIR = RESULTS_DIR / "genomefusion"
GF_WEIGHTS_DIR = _env("ABR_GF_WEIGHTS_DIR", OUTPUTS / "model_weights_gf")

# LocusFusion: weights and the token cache (built on first use).
LF_WEIGHTS_DIR = _env("ABR_LF_WEIGHTS_DIR", OUTPUTS / "model_weights_lf")
LF_TOKEN_CACHE = _env("ABR_LF_TOKEN_CACHE", OUTPUTS / "token_cache_lf")

# WHO Catalogue of Mutations, 3rd edition (2026) Web Annex B, kept in the
# workspace data/ folder next to this repo, and the graded variant table built
# from its Graded_Mutation_List sheet by modalities/who_variants.py. The xlsx is
# 40 MB and its graded sheet 260 MB of XML; WHO_VARIANTS is the compact artifact
# everything downstream reads.
WHO_CATALOGUE_XLSX = _env("ABR_WHO_CATALOGUE_XLSX",
                          ROOT.parent / "data" / "who_catalogue" /
                          "who_2026_3rd_edition" /
                          "WHO_TB_catalogue_3rd_ed_WebAnnexB.xlsx")
WHO_VARIANTS = _env("ABR_WHO_VARIANTS",
                    ROOT / "modalities" / "who" / "variants_3rd_ed.parquet")

# WHO Catalogue of Mutations, 2nd edition (2023), as the flat per-position CSV the
# Big-TB benchmark's pipeline derived from it: one row per (drug, variant, REF>ALT
# block) with an explicit 1-based NC_000962.3 `genome_index` and forward-strand
# `ref_nt`/`alt_nt`. The 3rd edition gives the schema; this gives the content the
# 3rd edition pools away (individually graded LOF-gene stops) or leaves implicit
# (no ref/alt on any `p.` row). Normalised into the 3rd edition's own columns by
# modalities/who_variants.py --edition 2023_2nd -> WHO_VARIANTS_2ND.
#
# Provenance: copied out of archive/2026-11-17/Big-TB-benchmark/ into the
# workspace data/ folder on 2026-11-20, beside the 3rd edition's xlsx and for the
# same reason -- a live input must not depend on a snapshot folder whose purpose
# is being deletable. sha256 recorded in SHA256SUMS next to the file:
# c2ce5b0fbdbeb295f3112e9952d07cc4f48791e767d1dd6f3c7ab3ef02006eaa
# Set ABR_WHO_CATALOGUE_2ND_CSV to read the archive copy instead.
WHO_CATALOGUE_2ND_CSV = _env(
    "ABR_WHO_CATALOGUE_2ND_CSV",
    ROOT.parent / "data" / "who_catalogue" / "who_2023_2nd_edition" /
    "WHO_resistance_variants_all_2023.csv")
WHO_VARIANTS_2ND = _env("ABR_WHO_VARIANTS_2ND",
                        ROOT / "modalities" / "who" / "variants_2nd_ed.parquet")

# The unified in-silico mutation cell table (modalities/who_cells.py): one row per
# (drug, variant, edition) over the editable group-1/2 candidates, with the arm
# each cell lands in and the reason any refused one was refused.
WHO_CELLS = _env("ABR_WHO_CELLS",
                 ROOT / "experiments" / "insilico_who" / "results" / "variant_cells.csv")

# Gene-interaction data (Kresse et al. 2026, Supp. Table 3), kept in the workspace
# data/ folder next to this repo, and the parsed matrices built from it.
GI_XLSX = _env("ABR_GI_XLSX", ROOT.parent / "data" / "gene_interaction" /
               "41586_2026_11212_MOESM5_ESM.xlsx")
GI_PARSED = _env("ABR_GI_PARSED", OUTPUTS / "gene_interaction" / "parsed")
