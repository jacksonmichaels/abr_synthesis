"""
Per-isolate input data.

  loader.py      single-drug loader (load_dataset) + locus-set policy
                 (drug_loci, LOCUS_SETS, loci_on_disk)
  multidrug.py   multi-drug loader (load_multidrug_dataset), label matrix
  dna / protein / biophysical / regulatory .py   the four modalities, one
                 FeatureBlock per locus/region each
  sequences.py   FASTA / phenotype reading, nucleotide one-hot
  biochem.py     genetic code, translation, amino-acid property tables
  cds.py         where the CDS sits inside an aligned locus; genome placement
  who_catalogue.py   WHO 2023 Tables 21/22, per-drug promoters
  who_variants.py    WHO graded mutation list: per-drug variant grades, genomic
                 positions and alleles. 2026 3rd ed. for the schema, 2023 2nd
                 ed. for the content; both behind one set of columns
  who_cells.py   those variants against our own column geometry: which can be
                 written into an isolate, where, and whether training saw one
  confound.py    which loci are hidden from a drug (co-resistance control)
"""
