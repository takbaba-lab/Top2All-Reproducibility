# Data dictionary

| Path | Content |
|---|---|
| `inputs/full/` | 24 curated full expression profiles, cell-number normalized using ERCC, with Gene and Expression fields |
| `inputs/topN/` | Seven nominal input depths per sample, ordered by the preserved ranking |
| `metadata/` | Sample and condition labels, exact 24,410-gene output order, target masks and OOF/LOCO splits |
| `predictions/condition_aware_oof/`, `predictions/no_condition_loco/`, `input_depth/` | Original saved formal predictions and depth series, across the original three seed pairs |
| `predictions/revision/` | Saved revision inference CSVs by preserved run ID |
| `predictions/cpu/` | Numeric NPZ arrays with sample IDs, gene-aligned baseline / scale predictions |
| `evaluation/cpu/`, `evaluation/gpu/` | Expression strata, overlap, retrieval and ridge/MLP references, matched inputs, ten-seed effects, encoder ablations, checkpoint selection, same-forward scaling and biological contrasts |
| `evaluation/registry/` | Canonical result registry and updated sample/accession correspondence |
| `configs/`, `training_records/` | Frozen analysis setups, split and seed definitions, allowlisted training metadata and retained numerical curves |
| `figure_source_data/`, `figures/` | Revised panel tables, required historical vector backgrounds and approved publication PDFs |
| `supplementary_tables/`, `methods/` | Tables S1–S8, historical Methods, revised main-text Methods and approved SM1–SM6 |

Prediction CSVs label the raw, pre-overwrite benchmark estimate `raw_pred_wo_overwrite`. `raw_true` is measured expression. `raw_pred_final` is the input-overwritten representation in the formal CSV schema. Primary gene-wise evaluation uses log1p of measured and pre-overwrite predicted expression. The standard variable held-out target contains 6,951 genes and the fixed excluded-input target contains 23,098 genes. The depth comparison additionally uses a common set of 5,605 genes.

Registry paths beginning with REV-02/tables, REV-03/evaluation and REV-04.0/evidence refer to evaluation/cpu, evaluation/gpu and evaluation/registry_support, respectively, for included sources. Registry hashes identify preserved scientific source files. Path-only sanitization, where applicable, is recorded separately. Fold membership and explicit test samples are recorded in metadata and configurations. Distinguish original benchmark seeds (42/1234, 43/1235, 44/1236) from expanded revision runs.
