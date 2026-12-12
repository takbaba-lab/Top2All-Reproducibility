# Top2All v1.1.0

Yuki Nishio, Takayoshi Yamashita, and Takashi Baba

Top2All benchmarks transcriptome reconstruction from top-ranked genes in 24 cell-number-normalized bulk RNA-seq profiles from mouse adrenal zona fasciculata. Eight sex- and sex-steroid-defined conditions have three biological replicates each. Regularized linear and retrieval baselines provide strong alternatives on these profiles. Performance on genuine single-cell RNA-seq remains untested.

Version 1.1.0 adds regularized linear and compact MLP baselines, strict fold-local retrieval and matched-input comparisons, encoder and training ablations, condition-label sensitivity across ten paired seeds, paired statistical evaluation, same-forward scale and total-expression checks, and seven sex- and steroid-associated contrasts.

## Reproducibility resources

[Zenodo v1.1.0](https://doi.org/10.5281/zenodo.25081751) provides the reproducibility core and two complementary model-weight archives. Cite this version-specific DOI for the revised dataset. The final article labels follow the order of first citation. See [the publication crosswalk](PUBLICATION_ASSET_MAPPING.md) for the final figures, supplementary tables and a replay script that uses the frozen v1.1.0 inputs.

- **Saved predictions.** The core contains the curated profiles, ranks, folds, saved formal predictions, evaluation tables and complete Methods. Numerical replay re-scores 576 original prediction files and verifies 540 saved metric medians.
- **Figures.** The archived source tables, signed historical background vectors and plotting scripts regenerate all 13 publication figures.
- **Model parameters.** The two weight archives together contain 84 Top2All-specific parameter files covering 42 canonical Top1000 runs across the original three reconstruction/scale seed pairs. Obtain Mouse-Geneformer and the dictionaries separately. Representative equivalence tests covered one fold per configuration and 19 held-out predictions. Additional seed and ablation checkpoints are outside the weight release. The corresponding saved predictions, evaluation tables and relevant code are documented in the core.
- **Scope.** Full retraining and inference for every fold were outside the release validation.

See [reproduction instructions](documentation/REPRODUCE.md), [checkpoint loading](documentation/CHECKPOINTS.md) and [third-party notices](THIRD_PARTY_NOTICES.md). The original code uses MIT terms. Rights-cleared data and research outputs, and Top2All-specific trained parameters, use CC BY 4.0.

The original [GitHub release v1.0.0](https://github.com/takbaba-lab/Top2All-Reproducibility/releases/tag/v1.0.0) and [Zenodo dataset v1.0.0](https://doi.org/10.5281/zenodo.23361275) remain separately citable. The [bioRxiv preprint](https://doi.org/10.64898/2026.10.31.763361) describes the original study. Source RNA-seq reads are indexed under [DRA015952](https://ddbj.nig.ac.jp/resource/sra-submission/DRA015952).
