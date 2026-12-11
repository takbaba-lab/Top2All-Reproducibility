# Top2All reproducibility package v1.1.0

This version accompanies the revised study of transcriptome reconstruction from top-ranked bulk RNA-seq genes across sex and sex-steroid conditions in mouse adrenal zona fasciculata. The case study uses 24 profiles across eight biological conditions. Regularized linear and retrieval baselines provide strong alternatives on these profiles, and performance on genuine single-cell RNA-seq remains untested.

- Adds matched-input and strict fold-local baseline comparisons, encoder and training controls, ten-pair condition-label sensitivity, paired statistical evaluation, total-expression calibration and seven biological contrasts.
- Provides the code and instructions to replay documented metrics from formal predictions and regenerate all 13 figures using the companion data archive.
- Documents 42 canonical Top1000 runs and their paired reconstruction and scale parameters in two companion weight archives. The reassembly test used three representative folds and 19 held-out predictions. The pretrained Mouse-Geneformer encoder and the associated dictionaries are externally acquired. Additional seed and ablation checkpoints are outside the weight release.

The authors will publish the companion v1.1.0 dataset and model-parameter archives manually on Zenodo. The new Zenodo DOI is pending. The [original v1.0.0 dataset](https://doi.org/10.5281/zenodo.23361275) remains separately citable. The original Top2All software is MIT licensed. Rights-cleared data, research outputs and the Top2All-specific trained parameters are CC BY 4.0.
