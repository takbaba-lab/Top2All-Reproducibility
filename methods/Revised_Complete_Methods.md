# Revised methodological documentation

The following is the approved main-text Methods. Read it together with [Supplementary Methods SM1–SM6](Supplementary_Methods_SM1_SM6.pdf) for implementation and analysis details.

2. Methods

2.1. RNA-seq dataset and experimental design

Previously generated cell-number-normalized bulk RNA-seq profiles of mouse adrenal zona fasciculata (zF) cells were used for model development and evaluation. We obtained 24 individual profiles (three biological replicates per condition) from Supplementary Table S2 of Takahashi et al. (2024). The eight conditions were sham-operated female and male, and ovariectomized females (Ovx) or castrated males (Cas) treated with vehicle (Oil), dihydrotestosterone (DHT), or 17β-estradiol (E2).

Expression values are ERCC-normalized gene counts from the source study. The audit matched 585,864 values before identifier curation and 585,840 values after curation. Animal treatment, tissue collection, cell isolation and RNA sequencing were described previously (Takahashi et al., 2024). Supplementary Methods SM1 and Table S7 document the expression table, sample and accession correspondence. The dataset was selected because biologically related conditions differ in the sex-steroid milieu, providing a compact system for evaluating both shared and condition-associated expression structure.

2.2. Gene curation and construction of sparse TopN inputs

After gene-identifier curation, a fixed universe of 24,410 unique genes was used in a common output order. For each sample, genes were ranked by measured expression and the highest-ranked genes selected deterministically. The primary benchmark used nominal Top1000 inputs. Section 2.9 describes the additional depths.

Mouse gene symbols were mapped to Ensembl identifiers and then to Mouse-Geneformer token identifiers. Genes without valid tokens were excluded without replacement, leaving 965–971 tokens per nominal Top1000 profile (Table S1). The canonical preprocessing preserved the measured-expression order of the retained genes and the corresponding measured values. Geneformer instead orders genes by expression normalized to corpus-derived gene-specific nonzero medians (Theodoris et al., 2023). We evaluated the ordering step separately on the same observed genes (Section 2.9 and SM2).

Retained expression values were transformed by log1p and standardized within each sample using the retained-gene mean and population standard deviation. Tokens and values were zero-padded to the configured length, with an attention mask identifying valid positions. The nominal Top1000 tensors had length 1,000. At Top2000 the saved tensors had length 2,000, with 1,941–1,948 valid tokens. No retained tokens at these depths exceeded the configured lengths (SM2).

The scale input was the natural logarithm of the linear expression sum over retained genes plus 10⁻⁶. The same preprocessing was applied at training and inference.

2.3. Top2All model architecture

Top2All comprised a transcriptome-wide reconstruction module followed by a sample-wise scale module. The reconstruction module used the pretrained Mouse-Geneformer encoder (Ito et al., 2025), with frozen parameters in the canonical model. The expression-fusion and reconstruction layers, optional condition embedding, two output heads and scale head were trained for this task.

For each retained gene, its standardized log1p value was concatenated with the contextual encoder representation, projected through a linear layer with GELU activation and aggregated by attention-mask-weighted mean pooling.

Condition-aware models appended a learned embedding of the known condition to the pooled representation. The no-condition models omitted the embedding. The combined representation passed through a trainable fully connected reconstruction layer with 1,024 hidden units, GELU activation, LayerNorm, and dropout with probability 0.1. The learned condition embedding had 32 dimensions.

For each output gene, a nonzero head predicted a sigmoid probability and a value head predicted a positive magnitude via Softplus. Their product was the reconstructed log1p expression.

The scale head used the pooled sample representation (including the embedding when used) and the log-transformed retained-gene total. It predicted one positive factor per sample. The inverse log1p transformation returned the reconstruction to linear counts, and the scale factor multiplied all genes by the same amount (SM2 and SM5).

2.4. Model training and transcriptome-wide prediction

The reconstruction and scale modules were trained sequentially. During reconstruction training, the frozen encoder remained in training mode with dropout active. Formal inference used evaluation mode.

Reconstruction used AdamW (Loshchilov and Hutter, 2019) for 30 epochs. The objective combined expression-weighted mean squared error (MSE) for log1p reconstruction with binary cross-entropy for expression status (SM6).

Canonical reconstruction used the fixed final epoch in each outer fold, with no inner checkpoint selection. In a separate last-versus-best experiment, an inner replicate block (OOF) or one condition (LOCO) was held out from the outer training data. Both checkpoints came from the same 30-epoch trajectory. Best minimized the inner evaluation-mode reconstruction loss, with ties resolved in favor of the earlier epoch (SM6).

The reconstruction was then frozen in evaluation mode while the scale module was fitted for 50 epochs. Its loss was squared error between the logarithms of the predicted and measured linear totals. Both training stages used a batch size of four and learning rate of 10⁻⁴. Reconstruction weight decay was 0.01 and scale weight decay was zero. The final scale checkpoint was used for prediction. Each experimental checkpoint branch was scaled separately using its own fitting set only.

All formal evaluations used predictions before overwriting observed genes with their measured values. For log1p metrics, the pre-overwrite linear predictions were transformed using log1p.

2.5. Replicate-wise OOF and leave-one-condition-out validation

Generalization was evaluated with complementary replicate-wise out-of-fold (OOF) and leave-one-condition-out (LOCO) designs.

OOF used three folds, each holding out one biological replicate per condition and fitting on the other 16 samples. The eight held-out samples were predicted together.

OOF evaluated both condition-aware and no-condition Top2All. Condition-aware Top2All used the known condition at inference.

LOCO used eight folds, each holding out all three samples of one condition and fitting on the other 21. Related sex and steroid conditions remained in the training set. LOCO Top2All omitted condition labels.

Outer-test samples were excluded from fitting, fit-dependent preprocessing, tuning, checkpoint selection and scale training. In each analysis, fitting and any inner validation used only the outer training set. SM1 and SM6 describe the split and checkpoint records.

2.6. Reference baselines and nearest-neighbor retrieval

Top2All was compared with mean-profile, nearest-neighbor, ridge regression and compact multilayer perceptron (MLP) baselines. Total-expression ordinary least squares (OLS) baselines are described in Section 2.8.

GlobalMean predicted the mean measured log1p profile in the training fold. SameConditionMean used the known test condition and averaged the two corresponding OOF training replicates.

For k-nearest neighbor (kNN) retrieval at each fold, features were the union of nominal TopN genes in training profiles. For all samples, features outside their own TopN list were set to zero. Distances used log1p expression standardized with training-fold means and population standard deviations. OOF retained features with training SD below 10⁻¹² and used 1 as their scaling divisor. LOCO excluded features with training SD at or below 10⁻¹² (SM3).

The one, three or five nearest training profiles by root-mean-square distance defined kNN1, kNN3 and kNN5. The corresponding measured log1p profiles were averaged for prediction. No condition labels were used for retrieval.

Same-condition retrieval in OOF was assessed after neighbor selection, using the fraction of neighbors sharing the held-out sample's label. Each training fold contained two such candidates among 16. Randomly selecting a training profile gives an expected match fraction of 2/16 = 0.125 and the ceiling was min(2, k)/k.

Nominal Ridge used the nominal TopN expression values. RidgeMatched used only measured genes retained by the Top2All tokenizer. In each fit the input features were the union of the relevant observed genes in the fitting samples, with absent features set to zero. Features were log1p-transformed and standardized within the fitting set. Ridge and MLP used validation MSE on held-out replicate blocks (OOF) or conditions (LOCO) within the outer training partition to select their regularization penalty or learning rate, respectively. Both were then refitted on all outer-training samples. A new union and standardization were derived for each inner fitting partition. Validation error was the mean per-sample MSE across the full output universe after clipping negative predictions to zero.

The compact geneformer-free MLP used a single 16-unit ReLU hidden layer and a linear output head for all genes. It was trained for 60 epochs with AdamW and batch size eight. Ridge and MLP outputs were clipped at zero in log1p space (SM3). The MLP learning-rate candidates were 0.001 and 0.003. Across the fitted configurations the MLP had 435,354–435,930 trainable parameters.

2.7. Reconstruction performance metrics

Reconstruction performance was evaluated in log1p space at both the sample and gene levels. Sample-wise metrics compare predicted and measured expression across genes in each held-out profile. Gene-wise metrics compare a gene's predicted and measured values across held-out profiles. Pearson and Spearman correlations, MAE, root mean squared error (RMSE) and coefficient of determination (R²) were summarized where applicable by method-specific medians. For error metrics, lower values indicate better prediction and the values remain in log1p units, except for the dimensionless R².

The primary fixed evaluation set comprised 23,098 genes outside the union of the 24 nominal Top1000 lists. Its 6,951 genes with positive measured variance were the primary gene-wise targets, with variability defined by positive sample standard deviation of the measured log1p expression across all 24 profiles. Additional sample-wise summaries used any observed expression, expression in at least six profiles, and the upper half by positive mean linear expression. Gene-wise performance was also stratified by mean log1p expression and by measured variation (SM4 and Table S1).

Gene-wise scores for the fixed set pooled outer-test profiles before scoring. Correlations were left undefined when a vector was constant. GlobalMean can vary between folds but is constant within a fold. In the replicate-wise design this property affects its pooled gene-wise correlation.

In strict fold-local OOF, evaluation excluded genes observed in nominal Top1000 anywhere in the training fold or in the held-out sample's own input. These evaluation sets were defined separately from each model's fit features. SM4 describes the eligible observations and the comparison targets held fixed across methods.

We report method medians and, where indicated, medians of seed-specific method medians. Paired effects instead summarize gene-level differences, with positive values favoring the named method (Pearson gain or MAE reduction). Analyses followed their recorded seed scopes. The paired gene tests used two-sided Wilcoxon signed-rank tests, rank-biserial effect sizes, paired-gene bootstrap 95% confidence intervals and Holm correction within comparison families. Each gene-level interval used 5,000 resamples of matched gene scores. The two primary comparison families used 22 tests each for the benchmark and ablations, respectively. The matched-input analysis is a separate four-test OOF comparison of Ridge and RidgeMatched with no-condition Top2All on fixed targets after gene-level seed aggregation. The ten-seed label analysis resamples computational seed pairs for its across-seed confidence interval. The gene intervals are conditional on the evaluated targets and shared biological profiles and do not explicitly account for gene–gene dependence. Genes and seeds are not independent biological replicates (SM4).

2.8. Replicate-residual and condition-shift analyses

Residual analyses separated condition-associated expression from replicate-specific variation. In OOF, each held-out profile and its prediction were centered on the same mean measured log1p profile of the two same-condition training replicates. Sample-wise Pearson was calculated across the fixed targets. Overall MAE to measured expression was assessed separately.

In LOCO, measured and predicted log1p profiles were separately centered on their own held-out condition means for post-prediction evaluation. Gene-wise Pearson and Spearman summarized correspondence of the centered residuals. The ratio of predicted to measured pooled residual population standard deviation used all fixed targets.

Within each LOCO fold, a condition shift was the held-out mean log1p expression minus the measured centroid of the 21 training samples. We evaluated agreement between predicted and measured shifts by Pearson correlation and MAE across fixed targets. The slope regressed predicted on measured shifts with an intercept. The amplitude ratio divided the predicted by the measured shift standard deviation. Both were calculated separately within each of the eight held-out conditions and then summarized by the median across conditions for each seed. The slope and ratio are dimensionless. A prediction equal to the training centroid defined Zero Shift.

The paired scale comparison used pre- and post-scale outputs of the same model forward pass. For total-expression prediction we summed linear counts over all 24,410 genes. Separate fold-local OLS models predicted log1p of that total from log1p of either the nominal TopN total or the retained-token total. Error was summarized by mean absolute relative error, defined using the measured total of each test profile as its denominator. The scope of the pre/post-scale calculation was held fixed within each matched prediction. We evaluated seven biological contrasts of group mean log1p profiles: sham female minus male, four steroid-minus-matched-oil contrasts, and two differences between the Ovx and Cas responses. Agreement used Pearson and MAE across fixed variable genes. LOCO cross-fit contrasts use predictions from different fits and differ from shifts relative to one fold's training centroid (SM5, Tables S5 and S6).

2.9. Target-gene variability, seed, and input-depth sensitivity analyses

The 6,951 true-variable fixed non-Top1000 genes were stratified into quartiles by the standard deviation of measured log1p expression (Fig. S1). We also compared nominal and token-retained Top1000 sets by intersection, union and sample-pair Jaccard similarity within and between conditions.

Original model sensitivity runs used three reconstruction/scale seed pairs (42/1234, 43/1235 and 44/1236). The OOF condition-label analysis added seven paired seeds (45/1237 through 51/1243), with the same 24 profiles in every pair.

Depth sensitivity used no-condition OOF Top2All and nominal Ridge from Top100 to Top2000. The common set comprised 5,605 variable genes outside the union of all nominal Top2000 lists. A bridge analysis used the 6,951 fixed variable genes through Top1000 (Fig. S3).

Encoder ablations compared a randomly initialized frozen encoder, disabling dropout within the frozen encoder, and fine-tuning the final Transformer block. We also compared measured-expression order with Mouse-Geneformer median-based order within the same observed Top1000 genes, holding values and membership fixed. The matched variants used the same outer split and seed as their respective reference. Random used three OOF condition-aware pairs and one LOCO no-condition pair. Dropout, final-block tuning, reordering and the inner-checkpoint experiment used one pair per design. SM2 and SM6 document the dictionaries, modes and fitting budgets.

2.10. Computational implementation and reproducibility

Top2All training, prediction and evaluation were implemented in Python with PyTorch (Paszke et al., 2019) and Hugging Face Transformers (Wolf et al., 2020). Explicit split and seed specifications, versioned evaluation sources and source-file hashes identify each configuration. ChatGPT Work (OpenAI) assisted in developing and checking revision analysis and plotting scripts. The archived Python scripts produced the numerical results and plotted the stored values. SM6 describes execution, diagnostics and the public release boundary.
