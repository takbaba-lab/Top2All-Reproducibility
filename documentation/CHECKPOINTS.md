# Canonical checkpoint loading

Extract Top2All_Model_Weights_v1.1.0_Part1.zip and Part2.zip into one directory. Both parts are required for the complete Option B scope. Each part has its own named README and SHA-256 manifest. Verify the two ZIPs against the download manifest and each parameter file against its part manifest before loading.

| Family | Held-out folds per seed pair | Seed pairs | Paired runs |
|---|---:|---:|---:|
| Condition-aware OOF | 3 | 3 | 9 |
| No-condition OOF | 3 | 3 | 9 |
| No-condition LOCO | 8 | 3 | 24 |

Each run directory contains reconstruction.pt and scale.pt. Use both files from the same folder. Paths declare design, Top1000, seed pair and held-out fold. Seed pairs are 42/1234, 43/1235 and 44/1236, in reconstruction/scale order. Use the exact 24,410-gene order in metadata/common_genes.txt, the associated sample/fold metadata, and the separate original input/dictionary byte identities. The dictionary path passed to the engine must contain the verified token dictionaries.

Obtain the pinned official model and dictionaries separately using [external dependency instructions](EXTERNAL_DEPENDENCIES.md). For the model directory, use matching config.json and pytorch_model.bin from the verified provider distribution. Retain the original gene identifiers, preprocessing, fold and condition settings. Use Python 3.12 and the companion model environment requirements.

For example, with the core archive extracted into the current directory:

    python scripts/revision/assemble_checkpoint.py \
      --reconstruction WEIGHTS/oof_condition_aware/top1000/seed42_1234/fold1_test_rep1/reconstruction.pt \
      --official EXTERNAL/geneformer_base/pytorch_model.bin \
      --genes metadata/common_genes.txt --output reconstruction.full.pt

Set WEIGHTS and EXTERNAL paths to actual directories. Use reconstruction.full.pt with its matching scale.pt. See the archived entry point's --help. The run-bound scripts are:

| Family | Inference entry point under scripts/revision/canonical | Holdout filter |
|---|---|---|
| Condition-aware OOF | v4/engine/predict_rawaware_fixed_v3.py | --rep_filter |
| No-condition OOF | s3/engine/predict_rawaware_fixed_v3_nocond.py | --rep_filter |
| No-condition LOCO | v4/engine/predict_rawaware_fixed_v3_loco_nocond.py | --condition_filter |

Provide the official model, dictionaries, sample metadata, gene order, topN inputs, full profiles, both checkpoint arguments and a separate output directory. Use Top1000. If the engine expects path columns in its metadata, resolve full and topN file columns against inputs/full and inputs/topN, respectively. Use CPU or a supported device with the appropriate software environment. Use the raw_pred_wo_overwrite output for the formal pre-overwrite prediction. The reassembly utility loads the distributed author tensors with weights_only=True and verifies the official encoder digest. For the archived engine, load only verified artifacts from trusted sources.

Parameter-file integrity and fold/seed coverage were checked for all 42 canonical runs. Equivalence of original and reassembled inference was verified on a representative fold from each family (19 held-out predictions). Full retraining, inference over all 42 runs and exact replay of arbitrary hardware were outside the validation.
