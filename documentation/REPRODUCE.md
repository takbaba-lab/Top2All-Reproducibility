# Reproduction guide

## Extract and verify

Download `Top2All_Reproducibility_v1.1.0.zip` and `SHA256SUMS.txt` from the v1.1.0 data record. Compare the ZIP checksum, then extract into a new directory. Inside the extracted `Top2All_Reproducibility_v1.1.0` directory verify `shasum -a 256 -c SHA256SUMS.txt`. On systems with GNU coreutils, use `sha256sum -c SHA256SUMS.txt`.

Use Python 3.12. Install the versions appropriate to your platform, with `python -m pip install -r environment/requirements-replay.txt`. Run these commands from the root of the extracted archive, or pass its path via `--archive` when using the scripts from GitHub.

```sh
python scripts/revision/replay.py --archive . metrics
python scripts/revision/replay.py --archive . figures --output ../replayed-figures
```

The metric command scores the saved 576 canonical prediction files, reports the subset actually compared with stored summaries and checks the saved fold partitions and gene order. It uses post-scale, pre-overwrite predictions. See the data dictionary for other saved evaluations. The figure command redraws all 13 figures, using the historical source-table scripts for 1, 4 and S1–S3. Figures 2, 3 and 5 use signed original vector components. Set `TOP2ALL_ARIAL_DIR` to a licensed directory containing Arial.ttf and Arial Bold.ttf for the approved typography on systems whose font catalog lacks Arial. Generated PDF bytes can differ due to timestamps, package versions and fonts. The original eight plot scripts are in `scripts/plotting` and can rebuild the historical displays from `source_data/`.

## Training and inference

`scripts/training` and `scripts/prediction` are the original benchmark entry points. The run-bound V4 and S3 training and inference entry points are under `scripts/revision/canonical/`. Use their command-line arguments for the inputs, model, dictionaries and outputs. `scripts/revision/cpu` retains the baseline implementations and metric definitions. `scripts/revision/training_adapters` preserves the revision adapters for the original scientific code. These adapters require the documented project layout and depend on model and dictionary files obtained separately. Frozen configurations and captured run parameters are in `configs/`; `@source/` values identify provenance and should be explicitly mapped to available files before reusing a configuration.

The evaluation and figure commands use the archived measurements and stored predictions. Checkpoint inference additionally requires the exact third-party encoder and dictionary bytes and a supported model environment. For separated author-tensor candidates, use the following reconstruction command, then give reconstruction.full.pt and its paired scale.pt to the canonical engine. The original external encoder has no pooler weights. The compatibility tensors supplied by this command have no effect because the engine only consumes last_hidden_state.

```sh
python scripts/revision/assemble_checkpoint.py --reconstruction reconstruction.pt \
  --official external/geneformer_base/pytorch_model.bin \
  --genes metadata/common_genes.txt --output reconstruction.full.pt
```

Full retraining was outside this package's replay validation.

The two companion weight archives cover the approved canonical model runs. See [checkpoint loading](CHECKPOINTS.md) for part verification, run mapping and the exact validation scope.
