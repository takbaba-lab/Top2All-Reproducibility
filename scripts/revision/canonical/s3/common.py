"""Shared input contract and file/provenance utilities. No GPU work at import."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE = Path(__file__).resolve().parent
NS = (100, 200, 300, 500, 1000, 2000)
SEEDS = ((42, 1234), (43, 1235), (44, 1236))
PIPELINE = 's3_training_consistent_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def write_tsv(path, rows):
    rows = list(rows)
    require(bool(rows), f'Empty table: {path}')
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def load_module(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


canonical = load_module('s3_canonical_baselines', BUNDLE / 'upstream/canonical_baselines.py')


def variable_mask(truth_log1p):
    # Verbatim selection expressions from canonical_baselines.py, lines 576–577.
    true_sd = np.std(truth_log1p, axis=0, ddof=1)
    true_variable = true_sd > 0
    return true_variable


def preprocess(genes, expression, sym2ens, ens2id, nominal_n, max_len=2048):
    """No refill. Filter paired genes/values, cap, then normalize and sum."""
    require(0 < nominal_n <= 2000 and max_len >= nominal_n, 'Unsupported N/cap')
    genes = list(map(str, genes))[:nominal_n]
    raw = np.asarray(expression, dtype=np.float32)[:nominal_n]
    require(len(genes) == len(raw) == nominal_n, 'Wrong nominal input length')
    require(len(set(genes)) == nominal_n, 'Duplicate nominal input gene')
    require(np.isfinite(raw).all() and (raw >= 0).all(), 'Invalid expression')
    keep = [i for i, g in enumerate(genes) if str(sym2ens.get(g, g)) in ens2id]
    keep = keep[:max_len]
    require(bool(keep), 'No tokenizable genes')
    kept_genes = [genes[i] for i in keep]
    ids = np.asarray([int(ens2id[str(sym2ens.get(g, g))]) for g in kept_genes], dtype=np.int64)
    values = raw[keep]
    log = np.log1p(values)
    sd = float(log.std())
    normalized = ((log - float(log.mean())) / (sd if sd >= 1e-8 else 1.0)).astype(np.float32)
    total = float(values.sum())
    return dict(genes=kept_genes, ids=ids, raw=values, log1p=log,
                normalized=normalized, total=total, log_total=float(np.log(total + 1e-6)))


def load_config(path):
    c = json.loads(Path(path).read_text())
    require(c['pipeline_id'] == PIPELINE, 'Wrong pipeline ID')
    return c


def table(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


def jobs(c):
    rows = table(Path(c['output_root']) / 'config/jobs.tsv')
    expected = [(n, a, b, rep) for n in NS for a, b in SEEDS for rep in (1, 2, 3)]
    require(len(rows) == 54, 'Manifest must have 54 jobs')
    for i, (r, combo) in enumerate(zip(rows, expected), 1):
        require(int(r['job_index']) == i, 'Wrong job ordering')
        require(tuple(int(r[k]) for k in ('topn', 'seed_log1p', 'seed_scale', 'heldout_rep')) == combo,
                'Wrong parameter combination')
        expected_dir = Path(c['output_root']) / f'top{combo[0]}' / f'seed_log1p{combo[1]}_scale{combo[2]}' / f'fold{combo[3]}_test_rep{combo[3]}'
        require(Path(r['output_dir']) == expected_dir, 'Unsafe output path in manifest')
    return rows


def read_truth(c):
    root = Path(c['output_root'])
    genes = (root / 'inputs/common_genes.txt').read_text().splitlines()
    meta = pd.read_csv(root / 'inputs/metadata.csv')
    meta = meta.sort_values(['cell_type', 'rep', 'sample_id']).reset_index(drop=True)
    raw = np.vstack([canonical.vector_aligned_to_gene_order(p, genes) for p in meta.full_file])
    require(raw.shape == (24, 24410), 'Wrong truth matrix shape')
    require(np.isfinite(raw).all() and (raw >= 0).all(), 'Invalid truth')
    return genes, meta, raw


def verify_assets(c, include_models=True):
    for row in table(Path(c['output_root']) / 'config/assets.tsv'):
        if row['kind'] == 'model' and not include_models:
            continue
        require(sha(row['path']) == row['sha256'], f'Asset changed: {row["path"]}')


def verify_readiness(c):
    root = Path(c['output_root'])
    ready = json.loads((root / 'config/READY.json').read_text())
    require(ready['status'] == 'PASS', 'CPU preflight not complete')
    for key, name in [('config_sha256', 'config.json'), ('manifest_sha256', 'jobs.tsv'),
                      ('assets_sha256', 'assets.tsv'), ('folds_sha256', 'folds.tsv'),
                      ('canonical_manifest_sha256', 'canonical_predictions.tsv')]:
        require(sha(root / 'config' / name) == ready[key], f'Configuration changed: {name}')
    for label, value in ready['target_hashes'].items():
        require(sha(root / 'config' / f'{label}_genes.tsv') == value, 'Target set changed')


def verify_receipt(receipt):
    require(receipt['status'] == 'PASS', 'Receipt is not PASS')
    for row in receipt['artifacts']:
        require(Path(row['path']).is_file() and sha(row['path']) == row['sha256'],
                f'Missing/changed artifact {row["path"]}')


def successful_attempt(row):
    base = Path(row['output_dir']) / 'attempts'
    found = []
    for p in sorted(base.glob('attempt*/completion.json')):
        try:
            v = json.loads(p.read_text())
            require(v['job_index'] == int(row['job_index']), 'Wrong receipt identity')
            verify_receipt(v)
            found.append((p.parent, v))
        except (ValueError, OSError, RuntimeError, KeyError):
            continue
    require(len(found) <= 1, f'Multiple successful attempts for {row["job_index"]}')
    return found[0] if found else None
