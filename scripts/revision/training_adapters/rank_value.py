"""Apply original Mouse-Geneformer median ordering to the fixed Top1000 tokens."""
import hashlib
import pickle

import numpy as np

MEDIAN_SHA = "39ad647c50bb26b152efb89bb9485d2d821e959ab1e2bbfd173be80c662e2390"
TOKEN_SHA = "c105045e68e7f34d314099008d77d9e6af4e9a22e719c27f86204ed293267f19"


def load_medians(path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MEDIAN_SHA:
        raise ValueError("Mouse-Geneformer median dictionary bytes do not match the pinned release")
    return pickle.loads(payload)


def ordered(prepared, symbol_to_ensembl, medians):
    gene_keys = [str(symbol_to_ensembl.get(gene, gene)) for gene in prepared["genes"]]
    factors = np.asarray([medians[key] for key in gene_keys], dtype=np.float64)
    values = prepared["raw"].astype(np.float64)
    if not np.isfinite(factors).all() or not (factors > 0).all() or not (values > 0).all():
        raise ValueError("This pure ordering comparison requires positive observed values and source medians")
    # The tokenizer's per-sample library factor is constant and cancels in ranking.
    sort_index = np.argsort(-(values / factors))[:2048]
    if len(sort_index) != len(values):
        raise ValueError("Unexpected loss of fixed Top1000 tokens at the original tokenizer cap")
    return dict(prepared, genes=[prepared["genes"][i] for i in sort_index], **{
        key: prepared[key][sort_index] for key in ("ids", "raw", "log1p", "normalized")
    })
