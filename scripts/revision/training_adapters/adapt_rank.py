"""Run a pinned canonical stage with only the gene-token order changed."""
from pathlib import Path
import runpy
import sys

from rank_value import load_medians, ordered

median_path = Path(sys.argv[1]).resolve(strict=True)
engine = Path(sys.argv[2]).resolve(strict=True)
if engine.parent.name != "engine" or engine.parent.parent.name != "v4_execution_bundle_20261016":
    raise ValueError("Rank comparison requires the pinned V4 engine")
medians = load_medians(median_path)
sys.path.insert(0, str(engine.parents[1]))
import common

canonical_preprocess = common.preprocess


def rank_preprocess(genes, expression, symbol_to_ensembl, ensembl_to_id, nominal_n, max_len=2048):
    base = canonical_preprocess(genes, expression, symbol_to_ensembl, ensembl_to_id, nominal_n, max_len)
    return ordered(base, symbol_to_ensembl, medians)


common.preprocess = rank_preprocess
sys.argv = [str(engine), *sys.argv[3:]]
runpy.run_path(str(engine), run_name="__main__")
