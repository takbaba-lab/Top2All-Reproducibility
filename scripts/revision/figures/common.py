"""Shared local source catalog and exact-value tracing for the revision figures."""
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from statistics import median

ROOT = Path(os.environ["TOP2ALL_ARCHIVE_ROOT"]).resolve()
OUT = Path(os.environ["TOP2ALL_REPLAY_OUT"]).resolve()
REV = ROOT
WORK = ROOT
RELEASE = ROOT / "figure_source_data" / "legacy_vectors"
R40 = ROOT / "evaluation" / "registry"
R41 = R40
PRIOR = ROOT
SOURCE = ROOT / "figure_source_data" / "revision"
FIG = OUT
TABLE = ROOT / "figure_source_data" / "panel_tables"
R2 = "REV-02/tables/"
R3 = "REV-03/evaluation/"
E4 = "REV-04.0/evidence/"
PUB = "../Top2All-Reproducibility/source_data/"
FAIR = "REV-04.0/REV-04.0_supplementary_fairness_statistics.csv"
SEEDS = ("42", "43", "44")
CONDITIONS = ("Control_female","Control_male","Ovx_Oil","Ovx_DHT","Ovx_E2","Cas_Oil","Cas_DHT","Cas_E2")
CONDITION = dict(zip(CONDITIONS,("Sham female","Sham male","Ovx + Oil","Ovx + DHT","Ovx + E2","Cas + Oil","Cas + DHT","Cas + E2")))
CONTRASTS = ("Sham female - Sham male","Ovx DHT - Ovx Oil","Cas DHT - Cas Oil","Ovx E2 - Ovx Oil",
             "Cas E2 - Cas Oil","DHT female - male response","E2 female - male response")
CONTRAST_LABELS = ("Sham female vs male","Ovx DHT vs oil","Cas DHT vs oil","Ovx E2 vs oil","Cas E2 vs oil",
                   "DHT response: Ovx vs Cas","E2 response: Ovx vs Cas")
TRACE_FIELDS = ("source_path","source_sha256","source_row","source_key","registry_references")

@lru_cache
def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

@lru_cache
def read(path):
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix==".tsv" else ","))

def write(path, records, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records=list(records)
    if not records:
        raise ValueError(f"No output rows for {path}")
    fields=fields or list(dict.fromkeys(key for item in records for key in item))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream, fields, delimiter="\t" if path.suffix==".tsv" else ",",lineterminator="\n")
        writer.writeheader()
        writer.writerows({k:"NA" if v in ("",None) else v for k,v in r.items()} for r in records)

@lru_cache
def registry():
    grouped={}
    for r in read(R40/"REV-04.0_canonical_result_registry.tsv"):
        key=(r["source_file"],r["source_csv_data_row"])
        grouped.setdefault(key,{})[r["column"]]=r
    return grouped

def select(path, predicate=lambda row: True, metrics=None, legacy=None):
    full=REV/path
    data=read(full)
    checksum=sha(full)
    table=registry()
    selected=[]
    for i, row in enumerate(data,1):
        if not predicate(row):
            continue
        refs=table.get((path,str(i)),{})
        entries=[]
        for key,r in refs.items():
            if metrics is not None and key not in metrics:
                continue
            if row.get(key) in ("",None) and r["value"] in ("","NA","nan","NaN"):
                continue
            assert r["source_sha256"]==checksum
            try:
                assert float(row[key])==float(r["value"]), (path,i,key,row[key],r["value"])
            except ValueError:
                assert row[key]==r["value"],(path,i,key)
            entries.append(f"{key}={r['result_id']}")
        if legacy:
            matching=[r for r in legacy if r["plot_data_row"]==str(i-1)]
            entries.extend(f"{r['plot_data_column']}={r['result_id']}" for r in matching)
        row_key=next(iter(refs.values()))["row_key_json"] if refs else json.dumps(
            {k:row[k] for k in row if k in {"method","seed","design","fold","metric","sample_id","condition","k","contrast","target","representation"}},sort_keys=True)
        kept={("original_"+key if key in TRACE_FIELDS else key):value for key,value in row.items()}
        selected.append({**kept,"source_path":path,"source_sha256":checksum,"source_row":i,
                        "source_key":row_key,"registry_references":"; ".join(entries)})
    return selected

def summary(records, keys, value="median"):
    """Select the middle saved method summary across the declared seed set."""
    by_group={}
    for r in records:
        group=tuple(r[k] for k in keys)
        by_group.setdefault(group,[]).append(r)
    output=[]
    for key, group in by_group.items():
        assert len(group) in (1,3), (key,len(group))
        if len(group)==3:
            assert {r["seed"] for r in group}==set(SEEDS)
        pick=sorted(group,key=lambda row:float(row[value]))[len(group)//2]
        output.append({**{k:v for k,v in zip(keys,key)}, "value":pick[value],
                       "seed_aggregation":"median of three saved seed-specific method medians" if len(group)==3 else "deterministic method",
                       "source_path":pick["source_path"],"source_sha256":pick["source_sha256"],
                       "source_row":pick["source_row"],"source_key":pick["source_key"],
                       "registry_references":pick["registry_references"],
                       "component_rows":"; ".join(str(r["source_row"]) for r in group),
                       "component_values":"; ".join(r[value] for r in group),
                       "component_registry_references":"; ".join(r["registry_references"] for r in group)})
    return output

def origin(path, line, key, **values):
    return dict(**values,source_path=path,source_sha256=sha(REV/path),source_row=line,source_key=key,registry_references="")

def component_directory(figure):
    return SOURCE/f"Figure_{figure}_source_data"

def panel_file(figure,panel):
    return component_directory(figure)/f"Panel_{panel}.csv"
