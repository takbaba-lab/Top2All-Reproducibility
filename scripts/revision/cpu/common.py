"""Input, state, and numerical infrastructure for the frozen CPU protocol."""
import csv
import hashlib
import importlib
import json
import os
import pickle
import platform
import resource
import shutil
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(os.environ.get("TOP2ALL_OUTPUT_ROOT", Path.cwd() / "replay")).resolve()
REPO = Path(__file__).resolve().parents[3]
REV = ROOT
CORE = Path(os.environ.get("TOP2ALL_ARCHIVE_ROOT", REPO)).resolve()
GENKAI = Path(os.environ.get("TOP2ALL_EXTERNAL_ROOT", CORE / "external")).resolve()
TABLES = ROOT / "tables"
EVIDENCE = ROOT / "evidence"
PREDS = ROOT / "predictions"
PROTOCOL = CORE / "configs/REV-02_analysis_protocol.json"
STATE = ROOT / "revision_state.json"
CONFIG = json.loads(PROTOCOL.read_text())
DEPTHS = CONFIG["depths"]
SEEDS = [42, 43, 44]
CONDITIONS = ["Control_female", "Control_male", "Ovx_Oil", "Cas_Oil", "Ovx_DHT", "Cas_DHT", "Ovx_E2", "Cas_E2"]
ACTION_REVIEWS = {0: [], 1: ["A01"], 2: ["A02"], 3: ["A05", "A09", "A14"],
                  4: ["A11", "A17"], 5: ["A06"], 6: ["A07"], 7: ["A08", "A12"], 8: ["A03", "A04", "A10", "A13", "A15", "A16", "A17", "A18"]}
OBJECTIVES = ["Validate and freeze protocol", "Nested dual ridge", "Nested compact MLP",
              "Expression subsets, overlap and GlobalMean", "Condition-resolved LOCO and retrieval",
              "Biological contrasts", "Total expression and scale ablation", "Paired inference",
              "Integration, scientific assessment and GPU handoff"]

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def dump(path, data):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n")
    tmp.replace(p)

def now():
    return datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds")

def read_tsv(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))

def outputs(paths):
    return [{"path": str(p.relative_to(REV)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths]

def input_assets():
    paths = [PROTOCOL, CORE / "manifests/core_v1.0.0_members.tsv", REV / "SHA256SUMS.genkai",
             REV / "evidence/recorded_run_audit.json", REV / "REV-00_reviewer_matrix.md"]
    return outputs(paths)

def record(step, status, **extra):
    state = json.loads(STATE.read_text())
    phase = state["phases"]["REV-02"]
    if "REV-02" not in state["authorized_phases"]:
        state["authorized_phases"].append("REV-02")
    phase["status"] = "in_progress"
    state["updated_at_jst"] = now()
    entry = phase.setdefault("steps", {}).setdefault(f"REV-02.{step}", {})
    ids = ACTION_REVIEWS[step]
    reviews = []
    for line in (REV / "REV-00_reviewer_matrix.md").read_text().splitlines():
        if line.startswith(("| R1-", "| R2-")):
            cells = line.split("|")
            if set(cells[-2].split()) & set(ids):
                reviews.append(cells[1].strip())
    if status == "in_progress":
        if entry:
            entry.setdefault("prior_attempts", []).append({k:v for k,v in entry.items() if k != "prior_attempts"})
        entry.update(started_at_jst=now(), objective=OBJECTIVES[step], action_ids=ids, reviewer_ids=reviews,
                     input_assets=input_assets(), protocol=CONFIG["protocol_id"], parameters=CONFIG,
                     environment=str(EVIDENCE / "environment_validation.json"),
                     code=outputs(sorted((ROOT / "code").glob("*.py"))))
        for key in ("ended_at_jst", "error", "output_assets"):
            entry.pop(key, None)
    entry.update(status=status, **extra)
    if status != "in_progress":
        entry["ended_at_jst"] = now()
    dump(STATE, state)

def snapshot():
    return {p: p.stat().st_mtime_ns for folder in (TABLES, PREDS, EVIDENCE, ROOT / "figures")
            for p in folder.rglob("*") if p.is_file()
            and not p.name.endswith((".tmp", ".log")) and p.name != ".DS_Store"}

@contextmanager
def step(number):
    start = time.perf_counter()
    cpu_start = time.process_time()
    before = snapshot()
    record(number, "in_progress")
    try:
        meta = {}
        yield meta
    except BaseException as exc:
        record(number, "error", error=f"{type(exc).__name__}: {exc}", operational_validation="FAIL")
        raise
    after = snapshot()
    changed = sorted(p for p in after if before.get(p) != after[p])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record(number, "operationally_verified", output_assets=outputs(changed),
           wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start,
           peak_process_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
           operational_validation="PASS", scientific_assessment="See REV-02 integration", **meta)

def environment():
    modules = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "matplotlib"):
        try:
            m = importlib.import_module(name)
            modules[name] = {"version": m.__version__, "path": m.__file__}
        except ImportError as e:
            modules[name] = {"available": False, "reason": str(e)}
    dump(EVIDENCE / "environment_validation.json", {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": modules, "start_free_bytes": shutil.disk_usage(ROOT).free,
        "processor": "CPU", "math_threads": {k: os.getenv(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]},
        "optional_dependency_policy": "scikit-learn unnecessary for the audited NumPy dual solver and PyTorch MLP",
        "network": "Package installation only; analyses use local assets and model libraries are offline",
    })

def check_hashes():
    rows = read_tsv(CORE / "manifests/core_v1.0.0_members.tsv")
    for r in rows:
        p = CORE / r["member"]
        assert p.is_file() and p.stat().st_size == int(r["bytes"]) and sha(p) == r["sha256"], str(p)
    assert Counter(r["type"] for r in rows)["prediction"] == 576
    for n in ("sample_metadata.csv", "common_genes.txt", "oof_folds.csv", "loco_folds.csv",
              "main_true_variable_genes.txt", "input_depth_common_target_genes.txt"):
        assert sha(REPO / "metadata" / n) == sha(CORE / "metadata" / n), n
    return len(rows)

def align(frame, column, order, key):
    assert len(frame) == len(order) and frame[key].is_unique
    series = frame.set_index(key)[column].reindex(order)
    arr = series.to_numpy(float)
    assert np.isfinite(arr).all() and (arr >= 0).all()
    return arr

class Dataset:
    """Load gene-keyed immutable assets and derive the predeclared views."""
    def __init__(self):
        self.meta = pd.read_csv(CORE / "metadata/sample_metadata.csv")
        self.ids = self.meta.sample_id.tolist()
        self.genes = (CORE / "metadata/common_genes.txt").read_text().splitlines()
        self.gene_pos = {g:i for i,g in enumerate(self.genes)}
        self.pos = {s:i for i,s in enumerate(self.ids)}
        self.cond = self.meta.cell_type.to_numpy()
        self.rep = self.meta.rep.to_numpy()
        assert len(self.genes) == len(self.gene_pos) == 24410 and len(self.ids) == len(self.pos) == 24
        self.truth_raw = np.stack([align(pd.read_csv(CORE / "inputs/full" / f"{s}_full.csv"), "Expression", self.genes, "Gene") for s in self.ids])
        self.truth = np.log1p(self.truth_raw)
        self.ranked = {}
        self.present = {}
        self.x = {}
        for n in DEPTHS + [3000]:
            values = np.zeros_like(self.truth)
            seen = np.zeros(values.shape, bool)
            ranks = []
            for i, s in enumerate(self.ids):
                frame = pd.read_csv(CORE / "inputs/topN" / f"{s}_top{n}.csv")
                ix = np.array([self.gene_pos[g] for g in frame.Gene], int)
                assert len(ix) == n and len(set(ix)) == n and np.max(np.abs(self.truth_raw[i, ix] - frame.Expression)) <= 1e-8
                ranks.append(ix)
                seen[i, ix] = True
                values[i, ix] = np.log1p(frame.Expression.to_numpy(float))
            self.ranked[n], self.present[n], self.x[n] = ranks, seen, values
        self.splits = {}
        for mode, filename, field in [("OOF", "oof_folds.csv", "fold"), ("LOCO", "loco_folds.csv", "heldout_condition")]:
            frame = pd.read_csv(CORE / "metadata" / filename)
            splits = []
            for fold, g in frame.groupby(field, sort=False):
                train = np.array([i for i,s in enumerate(self.ids) if s in set(g[g.partition == "train"].sample_id)])
                test = np.array([i for i,s in enumerate(self.ids) if s in set(g[g.partition == "test"].sample_id)])
                labels = self.rep if mode == "OOF" else self.cond
                assert not set(train)&set(test) and len(train)+len(test)==24
                assert np.array_equal(test, np.flatnonzero(labels == fold))
                splits.append((str(fold),train,test))
            assert sorted(np.concatenate([t for _,_,t in splits]).tolist())==list(range(24))
            self.splits[mode]=splits
        fixed = ~self.present[1000].any(axis=0)
        var = self.truth.std(axis=0, ddof=1)>0
        main = np.isin(self.genes,(CORE/"metadata/main_true_variable_genes.txt").read_text().splitlines())
        depth = np.isin(self.genes,(CORE/"metadata/input_depth_common_target_genes.txt").read_text().splitlines())
        assert fixed.sum()==23098 and main.sum()==6951 and depth.sum()==5605
        assert np.array_equal(fixed&var,main) and np.array_equal(~self.present[2000].any(axis=0)&var,depth)
        self.target = {"fixed23098":fixed, "variable6951":main, "common5605":depth, "bridge6951":main}
        self.load_formal()

    def load_formal(self):
        main, depth = {}, {}
        jobs = {int(r["job_index"]): r for r in read_tsv(CORE / "configs/input_depth_jobs.tsv")}
        issues = {"aligned_cells": 0, "max_truth_absolute_difference": 0.0, "max_truth_scaled_difference": 0.0}
        paths = read_tsv(CORE / "manifests/core_v1.0.0_members.tsv")
        for row in paths:
            if row["type"]!="prediction":
                continue
            path = CORE / row["member"]
            parts = Path(row["member"]).parts
            if parts[0]=="predictions":
                _, family, seed_folder, _ = parts
                mode = "OOF" if family=="condition_aware_oof" else "LOCO"
                seed = int(seed_folder.split("_")[0].removeprefix("seed"))
                out = main.setdefault((mode,seed),np.full(self.truth.shape,np.nan))
                sid=path.stem
            else:
                job=jobs[int(parts[2].removeprefix("job"))]
                n, seed, rep = (int(job[k]) for k in ("topn","seed_log1p","heldout_rep"))
                assert int(parts[1].removeprefix("top"))==n
                sid=path.name.split("_pred_vs_true_")[0]
                assert self.rep[self.pos[sid]]==rep
                out=depth.setdefault((n,seed),np.full(self.truth.shape,np.nan))
            i=self.pos[sid]
            assert np.isnan(out[i]).all()
            f=pd.read_csv(path,usecols=["gene","raw_true","raw_pred_wo_overwrite"])
            truth=align(f,"raw_true",self.genes,"gene")
            diff=np.abs(truth-self.truth_raw[i])
            scaled=diff/np.maximum(1,self.truth_raw[i])
            assert np.max(scaled)<2e-7, (path.name,float(np.max(scaled)))
            issues["aligned_cells"]+=len(truth)
            issues["max_truth_absolute_difference"]=max(issues["max_truth_absolute_difference"],float(diff.max()))
            issues["max_truth_scaled_difference"]=max(issues["max_truth_scaled_difference"],float(scaled.max()))
            out[i]=align(f,"raw_pred_wo_overwrite",self.genes,"gene")
        assert len(main)==6 and len(depth)==18
        assert all(np.isfinite(x).all() for x in [*main.values(),*depth.values()])
        self.formal_raw, self.depth_raw = main,depth
        self.formal={k:np.log1p(v) for k,v in main.items()}
        self.depth={k:np.log1p(v) for k,v in depth.items()}
        self.input_truth_checks=issues

    def load_token_mask(self):
        names = ("MLM-re_token_dictionary_v1_GeneSymbol_to_EnsemblID.pkl","MLM-re_token_dictionary_v1.pkl")
        receipt={r["remote_relative_path"]:r["local_sha256"] for r in read_tsv(REV/"evidence/P0_evidence.verified.tsv")}
        dictionaries=[]
        for n in names:
            path=GENKAI/"pkl_data"/n
            assert sha(path)==receipt[f"pkl_data/{n}"]
            with path.open("rb") as stream:
                dictionaries.append(pickle.load(stream))
        sym,tok=dictionaries
        return np.array([str(sym.get(g,g)) in tok for g in self.genes])

def split_features(d,n,train,test,matched=False):
    full = d.x[n]
    sel = d.present[n][train].any(axis=0)
    if matched:
        sel &= d.tokenizable
    ix=np.flatnonzero(sel)
    a,b=full[np.ix_(train,ix)],full[np.ix_(test,ix)]
    mu,sd=a.mean(axis=0),a.std(axis=0)
    keep=sd>1e-12
    assert keep.any()
    return (a[:,keep]-mu[keep])/sd[keep], (b[:,keep]-mu[keep])/sd[keep], ix[keep]

def inner_splits(d, mode, outer):
    labels=d.rep if mode=="OOF" else d.cond
    values=labels[outer]
    return [(str(label),outer[values!=label],outer[values==label]) for label in sorted(set(values))]

def pearson(a,b,axis):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    ac=a-a.mean(axis=axis,keepdims=True)
    bc=b-b.mean(axis=axis,keepdims=True)
    den=np.sqrt((ac*ac).sum(axis=axis)*(bc*bc).sum(axis=axis))
    valid=(a.max(axis=axis)>a.min(axis=axis))&(b.max(axis=axis)>b.min(axis=axis))&(den>0)
    return np.clip(np.divide((ac*bc).sum(axis=axis),den,out=np.full(np.shape(den),np.nan),where=valid),-1,1)

def metrics(a,b,axis):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    diff=b-a
    mse=(diff**2).mean(axis=axis)
    var=a.var(axis=axis)
    valid=(a.max(axis=axis)>a.min(axis=axis))&(var>0)
    r2=1-np.divide(mse,var,out=np.full(np.shape(var),np.nan),where=valid)
    return dict(pearson=pearson(a,b,axis),spearman=pearson(rankdata(a,axis=axis),rankdata(b,axis=axis),axis),
                mae=np.abs(diff).mean(axis=axis),rmse=np.sqrt(mse),r2=r2)

def amplitude(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    va=np.sum((a-a.mean())**2)
    norm=np.linalg.norm(a)
    return dict(slope=float((a-a.mean())@(b-b.mean())/va) if va>0 else np.nan,
                amplitude_ratio=float(np.linalg.norm(b)/norm) if norm>0 else np.nan)

def save_df(name, data):
    frame=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    path=TABLES/name
    opts={"compression":{"method":"gzip","mtime":0}} if name.endswith(".gz") else {}
    frame.to_csv(path,index=False,float_format="%.12g",**opts)
    return path
