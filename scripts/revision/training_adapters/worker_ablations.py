"""Run one isolated Genkai job using hash-verified, canonical V4 or S3 commands."""
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT=Path(os.environ.get("TOP2ALL_PROJECT_ROOT", "."))
ROOT=Path(__file__).resolve().parents[1]
V4=PROJECT/"output/paper_benchmark_clean24410_v4_aligned"
S3=PROJECT/"output/paper_supplement_s3_topn_sensitivity_v1"
VENV=PROJECT/"venv_top2all/bin/python"
REF=ROOT/"reference"
DEADLINE=datetime(2026,12,4,14,30,tzinfo=ZoneInfo("Asia/Tokyo"))

def now():
    return datetime.now(ZoneInfo("Asia/Tokyo"))

def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()

def put(path,obj):
    target=Path(path)
    tmp=target.with_name(target.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(target)

def table(path,delimiter="\t"):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream,delimiter=delimiter))

def stage(name,args,base,timings,resources):
    begin=time.monotonic()
    env=dict(os.environ,TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",PYTHONUNBUFFERED="1",
             PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
    with (base/"logs"/f"{name}.log").open("x") as log:
        child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    n=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                           "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3)
                    for line in n.stdout.splitlines():
                        tokens=[x.strip() for x in line.split(",")]
                        if len(tokens)==2 and tokens[0]==str(child.pid) and tokens[1].isdigit():
                            resources.append(dict(stage=name,elapsed_seconds=time.monotonic()-begin,memory_mib=int(tokens[1])))
                except (OSError,subprocess.TimeoutExpired):pass
                try:
                    rc=child.wait(timeout=1.5)
                    break
                except subprocess.TimeoutExpired:pass
        except BaseException:
            child.terminate()
            raise
    result=dict(stage=name,elapsed_seconds=time.monotonic()-begin,exit_status=rc,
                peak_sampled_mib=max([r["memory_mib"] for r in resources if r["stage"]==name],default=None))
    timings.append(result)
    put(base/"stage_runtime.json",timings)
    put(base/"gpu_memory_samples.json",resources)
    if rc:raise RuntimeError(f"{name} returned exit {rc}")

def replace_option(args,key,value):
    i=args.index(key)
    args[i+1]=str(value)

def template(mode,fold):
    root=V4/"jobs/condition_aware_oof" if mode=="aware" else S3/"top1000"
    return root/"seed_log1p42_scale1234"/f"fold{fold}_test_rep{fold}"/"attempts/attempt0001"

def commands(job,base):
    mode,fold=job["mode"],job["fold"]
    old=template(mode,fold)
    src=old/"provenance/commands.json"
    cmd=json.loads(src.read_text())
    assert len(cmd)==3 and all(Path(x[0])==VENV for x in cmd)
    for args in cmd:
        for i,text in enumerate(args):
            if text.startswith(str(old)+"/"):
                args[i]=str(base)+text.removeprefix(str(old))
    # Use the same verified V4 data inputs in both arms; the S3 Top1000 copies matched these by SHA.
    if mode=="nocond":
        for args in cmd:
            replace_option(args,"--sample_metadata_csv",V4/"inputs/metadata.csv")
            replace_option(args,"--common_genes_csv",V4/"inputs/common_genes.txt")
            replace_option(args,"--topn_dir",PROJECT/"data/processed/zF_bulk_clean24410/topN")
        replace_option(cmd[0],"--max_seq_len",1000)
        cmd[0] += ["--lr","0.0001","--weight_decay","0.01","--aggregation_mode","mean",
                   "--activation_type","softplus","--alpha_weight","0.3","--pos_weight_zero","3.0","--lambda_zero","1.0"]
        cmd[1] += ["--lr","0.0001","--weight_decay","0.0","--eps","0.000001"]
    replace_option(cmd[0],"--seed",job["seed"])
    replace_option(cmd[1],"--seed",job["scale_seed"])
    if job["group"] in {"G1-random","G1-dropout","G1-tune","G2-last-best"}:
        cmd[0]=[cmd[0][0],str(ROOT/"code"/"adapt_train.py"),job["group"],cmd[0][1],*cmd[0][2:]]
    return old,cmd

def subsets(fold):
    records=table(REF/"oof_folds.csv",delimiter=",")
    train={r["sample_id"] for r in records if int(r["fold"])==fold and r["partition"]=="train"}
    test={r["sample_id"] for r in records if int(r["fold"])==fold and r["partition"]=="test"}
    assert len(train)==16 and len(test)==8 and not train&test
    return train,test

def manifest_checks():
    rows=table(REF/"formal_inputs.tsv")
    for row in rows:
        p=PROJECT/row["relative_path"]
        assert p.resolve().is_relative_to(PROJECT),row
        assert p.is_file() and sha(p)==row["sha256"],str(p)
    return sha(REF/"formal_inputs.tsv")

def predictions(base,test,require_pilot=False,branch=None):
    import numpy as np,pandas as pd
    genes=(V4/"inputs/common_genes.txt").read_text().splitlines()
    assert len(genes)==24410
    selected=set((REF/"target6951.txt").read_text().splitlines())
    sel=np.array([g in selected for g in genes])
    assert sel.sum()==6951
    expected={r["sample_id"]:r for r in table(REF/"pilot_predictions.tsv")}
    files=sorted((base/"prediction"/(branch or "")).rglob("*_raw_final.csv"))
    found={}
    for p in files:
        sample=p.name.split("_pred_vs_true_")[0]
        assert sample in test and sample not in found
        d=pd.read_csv(p,usecols=["gene","raw_true","raw_pred_wo_overwrite"])
        assert d.gene.tolist()==genes and d.gene.is_unique
        t=d.raw_true.to_numpy(float)
        pr=d.raw_pred_wo_overwrite.to_numpy(float)
        assert np.isfinite(t).all() and np.isfinite(pr).all() and (pr>=0).all()
        truth=pd.read_csv(PROJECT/"data/processed/zF_bulk_clean24410/full"/f"{sample}_full.csv")
        aligned=truth.set_index("Gene").reindex(genes).Expression.to_numpy()
        assert np.allclose(t,aligned,rtol=2e-7,atol=5e-8)
        review=dict(sample_id=sample,path=str(p.relative_to(ROOT)),sha256=sha(p),genes=len(genes))
        if require_pilot:
            ref=PROJECT/expected[sample]["relative_path"]
            assert sha(ref)==expected[sample]["sha256"]
            f=pd.read_csv(ref,usecols=["gene","raw_pred_wo_overwrite"])
            assert f.gene.tolist()==genes
            diff=np.abs(np.log1p(pr)-np.log1p(f.raw_pred_wo_overwrite.to_numpy(float)))
            review.update(max_log1p_abs=float(diff.max()),log1p_mae=float(diff.mean()),
                          target6951_mae=float(diff[sel].mean()),max_gene_threshold=.05,
                          mean_threshold=.002)
            assert diff.max()<=.05 and diff.mean()<=.002,review
        found[sample]=review
    assert set(found)==test
    return list(found.values())

def check_training(base,train,test,job):
    train_meta=list((base/"training/log1p").rglob("run_meta.json"))
    scale_meta=list((base/"training/scale").rglob("run_meta.json"))
    inner=job["group"]=="G2-last-best"
    assert len(train_meta)==1 and len(scale_meta)==(2 if inner else 1)
    row=json.loads(train_meta[0].read_text())
    expected=train if not inner else {s for s in train if s.endswith(f"_rep{job['inner_train_rep']}")}
    observed=set(row["train_sample_ids"])
    assert observed==expected and set(row["test_sample_ids"])==test,(observed,expected)
    for path in scale_meta:
        r=json.loads(path.read_text())
        assert set(r["train_sample_ids"])==expected
        assert set(r["test_sample_ids"])==test
        assert int(r["args"]["seed"])==job["scale_seed"]
    assert int(row["args"]["seed"])==job["seed"]
    if inner:
        curve=json.loads((base/"training/log1p/inner_trajectory.json").read_text())
        assert set(curve["train_sample_ids"])==expected and set(curve["test_sample_ids"])==test
        assert set(curve["validation_sample_ids"])==train-expected and len(curve["history"])==30
        chosen=min(curve["history"],key=lambda h:h["validation_loss"])["epoch"]
        assert chosen==curve["best_epoch"] and curve["last_epoch"]==30

def make_branches(base,job,commands):
    import pandas as pd
    if job["group"]!="G2-last-best":
        return [("log1p",commands[0]),("scale",commands[1]),("inference",commands[2])]
    labels=["last","best_inner"]
    stages=[("log1p",commands[0])]
    prepared=pd.read_csv(V4/"inputs/metadata.csv")
    flags=prepared.sample_id.str.endswith((f"_rep{job['inner_train_rep']}",f"_rep{job['fold']}"))
    scale_meta=base/"scale_fit_metadata.csv"
    prepared[flags].to_csv(scale_meta,index=False)
    assert int(flags.sum())==16
    for label in labels:
        scale_cmd=commands[1].copy()
        inf_cmd=commands[2].copy()
        log_path=Path(scale_cmd[scale_cmd.index("--log1p_ckpt")+1])
        selected=log_path if label=="last" else log_path.with_name(log_path.name.replace("_last.pt","_best_inner.pt"))
        scale_path=base/"training/scale"/label
        out=base/"prediction"/label
        scale_path.mkdir()
        out.mkdir()
        replace_option(scale_cmd,"--sample_metadata_csv",scale_meta)
        replace_option(scale_cmd,"--log1p_ckpt",selected)
        replace_option(scale_cmd,"--out_scale_dir",scale_path)
        replace_option(inf_cmd,"--log1p_ckpt",selected)
        replace_option(inf_cmd,"--scale_ckpt",scale_path/"scale_head_last.pt")
        replace_option(inf_cmd,"--out_dir",out)
        stages.extend([(f"{label}_scale",scale_cmd),(f"{label}_inference",inf_cmd)])
    return stages

def training_curves(base):
    line=(base/"logs/log1p.log").read_text()
    pattern=r"===== Epoch (\d+)/\d+ =====\s+train_loss: ([^ ]+) \(MSE=([^,]+), zero=([^)]+)\)"
    rows=[dict(epoch=int(i),loss=float(a),mse=float(b),bce=float(c)) for i,a,b,c in re.findall(pattern,line)]
    assert len(rows)==30 and all(math.isfinite(x["loss"]) for x in rows)
    put(base/"training_curve.json",rows)

def artifact_list(base):
    return [dict(path=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha256=sha(f))
            for f in sorted(base.rglob("*")) if f.is_file() and f.name not in {"completion.json","failure.json"}]

def main():
    job=json.loads((ROOT/"jobs"/f"{sys.argv[1]}.json").read_text())
    assert job["key"]==sys.argv[1]
    base=ROOT/"runs"/job["key"]
    base.mkdir()
    for p in ("training/log1p","training/scale","prediction","logs"):
        (base/p).mkdir(parents=True)
    start=now()
    timings,resources=[],[]
    ident=dict(job=job,pjm_jobid=os.getenv("PJM_JOBID"),started_at_jst=start.isoformat(),hostname=os.uname().nodename)
    try:
        if now().date()!=DEADLINE.date() or (DEADLINE-now()).total_seconds()<job["wall_minutes"]*60+60:
            raise RuntimeError("Insufficient pre-maintenance window for this walltime")
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count()==1,"Expected exactly one assigned CUDA GPU"
        gpu=torch.cuda.get_device_properties(0)
        ident.update(gpu_type=gpu.name,gpu_memory_bytes=gpu.total_memory,torch=torch.__version__,cuda=torch.version.cuda,
                     python=sys.version)
        put(base/"environment.json",ident)
        inp=manifest_checks()
        put(base/"provenance.json",dict(input_manifest_sha256=inp,job_config_sha256=sha(ROOT/"jobs"/f"{job['key']}.json"),
                                      worker_sha256=sha(Path(__file__)),adapter_sha256=sha(ROOT/"code/adapt_train.py")))
        train,test=subsets(job["fold"])
        old,cmd=commands(job,base)
        chain=make_branches(base,job,cmd)
        put(base/"commands.json",chain)
        for label,argv in chain:
            stage(label,argv,base,timings,resources)
        check_training(base,train,test,job)
        training_curves(base)
        if job["group"]=="G2-last-best":
            qc={arm:predictions(base,test,branch=arm) for arm in ("last","best_inner")}
        else:
            qc=predictions(base,test)
        put(base/"prediction_qc.json",qc)
        put(base/"completion.json",dict(**ident,status="PASS",finished_at_jst=now().isoformat(),
            elapsed_seconds=(now()-start).total_seconds(),stages=timings,artifacts=artifact_list(base)))
    except BaseException as e:
        put(base/"failure.json",dict(**ident,status="FAIL",finished_at_jst=now().isoformat(),
          error=f"{type(e).__name__}: {e}",traceback=traceback.format_exc(),stages=timings))
        raise

if __name__=="__main__":
    main()
