"""Local CPU parity check and same-forward pre/post-scale capture."""
import argparse
import subprocess
import tempfile
import types
from common import *

BUNDLE=GENKAI/"v4_execution_bundle_20261016"
V4=GENKAI/"output/paper_benchmark_clean24410_v4_aligned"
ENGINES={"OOF":BUNDLE/"engine/predict_rawaware_fixed_v3.py",
         "LOCO":BUNDLE/"engine/predict_rawaware_fixed_v3_loco_nocond.py"}
REMOTE="@source/project/"

def monitored_hashes():
    receipts = {}
    for group in ("P0_evidence","P0b_run_dependencies","P1a_primary_checkpoints","P1b_other_main_checkpoints"):
        for r in read_tsv(REV/"evidence"/f"{group}.verified.tsv"):
            receipts[r["remote_relative_path"]]=r["local_sha256"]
    return receipts

def pinned(path,receipt):
    return sha(path)==receipt[path.relative_to(GENKAI).as_posix()]

def make_args(row, path, output, receipt):
    mode="OOF" if row["heldout_rep"] else "LOCO"
    attempt=GENKAI/row["output_dir"].removeprefix(REMOTE)/"attempts/attempt0001"
    log1p,=sorted((attempt/"training/log1p").glob("*_last.pt"))
    scale=attempt/"training/scale/scale_head_last.pt"
    engine=ENGINES[mode]
    assert all(pinned(p,receipt) for p in (log1p,scale,engine))
    args=["--geneformer_model_dir",str(GENKAI/"models/geneformer_base"),
          "--pkl_dir",str(GENKAI/"pkl_data"),"--sample_metadata_csv",str(path),
          "--common_genes_csv",str(V4/"inputs/common_genes.txt"),"--topn_dir",str(CORE/"inputs/topN"),
          "--full_dir",str(CORE/"inputs/full"),"--topn","1000","--log1p_ckpt",str(log1p),"--scale_ckpt",str(scale),
          "--device","cpu","--batch_size","4","--out_dir",str(output)]
    args += ["--rep_filter",row["heldout_rep"]] if mode=="OOF" else ["--condition_filter",row["heldout_condition"]]
    return mode,engine,args,log1p,scale

def metadata(destination):
    frame=pd.read_csv(V4/"inputs/metadata.csv")
    frame.full_file=frame.full_file.map(lambda x: str(CORE/"inputs/full"/Path(x).name))
    for column in frame.columns:
        if column.startswith("top") and column.endswith("_file"):
            frame[column]=frame[column].map(lambda x: str(CORE/"inputs/topN"/Path(x).name))
            assert all(Path(x).is_file() for x in frame[column])
    assert all(Path(x).is_file() for x in frame.full_file)
    frame.to_csv(destination,index=False)

def parity(obs, formal):
    obs, formal=np.asarray(obs, float),np.asarray(formal, float)
    assert obs.shape==formal.shape and (obs>=0).all() and np.isfinite(obs).all()
    delta=np.abs(np.log1p(obs)-np.log1p(formal))
    totals=np.abs(obs.sum(1)/formal.sum(1)-1)
    out=dict(global_mae=float(delta.mean()),max_sample_mae=float(delta.mean(1).max()),
             global_max_abs=float(delta.max()),max_sample_total_rel=float(totals.max()))
    out["passed"]=out["global_mae"]<=.001 and out["max_sample_mae"]<=.002 and out["global_max_abs"]<=.05 and out["max_sample_total_rel"]<=.002
    return out

def smoke():
    d=Dataset()
    recorded=monitored_hashes()
    checked=[V4/"inputs/common_genes.txt",V4/"inputs/metadata.csv",BUNDLE/"common.py",BUNDLE/"preprocessing.py"]
    checked.extend((GENKAI/"models/geneformer_base"/x) for x in ("config.json","pytorch_model.bin","generation_config.json"))
    checked.extend((GENKAI/"pkl_data").glob("*.pkl"))
    assert all(pinned(p,recorded) for p in checked)
    row=read_tsv(V4/"config/job_manifest.tsv")[0]
    with tempfile.TemporaryDirectory(prefix="rev02_scale_smoke_",dir=ROOT) as scratch:
        path=Path(scratch)
        meta=path/"metadata.csv"
        metadata(meta)
        mode,engine,args,log1p,scale=make_args(row,meta,path/"results",recorded)
        before=time.perf_counter()
        try:
            with (EVIDENCE/"canonical_smoke.log").open("w") as log:
                proc=subprocess.run([sys.executable,str(engine),*args],stdout=log,stderr=subprocess.STDOUT,
                                    timeout=300,check=False)
            elapsed=time.perf_counter()-before
            if proc.returncode:
                raise RuntimeError(f"Canonical exit code {proc.returncode}; see canonical_smoke.log")
            ids=row["test_sample_ids"].split("|")
            frames={}
            truths={}
            for path_csv in (path/"results").rglob("*_raw_final.csv"):
                sid=path_csv.name.split("_pred_vs_true_")[0]
                f=pd.read_csv(path_csv)
                frames[sid]=align(f,"raw_pred_wo_overwrite",d.genes,"gene")
                truths[sid]=align(f,"raw_true",d.genes,"gene")
            assert set(frames)==set(ids) and len(ids)==8
            order=[d.pos[i] for i in ids]
            assert np.allclose(np.stack([truths[i] for i in ids]),d.truth_raw[order],rtol=2e-7,atol=1e-7)
            checks=parity(np.stack([frames[i] for i in ids]),d.formal_raw[(mode,42)][order])
            peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            available=shutil.disk_usage(ROOT).free
            estimate=elapsed*33
            passed=checks["passed"] and elapsed<=300 and peak<5*1024**3 and available>5*10**9 and estimate<=3600
            dump(EVIDENCE/"cpu_inference_smoke.json", dict(status="PASS" if passed else "BLOCKED",fold="OOF 1",
                 sample_ids=ids,genes=24410,benchmark=checks,elapsed_seconds=elapsed,peak_child_rss_bytes=peak,
                 estimated_full_seconds=estimate,estimate_basis="33 folds x eight-sample smoke including cold launch",
                 free_bytes=available,engine_sha256=sha(engine),log1p_sha256=sha(log1p),scale_sha256=sha(scale)))
        except (RuntimeError,AssertionError,subprocess.TimeoutExpired) as exc:
            dump(EVIDENCE/"cpu_inference_smoke.json",dict(status="BLOCKED",reason=str(exc),elapsed_seconds=time.perf_counter()-before))

def canonical_module(engine):
    sys.path.insert(0,str(BUNDLE))
    base=importlib.util.spec_from_file_location("rev02_canonical_v4_common",BUNDLE/"common.py")
    orig=importlib.util.module_from_spec(base)
    base.loader.exec_module(orig)
    old=sys.modules["common"]
    sys.modules["common"]=orig
    try:
        module=types.ModuleType(f"rev02_capture_{engine.stem}")
        module.__file__=str(engine)
        sys.modules[module.__name__]=module
        source=engine.read_text()
        target="            raw_pred_wo_overwrite = torch.expm1(log1p_hat) * scale.unsqueeze(1)\n"
        assert source.count(target)==1
        hook="            capture(batch['sample_id'], common_genes, target_raw, log1p_hat, scale, raw_pred_wo_overwrite)\n            continue\n"
        exec(compile(source.replace(target,target+hook),str(engine),"exec"),module.__dict__)
        return module
    finally:
        sys.modules["common"]=old

def scale_arrays(path):
    """Return the five requested numerical views without storage duplication."""
    import torch
    with np.load(path) as file:
        pre_log=file["pre_scale_log1p"]
        factor=file["scale"]
    pre_raw=torch.expm1(torch.from_numpy(pre_log)).numpy()
    post_raw=pre_raw*factor[:,None]
    return dict(pre_scale_log1p=pre_log,pre_scale_linear=pre_raw,scale=factor,
                post_scale_linear=post_raw,post_scale_log1p=np.log1p(post_raw.astype(float)))

def full(d):
    smoke_receipt=json.loads((EVIDENCE/"cpu_inference_smoke.json").read_text())
    if smoke_receipt["status"]!="PASS":
        return {"status":"BLOCKED","reason":"Canonical smoke did not pass"}
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    chain=monitored_hashes()
    modules={key:canonical_module(path) for key,path in ENGINES.items()}
    all_results={}
    checks=[]
    from contextlib import redirect_stdout,redirect_stderr
    before=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rev02_same_forward_",dir=ROOT) as name, (EVIDENCE/"scale_forward.log").open("w") as log:
        loc=Path(name)
        meta=loc/"metadata.csv"
        metadata(meta)
        for row in read_tsv(V4/"config/job_manifest.tsv"):
            mode,engine,args,ckpt,scale_ckpt=make_args(row,meta,loc/f"job{row['job_index']}",chain)
            seed=int(row["seed_log1p"])
            module=modules[mode]
            result={}
            def capture(ids,genes,y,pre,scale,post):
                assert genes==d.genes
                for i,sid in enumerate(ids):
                    assert sid not in result
                    assert np.allclose(y[i].numpy(),d.truth_raw[d.pos[sid]],rtol=2e-7,atol=1e-7)
                    raw=torch.expm1(pre[i])*scale[i]
                    assert torch.allclose(raw,post[i],rtol=5e-7,atol=2e-7)
                    result[sid]=(pre[i].numpy().copy(),float(scale[i]),post[i].numpy().copy())
            module.capture=capture
            original_argv=sys.argv
            sys.argv=[str(engine),*args]
            start=time.perf_counter()
            try:
                with redirect_stdout(log),redirect_stderr(log):
                    module.main()
            finally:
                sys.argv=original_argv
            ids=row["test_sample_ids"].split("|")
            assert set(result)==set(ids)
            ix=[d.pos[s] for s in ids]
            check=parity(np.stack([result[s][2] for s in ids]),d.formal_raw[(mode,seed)][ix])
            checks.append(dict(design=mode,seed=seed,fold=row["heldout_rep"] or row["heldout_condition"],
                               seconds=time.perf_counter()-start,log1p_sha256=chain[ckpt.relative_to(GENKAI).as_posix()],
                               scale_sha256=chain[scale_ckpt.relative_to(GENKAI).as_posix()],**check))
            print(f"Scale forward {mode} seed {seed} job {row['job_index']}: parity {check['passed']}",flush=True)
            if not check["passed"]:
                save_df("scale_forward_parity.csv",checks)
                return dict(status="BLOCKED",reason="CPU/GPU parity gate failed for a full-run fold",
                            folds=len(checks),seconds=time.perf_counter()-before)
            group=all_results.setdefault((mode,seed),{})
            assert not set(group)&set(result)
            group.update({s:(v[0],v[1]) for s,v in result.items()})
            if time.perf_counter()-before>3600 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>5*1024**3:
                save_df("scale_forward_parity.csv",checks)
                return dict(status="BLOCKED",reason="CPU resource gate reached",folds=len(checks))
    assert len(checks)==33
    rows=[]
    for (mode,seed),group in all_results.items():
        assert set(group)==set(d.ids)
        path=PREDS/f"ScalePair_{mode}_Top1000_seed{seed}.npz"
        np.savez_compressed(path,pre_scale_log1p=np.stack([group[s][0] for s in d.ids]),
                            scale=np.array([group[s][1] for s in d.ids],np.float32),sample_ids=np.array(d.ids),
                            gene_order_sha256=sha(CORE/"metadata/common_genes.txt"))
        rows.append(dict(design=mode,seed=seed,path=str(path.relative_to(ROOT)),sha256=sha(path),bytes=path.stat().st_size,
                         representation="pre_scale_log1p and scale; scale_arrays exposes five views"))
    save_df("scale_prediction_manifest.csv",rows)
    save_df("scale_forward_parity.csv",checks)
    return dict(status="PASS",folds=len(checks),seconds=time.perf_counter()-before)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true",required=True)
    parser.parse_args()
    smoke()
