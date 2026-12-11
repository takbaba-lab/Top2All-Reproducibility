"""V4 orchestration utilities; no scheduler or training work at import."""
import csv,hashlib,importlib.util,json,sys,re
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing import preprocess
BUNDLE=Path(__file__).resolve().parent
PIPELINE='v4_aligned_fixed1000_v1'
SEEDS=((42,1234),(43,1235),(44,1236))
PROJECT=__import__("os").environ.get("TOP2ALL_PROJECT_ROOT", ".")
DEFAULT_ROOT=PROJECT+'/output/paper_benchmark_clean24410_v4_aligned'
S3_ROOT=PROJECT+'/output/paper_supplement_s3_topn_sensitivity_v1'
FAMILIES={'condition_aware_oof':('train_log1p_oof_clean24410.py','train_scale_head_oof.py','predict_rawaware_fixed_v3.py'), 'no_condition_loco':('train_log1p_loco_nocond_clean24410.py','train_scale_head_loco_nocond.py','predict_rawaware_fixed_v3_loco_nocond.py')}
def require(ok,message):
 if not ok:raise RuntimeError(message)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def write_json(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def write_tsv(path,rows):
 rows=list(rows);require(bool(rows),f'Empty table {path}')
 with Path(path).open('x',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def table(path):
 with Path(path).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
canonical=load_module('v4_canonical_metrics',BUNDLE/'upstream/canonical_baselines.py')
def load_config(path):
 c=json.loads(Path(path).read_text());require(c['pipeline_id']==PIPELINE,'Wrong pipeline');require(c['bundle_root']==str(BUNDLE),'Bundle relocated after preparation; prepare a new root');return c
def metadata(c):return pd.read_csv(Path(c['output_root'])/'inputs/metadata.csv')
def read_truth(c):
 root=Path(c['output_root']);genes=(root/'inputs/common_genes.txt').read_text().splitlines();m=metadata(c).sort_values(['cell_type','rep','sample_id']).reset_index(drop=True)
 raw=np.vstack([canonical.vector_aligned_to_gene_order(p,genes) for p in m.full_file]);require(raw.shape==(24,24410),'Wrong truth shape');require(np.isfinite(raw).all() and (raw>=0).all(),'Bad truth');return genes,m,raw
def make_jobs(meta,root):
 rows=[]
 for family,mode,folds in [('condition_aware_oof','condition_aware',(1,2,3)),('no_condition_loco','no_condition',sorted(meta.cell_type.unique()))]:
  for sa,sb in SEEDS:
   for fold in folds:
    test=(meta.rep==fold) if isinstance(fold,int) else (meta.cell_type==fold)
    part=f'fold{fold}_test_rep{fold}' if isinstance(fold,int) else f'test_{fold}'
    rows.append(dict(job_index=len(rows)+1,model_family=family,condition_mode=mode,seed_log1p=sa,seed_scale=sb,heldout_rep=fold if isinstance(fold,int) else '',heldout_condition=fold if isinstance(fold,str) else '',training_sample_ids='|'.join(meta.loc[~test,'sample_id']),test_sample_ids='|'.join(meta.loc[test,'sample_id']),output_dir=str(Path(root)/'jobs'/family/f'seed_log1p{sa}_scale{sb}'/part)))
 return rows
def jobs(c):
 rows=table(Path(c['output_root'])/'config/job_manifest.tsv');expected=make_jobs(metadata(c),c['output_root']);require(len(rows)==33,'Expected33jobs')
 for r,e in zip(rows,expected):require(r=={k:str(v) for k,v in e.items()},'Manifest ordering/split/path mismatch')
 return rows
def split(row):return row['training_sample_ids'].split('|'),row['test_sample_ids'].split('|')
def verify_assets(c):
 for r in table(Path(c['output_root'])/'config/assets.tsv'):require(sha(r['path'])==r['sha256'],f'Asset changed: {r["path"]}')
def verify_reused(c):
 rs=table(Path(c['output_root'])/'config/reused_s3_artifacts.tsv')
 for r in rs:require(Path(r['source_path']).is_absolute() and sha(r['source_path'])==r['sha256'],f'Reused artifact changed: {r["source_path"]}')
 return rs
def verify_readiness(c):
 root=Path(c['output_root']);ready=json.loads((root/'config/READY.json').read_text());require(ready['status']=='PASS','CPU preflight failed')
 for name,value in ready['config_hashes'].items():require(sha(root/'config'/name)==value,f'Config changed: {name}')
 require(sha(BUNDLE/'preprocessing.py')==ready['preprocessing_sha256'],'Preprocessing changed');jobs(c)
def verify_receipt(value,attempt=None):
 require(value['status']=='PASS','Receipt notPASS')
 require(bool(value['artifacts']),'Empty receipt')
 for r in value['artifacts']:
  p=Path(r['path']);require(attempt is None or p.resolve().is_relative_to(Path(attempt).resolve()),'Artifact outside attempt');require(p.is_file() and sha(p)==r['sha256'],f'Artifact changed: {p}')
def successful_attempt(row):
 found=[]
 for p in sorted((Path(row['output_dir'])/'attempts').glob('attempt*/completion.json')):
  v=json.loads(p.read_text());require(v['job_index']==int(row['job_index']) and v['job']==row,'Wrong receipt identity');verify_receipt(v,p.parent);found.append((p.parent,v))
 require(len(found)<=1,'Multiple successful attempts');return found[0] if found else None
def checkpoint_names(row):
 if row['model_family']=='condition_aware_oof':name=f'zf_gen1_v5_top1000_oof_test_rep{row["heldout_rep"]}_last.pt'
 else:name='zf_gen1_v5_nocond_top1000_loco_test_'+re.sub(r'[^A-Za-z0-9_.-]+','_',row['heldout_condition'])+'_last.pt'
 return name,'scale_head_last.pt'
def model_args(c):
 root=Path(c['output_root']);return ['--geneformer_model_dir',c['model_dir'],'--pkl_dir',c['pkl_dir'],'--sample_metadata_csv',str(root/'inputs/metadata.csv'),'--common_genes_csv',str(root/'inputs/common_genes.txt'),'--topn_dir',c['topn_dir'],'--full_dir',c['full_dir'],'--topn','1000','--device','cuda']
def commands(c,row,attempt):
 attempt=Path(attempt);names=FAMILIES[row['model_family']];ln,sn=checkpoint_names(row);lp=attempt/'training/log1p'/ln;sc=attempt/'training/scale'/sn
 fold=['--heldout_rep',row['heldout_rep']] if row['heldout_rep'] else ['--heldout_condition',row['heldout_condition']]
 filt=['--rep_filter',row['heldout_rep']] if row['heldout_rep'] else ['--condition_filter',row['heldout_condition']]
 args=model_args(c)
 return [('log1p',BUNDLE/'engine'/names[0],args+fold+['--out_ckpt_dir',str(lp.parent),'--seed',row['seed_log1p'],'--epochs','30','--batch_size','4','--max_seq_len','1000','--lr','0.0001','--weight_decay','0.01','--aggregation_mode','mean','--activation_type','softplus','--alpha_weight','0.3','--pos_weight_zero','3.0','--lambda_zero','1.0']),('scale',BUNDLE/'engine'/names[1],args+fold+['--out_scale_dir',str(sc.parent),'--log1p_ckpt',str(lp),'--seed',row['seed_scale'],'--epochs','50','--batch_size','4','--lr','0.0001','--weight_decay','0.0','--eps','0.000001']),('inference',BUNDLE/'engine'/names[2],args+filt+['--out_dir',str(attempt/'prediction'),'--log1p_ckpt',str(lp),'--scale_ckpt',str(sc),'--batch_size','4'])]
