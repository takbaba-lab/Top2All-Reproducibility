"""Train the preregistered dual ridge and compact MLP on nested folds."""
import argparse
import time
from common import *

def row_ids(d,ix):
    return "|".join(d.ids[i] for i in ix)

def manifest_row(d, method, mode, n, seed, p, arr):
    return dict(method=method, design=mode, topn=n, seed=seed, path=str(p.relative_to(ROOT)),
                sha256=sha(p), bytes=p.stat().st_size, sample_count=arr.shape[0], genes=arr.shape[1],
                precision=str(arr.dtype), space="log1p_curated_nonnegative",
                gene_order_sha256=sha(CORE/"metadata/common_genes.txt"),
                input_manifest_sha256=sha(REV/"evidence/core_members.tsv"), protocol_sha256=sha(PROTOCOL))

def save_prediction(d,method,mode,n,seed,arr):
    assert arr.shape==d.truth.shape and np.isfinite(arr).all() and (arr>=0).all()
    out=PREDS/f"{method}_{mode}_Top{n}_seed{seed}.npz"
    np.savez_compressed(out,prediction=arr,sample_ids=np.array(d.ids),
                       gene_order_sha256=sha(CORE/"metadata/common_genes.txt"))
    return manifest_row(d,method,mode,n,seed,out,arr)

def ridge_predict(x,y,z,alpha):
    target_mean=y.mean(axis=0)
    xc=x-x.mean(axis=0)
    zc=z-x.mean(axis=0)
    scale=x.shape[1]
    gram=(xc@xc.T)/scale
    dual=np.linalg.solve(gram+alpha*np.eye(len(x)),y-target_mean)
    return (zc@xc.T/scale)@dual+target_mean

def ridge_suite(d):
    rng=np.random.default_rng(8)
    x=rng.normal(size=(9,12)); z=rng.normal(size=(4,12)); y=rng.normal(size=(9,7))
    xc=x-x.mean(0); zc=z-x.mean(0); regularizer=.17
    primal=(zc@np.linalg.solve(xc.T@xc+x.shape[1]*regularizer*np.eye(x.shape[1]),xc.T@(y-y.mean(0)))+y.mean(0))
    assert np.allclose(ridge_predict(x,y,z,regularizer),primal,rtol=1e-11,atol=1e-11)
    configs=[("Ridge","OOF",n) for n in DEPTHS]+[("Ridge","LOCO",1000)]
    configs += [("RidgeMatched",mode,1000) for mode in ("OOF","LOCO")]
    scores, selections, preds = [], [], []
    alphas=sorted(CONFIG["ridge"]["alpha"],reverse=True)
    for method,mode,n in configs:
        matched=method=="RidgeMatched"
        output=np.full(d.truth.shape,np.nan)
        for fold,tr,te in d.splits[mode]:
            means={}
            for alpha in alphas:
                tally,total=0.0,0
                for inner,itr,iv in inner_splits(d,mode,tr):
                    assert not set(itr)&set(iv) and not (set(itr)|set(iv))&set(te)
                    x,z,feat=split_features(d,n,itr,iv,matched)
                    estimate=ridge_predict(x,d.truth[itr],z,alpha)
                    trial=((np.maximum(estimate,0)-d.truth[iv])**2).mean(axis=1)
                    tally+=trial.sum(); total+=len(iv)
                    scores.append(dict(method=method,design=mode,topn=n,outer_fold=fold,inner_fold=inner,alpha=alpha,
                        mse=trial.mean(),n_inner_train=len(itr),n_validation=len(iv),features=len(feat),
                        train_samples=row_ids(d,itr),validation_samples=row_ids(d,iv),negative_fraction=(estimate<0).mean()))
                means[alpha]=tally/total
            selected=min(alphas,key=means.get)
            x,z,feat=split_features(d,n,tr,te,matched)
            estimates=ridge_predict(x,d.truth[tr],z,selected)
            output[te]=np.maximum(estimates,0)
            selections.append(dict(method=method,design=mode,topn=n,outer_fold=fold,alpha=selected,
                inner_mse=means[selected],features=len(feat),train_samples=row_ids(d,tr),test_samples=row_ids(d,te),
                feature_index_sha256=hashlib.sha256(np.asarray(feat,dtype="<i4").tobytes()).hexdigest(),
                negative_fraction=(estimates<0).mean()))
        preds.append(save_prediction(d,method,mode,n,0,output))
    save_df("ridge_tuning.csv",scores)
    save_df("ridge_fits.csv",selections)
    save_df("ridge_prediction_manifest.csv",preds)

def torch_setup():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return torch

def fit_mlp(torch,x,y,z,rate,seed,validation=None):
    c=CONFIG["mlp"]
    torch.manual_seed(seed)
    shuffle=torch.Generator().manual_seed(seed+10000)
    x,z=torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(z,dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.float32)
    ymean=y.mean(0)
    centered=y-ymean
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],c["width"]),torch.nn.ReLU(),
                              torch.nn.Linear(c["width"],y.shape[1]))
    nparam=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=c["weight_decay"])
    val=torch.as_tensor(validation,dtype=torch.float32) if validation is not None else None
    history=[]
    for epoch in range(1,c["epochs"]+1):
        total=0.0
        for ix in torch.randperm(len(x),generator=shuffle).split(c["batch"]):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(model(x[ix]),centered[ix])
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(ix)
        with torch.no_grad():
            valid=None if val is None else float(torch.nn.functional.mse_loss((model(z)+ymean).clamp_min(0),val))
        history.append((epoch,total/len(x),valid))
    with torch.no_grad():
        out=(model(z)+ymean).numpy()
    return np.maximum(out,0),history,nparam,float((out<0).mean())

def mlp_suite(d):
    torch=torch_setup()
    c=CONFIG["mlp"]; n=1000
    fold,tr,_=d.splits["OOF"][0]
    _,itr,iv=inner_splits(d,"OOF",tr)[0]
    a,b,_=split_features(d,n,itr,iv)
    t=time.perf_counter()
    result,history,nparam,_=fit_mlp(torch,a,d.truth[itr],b,c["learning_rates"][0],c["tuning_seed"],d.truth[iv])
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert np.isfinite(result).all() and len(history)==c["epochs"]
    dump(EVIDENCE/"mlp_pilot.json",{"status":"PASS","design":"OOF","outer_fold":fold,"inner_train":len(itr),
         "inner_validation":len(iv),"parameters":nparam,"seconds":time.perf_counter()-t,"peak_rss_bytes":rss})
    assert rss < 5*1024**3
    scores,fits,curves,manifest=[],[],[],[]
    for mode,splits in d.splits.items():
        outputs_by_seed={seed:np.full(d.truth.shape,np.nan,dtype=np.float32) for seed in SEEDS}
        for fold,tr,te in splits:
            trial={}
            for lr in c["learning_rates"]:
                total,count=0.0,0
                for inner,itr,iv in inner_splits(d,mode,tr):
                    assert not (set(itr)|set(iv))&set(te) and not set(itr)&set(iv)
                    a,b,f=split_features(d,n,itr,iv)
                    pred,h,param,neg=fit_mlp(torch,a,d.truth[itr],b,lr,c["tuning_seed"],d.truth[iv])
                    mse=((pred-d.truth[iv])**2).mean()
                    total+=mse*len(iv); count+=len(iv)
                    scores.append(dict(design=mode,outer_fold=fold,inner_fold=inner,lr=lr,mse=mse,parameters=param,
                                       features=len(f),train_samples=row_ids(d,itr),validation_samples=row_ids(d,iv),negative_fraction=neg))
                    curves.extend(dict(design=mode,outer_fold=fold,partition="inner",inner_fold=inner,lr=lr,
                        seed=c["tuning_seed"],epoch=e,train_mse=m,validation_mse=v) for e,m,v in h)
                trial[lr]=total/count
            selected=min(c["learning_rates"],key=trial.get)
            a,b,f=split_features(d,n,tr,te)
            print(f"MLP {mode} fold {fold}: training three refits",flush=True)
            for seed in SEEDS:
                pred,h,param,neg=fit_mlp(torch,a,d.truth[tr],b,selected,seed)
                outputs_by_seed[seed][te]=pred
                fits.append(dict(design=mode,outer_fold=fold,lr=selected,inner_mse=trial[selected],seed=seed,
                    parameters=param,features=len(f),feature_index_sha256=hashlib.sha256(np.asarray(f,dtype="<i4").tobytes()).hexdigest(),
                    train_samples=row_ids(d,tr),test_samples=row_ids(d,te),negative_fraction=neg))
                curves.extend(dict(design=mode,outer_fold=fold,partition="outer_refit",inner_fold="",lr=selected,
                    seed=seed,epoch=e,train_mse=m,validation_mse=v) for e,m,v in h)
        for seed,arr in outputs_by_seed.items():
            manifest.append(save_prediction(d,"MLP",mode,n,seed,arr))
    save_df("mlp_tuning.csv",scores)
    save_df("mlp_fits.csv",fits)
    save_df("mlp_training_curves.csv.gz",curves)
    save_df("mlp_prediction_manifest.csv",manifest)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("which",choices=["ridge","mlp"])
    args=parser.parse_args()
    number=1 if args.which=="ridge" else 2
    with step(number) as receipt:
        data=Dataset()
        if number==1:
            data.tokenizable=data.load_token_mask()
            ridge_suite(data)
            receipt["operational_checks"]=["Dual solver matches independent primal solution", "Nested fit excludes outer test"]
        else:
            mlp_suite(data)
            receipt["operational_checks"]=["Pilot passed", "Training/validation split recorded", "All 33 refits complete if no error"]
