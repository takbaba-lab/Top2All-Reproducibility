"""Evaluate expression-scale predictions and paired gene-wise uncertainty."""
import warnings
from scipy.stats import wilcoxon
from scipy.special import log_ndtr
from evaluate import *
from scale_cpu import full, scale_arrays

def total_fit(x,y,tr,te):
    xx,yy=np.log1p(x[tr]),np.log1p(y[tr])
    fit=np.linalg.lstsq(np.column_stack([np.ones(len(tr)),xx]),yy,rcond=None)[0]
    return np.maximum(np.expm1(fit[0]+fit[1]*np.log1p(x[te])),0),fit

def scale_analysis(d,receipt):
    y=d.truth_raw.sum(1)
    assert (y>0).all()
    nominal=np.array([d.truth_raw[i,idx].sum() for i,idx in enumerate(d.ranked[1000])])
    # Match the canonical feature arithmetic before log transformation.
    retained=np.array([d.truth_raw[i,idx[d.tokenizable[idx]]].astype(np.float32).sum(dtype=np.float32)
                       for i,idx in enumerate(d.ranked[1000])])
    method_totals={}
    folds=[]
    for mode,splits in d.splits.items():
        for name,totals in (("NominalTopN_OLS",nominal),("RetainedToken_OLS",retained)):
            z=np.empty_like(y)
            for fold,tr,te in splits:
                z[te],fit=total_fit(totals,y,tr,te)
                folds.append(dict(design=mode,baseline=name,fold=fold,intercept=fit[0],slope=fit[1],
                                  train_samples="|".join(d.ids[i] for i in tr),test_samples="|".join(d.ids[i] for i in te)))
            method_totals[(mode,name,0)]=z
        for s in SEEDS:
            method_totals[(mode,"Top2AllFormal",s)]=d.formal_raw[(mode,s)].sum(1)
    save_df("scale_total_baseline_fits.csv",folds)
    try:
        outcome=full(d)
    except (FileNotFoundError, ImportError, RuntimeError, AssertionError) as exc:
        outcome=dict(status="BLOCKED",reason=f"{type(exc).__name__}: {exc}")
    dump(EVIDENCE/"scale_no_scale_status.json",outcome)
    receipt["scale_no_scale"]=outcome
    paired=[]
    if outcome["status"]=="PASS":
        for mode in ("OOF","LOCO"):
            for s in SEEDS:
                arrays=scale_arrays(PREDS/f"ScalePair_{mode}_Top1000_seed{s}.npz")
                method_totals[(mode,"NoScaleCPU",s)]=arrays["pre_scale_linear"].sum(1,dtype=float)
                method_totals[(mode,"ScaleCPU",s)]=arrays["post_scale_linear"].sum(1,dtype=float)
                mask=d.target["variable6951"]
                for target in ("variable6951","fixed23098"):
                    mask=d.target[target]
                    true=d.truth[:,mask]
                    pre=arrays["pre_scale_log1p"][:,mask]
                    post=arrays["post_scale_log1p"][:,mask]
                    for method,estimate in (("NoScaleCPU",pre),("ScaleCPU",post)):
                        for axis,unit in ((0,"gene"),(1,"sample")):
                            paired.extend(summarize(metrics(true,estimate,axis=axis),
                                dict(design=mode,seed=s,method=method,target=target,unit=unit)))
        save_df("scale_no_scale_metric_summary.csv",paired)
    allrows=[]; perf=[]; biological=[]
    for (mode,method,seed),pred in method_totals.items():
        for i,s in enumerate(d.ids):
            allrows.append(dict(design=mode,method=method,seed=seed,sample_id=s,condition=d.cond[i],
                                truth_total=y[i],prediction_total=pred[i],nominal_input_total=nominal[i],
                                retained_input_total=retained[i],relative_error=pred[i]/y[i]-1,
                                absolute_relative_error=abs(pred[i]/y[i]-1)))
        groups=[("Overall",np.ones(len(y),bool))]+[(c,d.cond==c) for c in CONDITIONS]
        for group,keep in groups:
            t,p=y[keep],pred[keep]
            mm=metrics(t,p,axis=0)
            sl=amplitude(t,p)["slope"]
            inv=amplitude(p,t)["slope"]
            perf.append(dict(design=mode,method=method,seed=seed,condition=group,n=len(t),
                **mm,slope_predicted_on_measured=sl,intercept_predicted_on_measured=p.mean()-sl*t.mean(),
                calibration_slope_measured_on_predicted=inv,calibration_intercept_measured_on_predicted=t.mean()-inv*p.mean(),
                mean_relative_error=np.mean(p/t-1),mean_absolute_relative_error=np.mean(abs(p/t-1)),
                median_absolute_relative_error=safe_median(abs(p/t-1))))
        for name,terms in BIO.items():
            if len(terms)!=2:continue
            lhs=next(c for c,w in terms.items() if w==1)
            rhs=next(c for c,w in terms.items() if w==-1)
            yt=y[d.cond==lhs].mean()/y[d.cond==rhs].mean()
            yp=pred[d.cond==lhs].mean()/pred[d.cond==rhs].mean()
            biological.append(dict(design=mode,method=method,seed=seed,contrast=name,n_per_group=3,
                                   measured_ratio=yt,predicted_ratio=yp,ratio_error=yp-yt,
                                   sign_concordant=bool(np.sign(yt-1)==np.sign(yp-1))))
    save_df("scale_total_predictions.csv",allrows)
    save_df("scale_total_metrics.csv",perf)
    save_df("scale_sex_steroid_totals.csv",biological)
    if outcome["status"]=="BLOCKED":
        receipt["limitations"]=["Part A complete; Part B transferred to REV-03 under prespecified CPU stop conditions."]

def measure(y,arr,metric):
    return pearson(y,arr,axis=0) if metric=="pearson" else np.abs(y-arr).mean(axis=0)

def paired_bootstrap(delta, rng, B):
    sims=[]
    for start in range(0,B,100):
        count=min(100,B-start)
        indices=rng.integers(0,len(delta),size=(count,len(delta)),dtype=np.int32)
        sims.extend(np.median(delta[indices],axis=1))
    return np.quantile(sims,[.025,.975])

def calc_pair(a,b,m,random):
    finite=np.isfinite(a)&np.isfinite(b)
    a,b=a[finite],b[finite]
    diff=(a-b) if m=="pearson" else (b-a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        nz=diff!=0
        if nz.any():
            result=wilcoxon(diff,zero_method="wilcox",alternative="two-sided",method="asymptotic")
            ranks=rankdata(np.abs(diff[nz]))
            rb=float(np.sign(diff[nz])@ranks/ranks.sum())
            w,p=float(result.statistic),float(result.pvalue)
            log10_p=float((np.log(2)+log_ndtr(-abs(result.zstatistic)))/np.log(10))
        else:
            w,p,rb,log10_p=0.0,1.0,0.0,0.0
    lo,hi=paired_bootstrap(diff,random,CONFIG["statistics"]["bootstrap"]["B"])
    return dict(first_median=float(np.median(a)),second_median=float(np.median(b)),
        difference_of_medians=float(np.median(a)-np.median(b))*(1 if m=="pearson" else -1),
        median_paired_delta=float(np.median(diff)),wins=int((diff>0).sum()),ties=int((diff==0).sum()),
        n_pairs=len(diff),n_excluded=int((~finite).sum()),n_nonzero=int(nz.sum()),
        rank_biserial=rb,wilcoxon=w,p_value=p,log10_p_value=log10_p,bootstrap_ci_low=float(lo),bootstrap_ci_high=float(hi))

def holm_log10(logp):
    values=np.asarray(logp)
    rank=np.argsort(values)
    adjusted=np.empty_like(values)
    adjusted[rank]=np.minimum(np.maximum.accumulate(values[rank]+np.log10(len(values)-np.arange(len(values)))),0)
    return adjusted

def paired_stats(d,main):
    have_scale=json.loads((EVIDENCE/"scale_no_scale_status.json").read_text())["status"]=="PASS"
    if have_scale:
        for mode in ("OOF","LOCO"):
            for s in SEEDS:
                sdata=scale_arrays(PREDS/f"ScalePair_{mode}_Top1000_seed{s}.npz")
                main[mode,"ScaleCPU",s]=sdata["post_scale_log1p"]
                main[mode,"NoScaleCPU",s]=sdata["pre_scale_log1p"]
    mask=d.target["variable6951"]
    y=d.truth[:,mask]
    sets=[("kNN1","Top2All"),("Ridge","Top2All"),("MLP","Top2All"),("Ridge","kNN1")]
    rng=np.random.default_rng(CONFIG["statistics"]["bootstrap"]["seed"])
    stat=[]; by_seed=[]; influence=[]; condition_labels=[]; gene_deltas=[]
    def get(mode,method,s):
        return main[(mode,method,s) if (mode,method,s) in main else (mode,method,0)][:,mask]
    for mode in ("OOF","LOCO"):
        comparisons=sets.copy()
        if mode=="OOF":comparisons.insert(0,("SameConditionMean","Top2All"))
        if have_scale:comparisons.append(("ScaleCPU","NoScaleCPU"))
        for a,b in comparisons:
            for m in ("pearson","mae"):
                ident=dict(design=mode,first=a,second=b,metric=m,target="variable6951",bootstrap_replicates=5000)
                outputs_a=[measure(y,get(mode,a,s),m) for s in SEEDS]
                outputs_b=[measure(y,get(mode,b,s),m) for s in SEEDS]
                for seed,x1,x2 in zip(SEEDS,outputs_a,outputs_b):
                    good=np.isfinite(x1)&np.isfinite(x2)
                    delta=(x1[good]-x2[good])*(1 if m=="pearson" else -1)
                    by_seed.append(dict(**ident,seed=seed,n_pairs=int(good.sum()),first_median=safe_median(x1[good]),
                                      second_median=safe_median(x2[good]),median_paired_delta=safe_median(delta)))
                aa=np.stack(outputs_a);bb=np.stack(outputs_b)
                valid=np.isfinite(aa)&np.isfinite(bb)
                aa[~valid]=np.nan; bb[~valid]=np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    med_a,med_b=np.nanmedian(aa,axis=0),np.nanmedian(bb,axis=0)
                stat.append(dict(**ident,**calc_pair(med_a,med_b,m,rng)))
                gene_deltas.append(pd.DataFrame(dict(**ident,gene=np.array(d.genes)[mask],
                    first_median_across_matched_seeds=med_a,second_median_across_matched_seeds=med_b,
                    paired_improvement=(med_a-med_b)*(1 if m=="pearson" else -1),
                    finite_seed_pairs=valid.sum(0))))
                for c in CONDITIONS:
                    include=d.cond!=c
                    sa=np.stack([measure(y[include],get(mode,a,s)[include],m) for s in SEEDS])
                    sb=np.stack([measure(y[include],get(mode,b,s)[include],m) for s in SEEDS])
                    good=np.isfinite(sa)&np.isfinite(sb)
                    sa[~good]=np.nan;sb[~good]=np.nan
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore",RuntimeWarning)
                        delta=(np.nanmedian(sa,0)-np.nanmedian(sb,0))*(1 if m=="pearson" else -1)
                    influence.append(dict(**ident,omitted_condition=c,median_paired_delta=safe_median(delta),
                                          n_pairs=int(np.isfinite(delta).sum()),n_samples=int(include.sum())))
    for s in SEEDS:
        for m in ("pearson","mae"):
            a=measure(y,get("OOF","Top2All",s),m); b=measure(y,get("OOF","Top2AllNoLabel",s),m)
            good=np.isfinite(a)&np.isfinite(b)
            delta=(a[good]-b[good])*(1 if m=="pearson" else -1)
            condition_labels.append(dict(seed=s,metric=m,paired_genes=int(good.sum()),aware_median=safe_median(a[good]),
                                        no_label_median=safe_median(b[good]),median_label_advantage=safe_median(delta)))
    tab=pd.DataFrame(stat)
    tab["holm_log10_p_value"]=holm_log10(tab.log10_p_value.to_numpy(float))
    tab["holm_p_value"]=10**tab.holm_log10_p_value
    tab["p_underflow_float64"]=tab.holm_p_value==0
    save_df("paired_method_comparison.csv",tab)
    save_df("paired_gene_differences.csv.gz",pd.concat(gene_deltas,ignore_index=True))
    save_df("paired_comparisons_by_seed.csv",by_seed)
    save_df("paired_condition_influence.csv",influence)
    save_df("condition_label_three_seed_provisional.csv",condition_labels)
