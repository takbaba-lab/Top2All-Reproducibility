"""Evaluate frozen models, expression strata, retrieval, and biology."""
from collections import defaultdict
from itertools import combinations
import warnings
from common import *

KS=(1,3,5)
MAIN_V4=GENKAI/"output/paper_benchmark_clean24410_v4_aligned"
REPLAY=MAIN_V4/"evaluation_candidate_hotfix_001/main_evaluation"
BIO={
    "Sham female - Sham male":{"Control_female":1,"Control_male":-1},
    "Ovx DHT - Ovx Oil":{"Ovx_DHT":1,"Ovx_Oil":-1},
    "Cas DHT - Cas Oil":{"Cas_DHT":1,"Cas_Oil":-1},
    "Ovx E2 - Ovx Oil":{"Ovx_E2":1,"Ovx_Oil":-1},
    "Cas E2 - Cas Oil":{"Cas_E2":1,"Cas_Oil":-1},
    "DHT female - male response":{"Ovx_DHT":1,"Ovx_Oil":-1,"Cas_DHT":-1,"Cas_Oil":1},
    "E2 female - male response":{"Ovx_E2":1,"Ovx_Oil":-1,"Cas_E2":-1,"Cas_Oil":1},
}
RELATED={
    "Control_female":"Control_male","Control_male":"Control_female",
    **{f"{a}_{t}":f"{b}_{t}" for a,b in (("Ovx","Cas"),("Cas","Ovx")) for t in ("Oil","DHT","E2")},
}

def sex(condition):
    return "female" if condition.startswith("Ovx") or condition=="Control_female" else "male"

def treatment(condition):
    return "Sham" if condition.startswith("Control") else condition.split("_")[1]

def relationship(a,b):
    if a==b: return "held-out condition"
    if RELATED[a]==b: return "opposite sex, same treatment"
    if sex(a)==sex(b): return "same sex, different treatment"
    return "opposite sex, different treatment"

def safe_median(values):
    values=np.asarray(values,float)
    subset=values[np.isfinite(values)]
    return np.median(subset) if subset.size else np.nan

def details(values, ids, key, context):
    const={k:v for k,v in context.items()}
    return pd.DataFrame({**const,key:ids,**values})

def summarize(values, context):
    length=len(next(iter(values.values())))
    return [dict(**context,metric=k,median=safe_median(v),mean=np.nanmean(v) if np.isfinite(v).any() else np.nan,
                 n_total=length,n_valid=int(np.isfinite(v).sum())) for k,v in values.items()]

def load_new(d):
    all_fits={}
    for m in ("ridge","mlp"):
        for r in pd.read_csv(TABLES/f"{m}_prediction_manifest.csv").to_dict("records"):
            p=ROOT/r["path"]
            assert sha(p)==r["sha256"]
            with np.load(p) as a:
                assert a["sample_ids"].tolist()==d.ids and str(a["gene_order_sha256"])==sha(CORE/"metadata/common_genes.txt")
                all_fits[(r["method"],r["design"],int(r["topn"]),int(r["seed"]))]=a["prediction"]
    return all_fits

def references(d,mode,n):
    names=["GlobalMean",*(["SameConditionMean"] if mode=="OOF" else []),*(f"kNN{k}" for k in KS)]
    out={m:np.full(d.truth.shape,np.nan) for m in names}
    records=[]
    for fold,tr,te in d.splits[mode]:
        features=np.flatnonzero(d.present[n][tr].any(axis=0))
        fit=d.x[n][np.ix_(tr,features)]
        hold=d.x[n][np.ix_(te,features)]
        mean,std=fit.mean(0),fit.std(0)
        if mode=="OOF":
            std=np.where(std<1e-12,1,std)
        else:
            keep=std>1e-12
            fit,hold,mean,std=fit[:,keep],hold[:,keep],mean[keep],std[keep]
        fit,hold=(fit-mean)/std,(hold-mean)/std
        distance=np.sqrt(((hold[:,None,:]-fit[None,:,:])**2).mean(2))
        out["GlobalMean"][te]=d.truth[tr].mean(0)
        for row,i in enumerate(te):
            if mode=="OOF":
                cond_tr=tr[d.cond[tr]==d.cond[i]]
                assert len(cond_tr)==2
                out["SameConditionMean"][i]=d.truth[cond_tr].mean(0)
            neighbors=sorted(range(len(tr)),key=lambda j:(distance[row,j],d.ids[tr[j]]))
            for rank,j in enumerate(neighbors,1):
                neighbor=tr[j]
                records.append(dict(design=mode,topn=n,fold=fold,test_sample=d.ids[i],test_condition=d.cond[i],
                                   rank=rank,neighbor_sample=d.ids[neighbor],neighbor_condition=d.cond[neighbor],
                                   distance=distance[row,j],relationship=relationship(d.cond[i],d.cond[neighbor])))
            for k in KS:
                out[f"kNN{k}"][i]=d.truth[tr[neighbors[:k]]].mean(0)
    assert all(np.isfinite(a).all() for a in out.values())
    return out,pd.DataFrame(records)

def predictions(d,new):
    main={}
    refs={}
    neighbor={}
    for mode in ("OOF","LOCO"):
        ref,nn=references(d,mode,1000)
        refs[(mode,1000)]=ref
        neighbor[mode]=nn
        main.update({(mode,m,0): a for m,a in ref.items()})
        for seed in SEEDS:
            main[(mode,"Top2All",seed)]=d.formal[mode,seed]
            main[(mode,"MLP",seed)]=new["MLP",mode,1000,seed]
            if mode=="OOF":
                main[(mode,"Top2AllNoLabel",seed)]=d.depth[1000,seed]
        for m in ("Ridge","RidgeMatched"):
            main[(mode,m,0)]=new[m,mode,1000,0]
    return main,refs,neighbor

def verify_original(d,main,neighbor):
    seed=42
    fixed=d.target["fixed23098"]
    variable=d.target["variable6951"]
    release=pd.read_csv(REPO/"source_data/Figure2/numerical_sources/fig2bc_genewise_true_variable.csv")
    outcome=[]
    for m in ("Top2All","GlobalMean","SameConditionMean"):
        values=metrics(d.truth[:,variable],main[("OOF",m,seed if m=="Top2All" else 0)][:,variable],axis=0)
        original=release[release.method==m].set_index("gene").reindex(np.asarray(d.genes)[variable])
        error=float(np.nanmax(np.abs(values["pearson"]-original.pearson.to_numpy())))
        assert error < 2e-6,(m,error)
        outcome.append(dict(comparison=m+" released OOF gene Pearson",rows=len(original),max_difference=error))
    oof=pd.read_csv(REPLAY/"stress_test_foldlocal_hidden/strict_knn_neighbors.csv")
    merged=oof.merge(neighbor["OOF"],on=["test_sample","rank"],suffixes=("_old","_new"))
    assert len(merged)==384 and (merged.neighbor_sample_old==merged.neighbor_sample_new).all()
    err=float(np.max(np.abs(merged.distance_old-merged.distance_new)))
    assert err<1e-9,err
    outcome.append(dict(comparison="OOF all ranked neighbors",rows=len(merged),max_difference=err))
    lookup=neighbor["LOCO"].set_index(["test_sample","rank"])
    for sa in SEEDS:
        sb=sa+1192
        path=REPLAY/f"loco/seed_log1p{sa}_scale{sb}/centroid_baselines/knn_neighbors_by_test_sample.csv"
        matches=pd.read_csv(path)
        err=0
        for r in matches.itertuples():
            ns=r.nearest_training_samples.split(";")
            distances=list(map(float,r.nearest_distances.split(";")))
            assert len(ns)==len(distances)==r.k
            for k,(n,dist) in enumerate(zip(ns,distances),1):
                current=lookup.loc[r.test_sample,k]
                assert current.neighbor_sample==n
                err=max(err,abs(current.distance-dist))
        assert len(matches)==72 and err<=5.1e-6,err
        outcome.append(dict(comparison=f"LOCO neighbors seed {sa}",rows=len(matches),max_difference=err))
    official=pd.read_csv(REPO/"source_data/FigureS3/numerical_sources/input_depth_metrics.tsv",sep="\t")
    errors=[]
    for n in DEPTHS:
        for s in SEEDS:
            actual=safe_median(pearson(d.truth[:,d.target["common5605"]],d.depth[n,s][:,d.target["common5605"]],axis=0))
            r=official[(official.pipeline=="Top2All")&(official.topn==n)&(official.seed_log1p==s)
                       &(official.target_set=="primary5605")&(official.metric=="pearson")]
            assert len(r)==1
            errors.append(abs(actual-float(r.value.iloc[0])))
    assert max(errors)<2e-6,max(errors)
    outcome.append(dict(comparison="S3 primary depth median Pearson",rows=len(errors),max_difference=max(errors)))
    save_df("baseline_replay_checks.csv",outcome)

def expression_and_depth(d,new,main,refs,neighbors):
    verify_original(d,main,neighbors)
    fixed,variable=(d.target[k] for k in ("fixed23098","variable6951"))
    genes=np.array(d.genes)
    detect=(d.truth_raw>0).sum(0)
    peak=np.ptp(d.truth_raw,axis=0)
    avg=d.truth_raw.mean(0)
    mean_log=d.truth.mean(0); sd_log=d.truth.std(0,ddof=1)
    types=np.where(detect==0,"all_zero",np.where(peak==0,"constant_nonzero","variable"))
    assert np.array_equal(fixed&(types=="variable"),variable)
    median=np.median(avg[fixed&(detect>0)])
    strata=pd.DataFrame({"gene":genes[fixed],"class":types[fixed],"detection_count":detect[fixed],
                         "mean_curated":avg[fixed],"mean_log1p":mean_log[fixed],"sd_log1p":sd_log[fixed],
                         "passes_relative_mean":(avg[fixed]>=median)})
    save_df("gene_classification.csv.gz",strata)
    save_df("gene_classification_counts.csv",strata.groupby("class").size().reindex(["all_zero","constant_nonzero","variable"],fill_value=0).rename("genes").reset_index())
    dims={}
    for axis,values in (("mean_quartile",mean_log),("sd_quartile",sd_log)):
        ix=np.flatnonzero(variable)
        order=ix[np.lexsort((ix,values[ix]))]
        label=np.zeros(len(genes),int)
        for q,index in enumerate(np.array_split(order,4),1):
            label[index]=q
        dims[axis]=label
    dims["detection_count_bin"]=np.digitize(detect,[6,12,18])+1
    strata["mean_quartile"]=dims["mean_quartile"][fixed]
    strata["sd_quartile"]=dims["sd_quartile"][fixed]
    strata["detection_count_bin"]=dims["detection_count_bin"][fixed]
    save_df("expression_strata_membership.csv.gz",strata)
    conditions={"fixed23098":fixed,"variable6951":variable,"expressed_any":fixed&(detect>0),
                "detection_ge6":fixed&(detect>=6),"relative_mean_ge_positive_median":fixed&(avg>=median)}
    score_details=[]; sample_details=[]; summary=[]; strata_scores=[]; residual=[]; residual_tables=[]
    nlookup={"OOF":{int(k):(tr,te) for k,tr,te in d.splits["OOF"]}}
    residual_anchor=np.empty(d.truth.shape)
    for i in range(len(d.ids)):
        tr,_=nlookup["OOF"][d.rep[i]]
        residual_anchor[i]=d.truth[tr[d.cond[tr]==d.cond[i]]].mean(0)
    for (mode,m,s),estimate in main.items():
        identity=dict(design=mode,method=m,seed=s,topn=1000)
        for label,mask in conditions.items():
            u=metrics(d.truth[:,mask],estimate[:,mask],axis=1)
            c=dict(**identity,target=label,unit="sample",n_genes=int(mask.sum()))
            sample_details.append(details(u,d.ids,"sample_id",c))
            summary.extend(summarize(u,c))
        v=metrics(d.truth[:,fixed],estimate[:,fixed],axis=0)
        for label,mask in [("fixed23098",fixed),("variable6951",variable)]:
            sel=mask[fixed]
            data={k:a[sel] for k,a in v.items()}
            context=dict(**identity,target=label,unit="gene",n_genes=int(mask.sum()))
            summary.extend(summarize(data, context))
            if label=="fixed23098":
                score_details.append(details(data,genes[mask],"gene",context))
        if mode=="OOF":
            for axis,dim in list(dims.items())+[("mean_x_sd", 10*dims["mean_quartile"]+dims["sd_quartile"])]:
                for bin_i in sorted(set(dim[variable])):
                    mask=(dim==bin_i)&variable
                    data={k:a[mask[fixed]] for k,a in v.items()}
                    strata_scores.extend(summarize(data,dict(**identity,stratifier=axis,bin=int(bin_i),target="variable6951")))
            yt=(d.truth-residual_anchor)[:,fixed]
            yp=(estimate-residual_anchor)[:,fixed]
            for axis,unit,ids in ((1,"sample",d.ids),(0,"gene",genes[fixed])):
                u=metrics(yt,yp,axis=axis)
                context=dict(**identity,target="fixed23098",unit=unit)
                residual.extend(summarize(u,context))
                if unit=="sample":
                    residual_tables.append(details(u,ids,"sample_id",context))
            residual.append(dict(**identity,target="fixed23098",unit="pooled",metric="amplitude_ratio",
                                 median=amplitude(yt.ravel(),yp.ravel())["amplitude_ratio"],n_total=yt.size,n_valid=yt.size))
    save_df("main_gene_metrics.csv.gz",pd.concat(score_details,ignore_index=True))
    save_df("main_sample_metrics.csv.gz",pd.concat(sample_details,ignore_index=True))
    save_df("main_metric_summary.csv",summary)
    save_df("expression_stratified_summary.csv",strata_scores)
    save_df("oof_residual_summary.csv",residual)
    save_df("oof_residual_sample_metrics.csv",pd.concat(residual_tables,ignore_index=True))
    save_df("expression_filter_definitions.csv",[dict(target=k,genes=int(v.sum()),
            positive_median_mean_cutoff=median if k=="relative_mean_ge_positive_median" else np.nan) for k,v in conditions.items()])
    overlap(d)
    global_artifact(d,main[("OOF","GlobalMean",0)])
    depth_tables(d,new,refs)

def overlap(d):
    records=[]; sizes=[]
    for label,retained in (("nominal",np.ones(len(d.genes),bool)),("tokenizable",d.tokenizable)):
        sets=[set(np.flatnonzero(mask&retained)) for mask in d.present[1000]]
        jacc=np.eye(len(sets))
        for i,j in combinations(range(len(sets)),2):
            shared=len(sets[i]&sets[j]); union=len(sets[i]|sets[j])
            jacc[i,j]=jacc[j,i]=shared/union
            records.append(dict(representation=label,sample_a=d.ids[i],sample_b=d.ids[j],shared=shared,
                shared_fraction_min=shared/min(len(sets[i]),len(sets[j])),jaccard=shared/union,
                within_condition=bool(d.cond[i]==d.cond[j])))
        sizes.append(dict(representation=label,global_intersection=len(set.intersection(*sets)),
                          global_union=len(set.union(*sets)),sample_min=min(map(len,sets)),sample_max=max(map(len,sets))))
        save_df(f"top1000_{label}_jaccard_matrix.csv",pd.DataFrame(jacc,columns=d.ids).assign(sample_id=d.ids)[["sample_id",*d.ids]])
    table=pd.DataFrame(records)
    assert len(table)==552 and len(table[table.representation=="nominal"])==276
    save_df("top1000_overlap_pairwise.csv",table)
    save_df("top1000_overlap_sizes.csv",sizes)
    save_df("top1000_overlap_summary.csv",table.groupby(["representation","within_condition"]).agg(
        pairs=("jaccard","size"),median_shared=("shared","median"),median_overlap=("shared_fraction_min","median"),
        median_jaccard=("jaccard","median"),min_jaccard=("jaccard","min"),max_jaccard=("jaccard","max")).reset_index())

def global_artifact(d,estimate):
    target=d.target["variable6951"]
    truth=d.truth[:,target]
    grand=truth.mean(0)
    folded=np.empty_like(truth)
    replica=np.empty_like(truth)
    for _,tr,te in d.splits["OOF"]:
        fold=truth[te].mean(0)
        folded[te]=fold
        replica[te]=(24*grand-8*fold)/16
    assert np.max(np.abs(replica-estimate[:,target]))<1e-12
    observed=pearson(truth,estimate[:,target],axis=0)
    theoretical=-folded.std(0)/truth.std(0)
    active=np.isfinite(observed)
    assert np.max(np.abs(observed[active]-theoretical[active]))<1e-10
    save_df("globalmean_artifact.csv.gz",pd.DataFrame({"gene":np.asarray(d.genes)[target],"observed_pearson":observed,
        "structural_pearson":theoretical,"observed_prediction_sd":estimate[:,target].std(0),"between_fold_truth_sd":folded.std(0)}))
    dump(EVIDENCE/"globalmean_artifact.json",dict(n_genes=int(target.sum()),finite=int(active.sum()),
        median_gene_pearson=safe_median(observed),max_error=float(np.max(np.abs(observed[active]-theoretical[active]))),
        equation="p_i = grand_mean - (8/16)*(test_fold_mean - grand_mean); r = -SD(repeated test-fold means)/SD(observed values) for nonconstant prediction."))

def depth_tables(d,new,refs):
    summary=[]; gene=[]; sample=[]
    for n in DEPTHS:
        ref=refs[("OOF",1000)] if n==1000 else references(d,"OOF",n)[0]
        models={("Ridge",0):new["Ridge","OOF",n,0],**{(k,0):v for k,v in ref.items()}}
        models.update({("S3_Top2All",seed):d.depth[n,seed] for seed in SEEDS})
        for (m,s),arr in models.items():
            for target in ("common5605","bridge6951") if n<=1000 else ("common5605",):
                mask=d.target[target]
                for axis,units,ids in ((0,"gene",np.array(d.genes)[mask]),(1,"sample",d.ids)):
                    calculated=metrics(d.truth[:,mask],arr[:,mask],axis=axis)
                    context=dict(topn=n,method=m,seed=s,target=target,unit=units,n_genes=int(mask.sum()))
                    summary.extend(summarize(calculated,context))
                    (gene if axis==0 else sample).append(details(calculated,ids,"gene" if axis==0 else "sample_id",context))
    save_df("input_depth_metrics.csv",summary)
    save_df("input_depth_gene_metrics.csv.gz",pd.concat(gene,ignore_index=True))
    save_df("input_depth_sample_metrics.csv.gz",pd.concat(sample,ignore_index=True))

def loco(d,main,neighbors):
    nn=neighbors["LOCO"]
    save_df("loco_neighbors.csv",nn)
    save_df("condition_relationship_matrix.csv",[dict(heldout=a,candidate=b,relationship=relationship(a,b),
            available_train_replicates=0 if a==b else 3) for a in CONDITIONS for b in CONDITIONS])
    fig_data=[]
    for k in KS:
        selected=neighbors["OOF"][neighbors["OOF"]["rank"]<=k]
        observed=float((selected.test_condition==selected.neighbor_condition).mean())
        fig_data.append(dict(k=k,same_condition_fraction=observed,chance=2/16,ceiling=min(2,k)/k,
                             numerator=int((selected.test_condition==selected.neighbor_condition).sum()),denominator=len(selected)))
    check=pd.read_csv(REPO/"source_data/Figure3/Panel_C_condition_fingerprint.csv")
    assert np.allclose([v["same_condition_fraction"] for v in fig_data],check.observed_fraction,rtol=0,atol=1e-12)
    save_df("figure3c_retrieval_ceiling.csv",fig_data)
    rows=[]; details_by_condition=[]
    original=pd.read_csv(REPO/"source_data/Figure5/numerical_sources/fig5c_loco_retrieval_by_condition.csv")
    for (mode,m,s),a in main.items():
        if mode!="LOCO": continue
        for cond,tr,te in d.splits["LOCO"]:
            for name in ("fixed23098","variable6951"):
                mask=d.target[name]
                training=d.truth[np.ix_(tr,mask)].mean(0)
                true=d.truth[np.ix_(te,mask)]
                pred=a[np.ix_(te,mask)]
                shift,true_shift=pred.mean(0)-training,true.mean(0)-training
                sample=metrics(true,pred,axis=1)
                for i,ix in enumerate(te):
                    details_by_condition.append(dict(method=m,seed=s,heldout_condition=cond,target=name,sample_id=d.ids[ix],
                                                **{k:v[i] for k,v in sample.items()}))
                mm=metrics(true_shift,shift,axis=0)
                sd=true_shift.std()
                if name=="fixed23098" and ((m=="Top2All" and s==42) or m in {"kNN1","kNN3","kNN5"}):
                    ref=original[(original.heldout_condition==cond)&(original.method==m)]
                    assert len(ref)==1,np.shape(ref)
                    assert abs(float(mm["pearson"])-float(ref.pearson.iloc[0]))<2e-6,(cond,m,mm["pearson"],ref.pearson.iloc[0])
                rows.append(dict(method=m,seed=s,heldout_condition=cond,target=name,n_genes=mask.sum(),
                                 n_test=len(te),**mm,**amplitude(true_shift,shift),
                                 sd_amplitude_ratio=shift.std()/sd if sd>0 else np.nan,
                                 **{f"sample_{k}_median":safe_median(v) for k,v in sample.items()}))
    save_df("loco_condition_metrics.csv",rows)
    save_df("loco_sample_metrics.csv",details_by_condition)

def contrast_matrix(d,arr,contrast):
    return sum(weight*arr[d.cond==cond].mean(0) for cond,weight in contrast.items())

def biology(d,main):
    defs=[dict(contrast=k,condition=c,weight=v,n_biological=3) for k,x in BIO.items() for c,v in x.items()]
    save_df("sex_steroid_contrast_definitions.csv",defs)
    cite=[
        dict(candidate="NR5A1 adrenal zF direct targets",source="Takahashi et al. 2024; doi:10.1016/j.celrep.2024.113715",
             tissue="Mouse adrenal zona fasciculata",assay="CUT&RUN and expression in Fig. 5",
             identifiers="Gene membership unavailable in preserved files",criteria="Requires original peak-linked candidate definition",
             count="",independent="Binding evidence may be independent; expression-selected set may reuse benchmark",
             status="Deferred"),
        dict(candidate="Androgen-responsive genes",source="Takahashi et al. 2024, Table S2 and source dataset",
             tissue="Mouse adrenal zona fasciculata",assay="CNN RNA-seq",identifiers="No prespecified preserved set",
             criteria="Independent androgen set or label same-dataset definition explicitly",count="",
             independent="Same 24 profiles cannot provide an independent test",status="Deferred"),
        dict(candidate="Glycolytic genes",source="Baba et al. 2014; doi:10.1038/ncomms4634",tissue="Steroidogenic models; check lineage per list",
             assay="NR5A1 binding and depletion",identifiers="Membership not in verified record",criteria="Freeze tissue-qualified source list",
             count="",independent="Potential external source",status="Deferred"),
        dict(candidate="Cholesterol biosynthesis genes",source="Baba et al. 2018; doi:10.1038/s42003-018-0020-z",
             tissue="Steroidogenic cells",assay="NR5A1 biochemical/genomic profiling",identifiers="Membership not in verified record",
             criteria="Freeze tissue-qualified source list",count="",independent="Potential external source",status="Deferred"),
        dict(candidate="Steroidogenic genes",source="Takahashi et al. 2024 figure annotations",tissue="Adrenal zF",
             assay="CNN RNA-seq and marker context",identifiers="No independent frozen panel",criteria="Separate marker panel and unbiased background",
             count="",independent="Unknown for local available candidate",status="Deferred"),
    ]
    save_df("gene_set_provenance.csv",cite)
    rows=[]; profiles=[]; replication=[]
    fixed=d.target["fixed23098"]; variable=d.target["variable6951"]
    for (mode,m,seed),a in main.items():
        if m in {"Top2AllNoLabel","RidgeMatched"}: continue
        for name,c in BIO.items():
            true,pred=contrast_matrix(d,d.truth,c),contrast_matrix(d,a,c)
            profiles.append(pd.DataFrame(dict(design=mode,method=m,seed=seed,contrast=name,gene=np.array(d.genes)[fixed],
                true_contrast=true[fixed],predicted_contrast=pred[fixed],variable_target=variable[fixed])))
            for label,mask in (("fixed23098",fixed),("variable6951",variable)):
                t,p=true[mask],pred[mask]
                sign=np.abs(t)>=.1
                r=dict(**metrics(t,p,axis=0),**amplitude(t,p))
                rows.append(dict(design=mode,method=m,seed=seed,contrast=name,target=label,genes=mask.sum(),
                                 tested_sign_genes=int(sign.sum()),
                                 direction_concordance=(np.sign(t[sign])==np.sign(p[sign])).mean(),**r))
            # Leave one biological sample per contrast group out in matched replicate labels.
            # This is sensitivity to group composition; replicate labels do not imply paired animals.
            for rep in (1,2,3):
                t=sum(w*d.truth[(d.cond==cname)&(d.rep!=rep)].mean(0) for cname,w in c.items())
                p=sum(w*a[(d.cond==cname)&(d.rep!=rep)].mean(0) for cname,w in c.items())
                replication.append(dict(design=mode,method=m,seed=seed,contrast=name,omitted_rep_label=rep,
                    pearson=pearson(t[variable],p[variable],axis=0),mae=np.abs(t[variable]-p[variable]).mean()))
    save_df("sex_steroid_contrasts_gene.csv.gz",pd.concat(profiles,ignore_index=True))
    save_df("sex_steroid_performance.csv",rows)
    save_df("sex_steroid_replication_sensitivity.csv",replication)
