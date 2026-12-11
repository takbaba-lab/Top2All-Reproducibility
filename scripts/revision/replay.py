"""Replay released metrics and publication displays from saved evidence."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def figures(root, output):
    output.mkdir(parents=True, exist_ok=False)
    scripts=Path(__file__).resolve().parent/"figures"
    env=dict(os.environ, TOP2ALL_ARCHIVE_ROOT=str(root), TOP2ALL_REPLAY_OUT=str(output),
             MPLBACKEND="Agg", MPLCONFIGDIR=str(output/".matplotlib"))
    for name in ("plot_original", "plot_figure_6", "plot_figure_7", "plot_supplementary"):
        subprocess.run([sys.executable, str(scripts/(name+".py"))], env=env, check=True)
    subprocess.run([sys.executable, "-c", "from plot_supplementary import checkpoint; checkpoint()"],
                   cwd=scripts, env=env, check=True)
    legacy=("1","4","S1","S2","S3")
    with tempfile.TemporaryDirectory() as tmp:
        scratch=Path(tmp)/"legacy-replay"
        runner=root/"scripts/plotting/reproduce_figures.py"
        # The historical runner draws all eight original figures from source.
        subprocess.run([sys.executable,str(runner),"--out-dir",str(scratch)],env=env,check=True,
                       stdout=subprocess.DEVNULL)
        for figure in legacy:
            logical=f"Figure{figure}"
            shutil.copyfile(scratch/logical/(logical+".pdf"),output/f"Figure_{figure}.pdf")
    print(json.dumps({"regenerated":["1","2","3","4","5","6","7","S1","S2","S3","S4","S5","S6"],
                      "historical_plot_scripts_used":legacy,
                      "preserved_vector_backgrounds":["2","3","5"]}))

def metrics(root):
    import numpy as np
    import pandas as pd
    os.environ["TOP2ALL_ARCHIVE_ROOT"]=str(root)
    sys.path.insert(0,str(Path(__file__).resolve().parent/"cpu"))
    from common import Dataset, metrics as score
    d=Dataset()
    table=pd.read_csv(root/"evaluation/cpu/main_metric_summary.csv",dtype={"seed":str})
    depth=pd.read_csv(root/"evaluation/cpu/input_depth_metrics.csv",dtype={"seed":str})
    detect=(d.truth_raw>0).sum(axis=0)
    fixed=d.target["fixed23098"]
    means=d.truth_raw.mean(axis=0)
    d.target.update(expressed_any=fixed&(detect>0),detection_ge6=fixed&(detect>=6),
                    relative_mean_ge_positive_median=fixed&(means>=np.median(means[fixed&(detect>0)])))
    out=[]
    cases=[(d.formal,table,"Top2All")]
    # Main result tables carry the target, unit and metric denominators.
    for arrays,report,name in cases:
        for (design,seed), array in arrays.items():
            rows=report[(report.design==design)&(report.seed==str(seed))&(report.method==name)]
            assert len(rows), (design,seed)
            for row in rows.itertuples():
                target=d.target[row.target]
                values=score(d.truth[:,target],array[:,target],axis=0 if row.unit=="gene" else 1)[row.metric]
                median=float(np.nanmedian(values))
                assert abs(median-row.median)<5e-9,(design,seed,row.target,row.unit,row.metric,median,row.median)
                out.append(abs(median-row.median))
    depth_rows=0
    if {"method","topn","seed","target","unit","metric","median"}.issubset(depth.columns):
        for (n,seed), array in d.depth_raw.items():
            for row in depth[(depth.method=="S3_Top2All")&(depth.topn==n)&(depth.seed==str(seed))].itertuples():
                target=d.target[row.target]
                values=score(d.truth[:,target],np.log1p(array[:,target]),axis=0 if row.unit=="gene" else 1)[row.metric]
                delta=abs(float(np.nanmedian(values))-row.median)
                assert delta<5e-9,(n,seed,row.target,row.metric,delta)
                depth_rows+=1
                out.append(delta)
    print(json.dumps({"profiles":len(d.ids),"gene_order":len(d.genes),"OOF_folds":len(d.splits["OOF"]),
                      "LOCO_folds":len(d.splits["LOCO"]),"formal_csv_files":576,"main_summary_medians":len(out)-depth_rows,
                      "depth_summary_medians":depth_rows,"max_absolute_difference":max(out),**d.input_truth_checks},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    sub=p.add_subparsers(dest="task",required=True)
    sub.add_parser("metrics")
    sub.add_parser("figures").add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    if args.task=="metrics":
        metrics(args.archive.resolve())
    else:
        figures(args.archive.resolve(),args.output.resolve())

if __name__=="__main__":
    main()
