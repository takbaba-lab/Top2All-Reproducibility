"""Render final article PDFs from the immutable Top2All v1.1.0 core archive."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def replay(archive, output, mapping):
    with mapping.open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    numbers={}
    for r in rows:
        old,new=r["released_figure"],r["final_figure"]
        if old in numbers and numbers[old]!=new:
            raise ValueError(f"Inconsistent figure mapping for {old}")
        numbers[old]=new
    if len(numbers)!=13 or len(set(numbers.values()))!=13:
        raise ValueError("The crosswalk must map all 13 figures one to one.")
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="top2all_publication_") as temp:
        historical=Path(temp)/"archived-labels"
        subprocess.run([sys.executable,str(archive/"scripts/revision/replay.py"),"--archive",str(archive),
                        "figures","--output",str(historical)],check=True)
        for old,new in numbers.items():
            shutil.copyfile(historical/f"Figure_{old}.pdf",output/f"Figure_{new}.pdf")

def main():
    repository=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True,help="Extracted Zenodo v1.1.0 core directory")
    parser.add_argument("--output",type=Path,required=True,help="A new output directory")
    parser.add_argument("--mapping",type=Path,default=repository/"PUBLICATION_FIGURE_MAPPING.tsv")
    a=parser.parse_args()
    replay(a.archive.resolve(),a.output.resolve(),a.mapping.resolve())

if __name__=="__main__":
    main()
