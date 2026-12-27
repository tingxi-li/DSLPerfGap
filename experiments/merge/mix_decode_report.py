"""Independent LMDeploy mixed-order deployment using the original screen."""
from argparse import ArgumentParser
from pathlib import Path

from . import mix_decode_design as design
from .backend_check import accuracy,decode,expect
from .backend_source import records
from .build import RESULTS
from .design import read
from .graph_report import ROOT
from .mix_report import analyze,preflight
from .stats import data


def check(m,x):
    assert m=="q3"
    for label in ("reference","pair"):
        accuracy(x[label],"full")
    return (x["pair"]["valid"] and x["reference"]["valid"] and x["replay"] and
            (x["arm"]=="new" or x["pair"]["exact"]))


def inspect(folder,r):
    z=data(folder/f"q3-{r}.jsonl.gz")
    assert z[1]["params"]==design.GRID and z[1]["source"]==records()
    for t in z:
        if t["kind"]=="setup":
            q=design.GRID[t["endpoint"]]
            assert decode(t["plan"])==expect(q,"full",t["arm"])


def main(root=RESULTS,dest=ROOT):
    for r in range(3):
        inspect(root/"mix_decode",r)
    assert read(design.PRED)==[{k:str(v) for k,v in row.items()} for row in design.prior(root)]
    analyze(root,dest,"mix_decode",design,check)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    path=cli.parse_args().smoke
    if path:
        inspect(path,0)
        preflight(path,design,check)
    else:
        main()
