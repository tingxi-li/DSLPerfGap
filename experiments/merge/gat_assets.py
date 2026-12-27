"""P. Cora / public GAT parameters / installed PyG paths. CPU prep only."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

from .build import CACHE,HERE
from .design import read
from .snap_sources import digest
from .stats import write_csv

PLAN="af6abf468a772cc055bec88c52e4d6f51b7c37e3"
CARD="d5cc73e38fc168a0ffbc543ee0e9ba97d2ceac1c"
ROOT=CACHE/"gat"
INDEX=HERE/"gat_assets.csv"
GEO=("index.py","nn/conv/gat_conv.py","nn/conv/message_passing.py","nn/conv/collect.jinja",
     "nn/conv/edge_updater.jinja","nn/conv/propagate.jinja","utils/_softmax.py","utils/_segment.py",
     "utils/_scatter.py","nn/aggr/base.py","nn/aggr/basic.py","io/planetoid.py")


def files():
    for s in ("x","y","tx","ty","allx","ally","graph","test.index"):
        f="ind.cora."+s
        yield "graph",f,f"https://raw.githubusercontent.com/kimiyoung/planetoid/{PLAN}/data/{f}"
    for f in ("README.md","best_model.pt","experiment_summary.json","hyperparameters.json"):
        yield "model",f,f"https://huggingface.co/Anormalmaniac/cora_gat/resolve/{CARD}/{f}"
    for f in GEO:
        yield "library",f,"https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/"+f


def check():
    rows=read(INDEX)
    for q,w in zip(rows,files(),strict=True):
        assert tuple(q[x] for x in ("group","file","url"))==w
        assert len(q["sha256"])==64 and int(q["size"])>0
    return rows


def validate(record=False,fetch=False):
    import torch_geometric as pyg
    assert pyg.__version__=="2.7.0"
    assert not pyg.typing.WITH_TORCH_SCATTER and not pyg.typing.WITH_PYG_LIB
    library=Path(pyg.__file__).parent
    result=[]
    for group,name,url in files():
        path=(library if group=="library" else ROOT)/name
        if not path.exists() and fetch and group!="library":
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=str(path)+".part"
            subprocess.run(["curl","-fsSL","--retry","4",url,"-o",tmp],check=True)
            Path(tmp).replace(path)
        result.append(dict(group=group,file=name,url=url,sha256=digest(path.read_bytes()),
                           size=str(path.stat().st_size)))
    if record:
        write_csv(INDEX,result)
    assert check()==result
    return digest(INDEX.read_bytes())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    print("P",validate(p.parse_args().record,True))
