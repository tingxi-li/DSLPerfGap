"""K2c. Selection by architecture and default parameter count only."""
from argparse import ArgumentParser
from functools import lru_cache

from .build import HERE
from .design import read
from .flat_catalog import VERSION
from .graph_report import ROOT,by
from .stats import write_csv

FRAME=HERE/"family_frame.csv"


def select(registry):
    rest=[q for q in registry if int(q["eligible"]) and not int(q["prelim"])]
    assert len(rest)==464 and sum(int(x["hit"]) for x in rest)==53
    members=by(rest,("family",))
    for j,((kind,),group) in enumerate(sorted(by([q for q in rest if int(q["hit"])],("family",)).items())):
        first=min(group,key=lambda x:(int(x["parameters"]),x["arch"]))
        def tag(q,arm):
            return dict(model=f"g{j+1:02d}{arm}",family=kind,arch=q["arch"],index=q["index"],
                        positive=q["hit"],sites=q["distinct"],exposed=q["exposed"],
                        total=q["parameters"],choices=len(group) if arm=="p" else len(members[(kind,)])-len(group))
        yield tag(first,"p")
        neg=[q for q in members[(kind,)] if int(q["hit"])==0]
        if neg:
            same=min(neg,key=lambda x:(abs(int(x["parameters"])-int(first["parameters"])),x["arch"]))
            yield tag(same,"n")


def register(q):
    import timm
    assert timm.__version__==VERSION
    arch=q["arch"]
    cfg=timm.get_pretrained_cfg(arch)
    if cfg.num_classes!=1000:
        assert arch=="tiny_vit_5m_224"
        cfg=timm.get_pretrained_cfg(arch+".in1k")
    assert cfg.num_classes==1000 and cfg.input_size[1]==cfg.input_size[2]
    name=arch+"."+cfg.tag
    assert cfg.hf_hub_id=="timm/"+name or cfg.url.startswith("https://github.com/")
    return dict(**q,checkpoint=name,pixels=cfg.input_size[1],hub=cfg.hf_hub_id or "",
                url="" if cfg.hf_hub_id else cfg.url)


@lru_cache(maxsize=None)
def selected():
    rows=read(FRAME)
    assert len(rows)==21 and sum(int(q["positive"]) for q in rows)==11
    assert len({r["arch"] for r in rows})==len(rows)
    return {r["model"]:r for r in rows}


def validate(dest=ROOT):
    expected=list(select(read(dest/"flat_registry.csv")))
    assert len(expected)==len(selected())
    for row,part in zip(selected().values(),expected,strict=True):
        assert all(str(v)==row[k] for k,v in part.items())
        assert row["checkpoint"].startswith(row["arch"]+".") and bool(row["hub"])!=bool(row["url"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    if args.record:
        write_csv(FRAME,[register(row) for row in select(read(ROOT/"flat_registry.csv"))])
    validate()
