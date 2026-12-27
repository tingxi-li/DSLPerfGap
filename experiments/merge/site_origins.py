"""Extract launch arguments only. No speedup table or model decision is read."""
from argparse import ArgumentParser
from collections import Counter

from .build import HERE,RESULTS
from .design import read
from .stats import write_csv

TILES=HERE/"site_tiles.csv"
FILTERS=HERE/"site_filters.csv"


def tiles(table=RESULTS/"tables"):
    parts={}
    groups=Counter()
    for q in read(table/"zoo_sites.csv"):
        key=tuple(int(q[k]) for k in ("entry","batch","size","site"))
        meta={k:q[k] for k in ("entry","batch","size","site","node","dtype","width","shape","repeat","out","identity")}
        assert meta==parts.setdefault(key,meta)
        groups[key]+=1
    assert len(parts)==56 and set(groups.values())=={3}
    for k in sorted(parts):
        yield parts[k]


def filters():
    from torchvision.models import mobilenet_v2
    cpu=mobilenet_v2(weights=None).eval()
    slots=[x for x in read(HERE/"unflagged_sites.csv") if x["model"]=="mobile2" and x["width"]=="160"]
    assert len(slots)==17
    for i,v in enumerate(slots):
        assert int(v["index"])==i
        m=cpu.get_submodule(v["name"])
        assert m.groups==int(v["c"])==m.in_channels==m.out_channels
        assert m.bias is None and m.kernel_size==(3,3)
        assert all(x==y for x,y in (m.stride,m.padding,m.dilation))
        yield dict(site=i,name=v["name"],channels=m.in_channels,stride=m.stride[0],pad=m.padding[0],dilation=m.dilation[0])


def sync(file,records,save):
    z=[{k:str(v) for k,v in t.items()} for t in records]
    if save:
        assert not file.exists()
        write_csv(file,z)
    assert read(file)==z
    print(file.name,len(z))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--tiles-only",action="store_true")
    a=cli.parse_args()
    sync(TILES,tiles(),a.save)
    if not a.tiles_only:
        sync(FILTERS,filters(),a.save)
