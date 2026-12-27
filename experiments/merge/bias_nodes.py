"""Layout and node set checks, independent of GPU libraries."""
from hashlib import sha256
from math import ceil
import json
from .framework_check import signature
from .geometry_check import descriptor
from .framework_design import vector
from .bias_design import LOCAL


def local_checks(c,traces):
    small=traces["cold"]
    assert set(small)==set(traces["eight"])==set(LOCAL)
    for a in LOCAL:
        assert signature(small[a]*8,True)==signature(traces["eight"][a],True)
    d={a:descriptor(small[a]) for a in LOCAL}
    assert d["old"]==d["aa"]
    assert ("GatherCUDAKernel" in d["old"][2])==(c["axis"]==0)
    assert d["new"][1:]==d["grid"][1:]
    size=c["size"]
    g,b,k,_=d["new"]
    v=vector(c["inner"])
    assert f"Li{v}E" in k and "GatherGPUKernel" in k
    assert g==ceil(size/(4*v*b)) and d["grid"][0]==ceil(size/(v*b))
    return d


def target(t):
    name=t.get("kernel","")
    return "GatherGPUKernel" in name or "GatherCUDAKernel" in name


def digest_nodes(seq):
    return sha256(json.dumps(sorted(json.dumps(v,sort_keys=True) for v in seq)).encode()).hexdigest()


def group(nodes):
    relevant=[t for t in nodes if target(t)]
    other=[t for t in nodes if not target(t)]
    return dict(total=len(nodes),target=relevant,other=digest_nodes(other),nontarget=len(other))


def check_assignments(plans,nodes,traces):
    parent=nodes["old"]
    for a,x in nodes.items():
        if a=="native":
            assert not x["target"]
            continue
        expected=[traces[i][tag][0] for i,tag in enumerate(plans[a])]
        assert signature(x["target"],True)==signature(expected,True)
        assert x["other"]==parent["other"] and x["nontarget"]==parent["nontarget"]
    assert parent==nodes["aa"]
