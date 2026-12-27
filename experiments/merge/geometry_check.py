"""Launch invariants for the Gather grid and vector substitutions."""
from math import ceil

from .framework_check import signature
from .geometry_design import ARMS,EIGHT


def descriptor(ns):
    x,=ns
    assert x["kind"]==0 and x["kernel"] and x["status"]==0 and x["shared"]>=0
    assert x["block"][1:]==[1,1] and x["grid"][1:]==[1,1]
    g,b=x["grid"][0],x["block"][0]
    assert g>0 and 0<b<=1024
    return (g,b,x["kernel"],x["shared"])


def verify_nodes(c,single,eight):
    assert set(single)==set(ARMS) and set(eight)==set(EIGHT)
    for a in EIGHT:
        assert signature(single[a]*8,True)==signature(eight[a],True)
    d={a:descriptor(single[a]) for a in ARMS}
    assert d["old"]==d["aa"] and d["twin"]==d["new"]
    if c["pr"]==72225:
        assert ("GatherCUDAKernel" in d["old"][2])==bool(c["mode"])
    else:
        assert c["pr"]==72623 and "GatherNdCUDAKernel" in d["old"][2]
    grid,block,kernel,shared=d["twin"]
    scalar=d["scalar"][2]
    assert "Gather" in kernel and ("Li"+str(c["vec"])+"E") in kernel and "Li1E" in scalar
    assert (kernel==scalar)==(c["vec"]==1)
    assert grid==ceil(c["size"]/(4*c["vec"]*block))
    for a in ("grid","plan","previous"):
        assert d[a][2:]==(kernel,shared)
    big=ceil(c["size"]/(c["vec"]*block))
    assert d["grid"][:2]==(big,block)
    assert d["plan"][0]==ceil(c["size"]/(c["vec"]*d["plan"][1]))
    assert d["unit"][0]==ceil(c["size"]/d["unit"][1])
    assert d["scalar"][:2]==d["twin"][:2]
    assert d["both"][:2]==d["previous"][:2]==d["old"][:2]
    assert d["both"][2:]==d["scalar"][2:]==d["unit"][2:]
    return d
