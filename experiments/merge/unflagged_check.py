"""Recheck output gates and compare recorded device launches, offline."""
from .framework_check import signature
from .warper_nodes import difference
from .unflagged_plan import LOG,PRE,DW,ARG,SCAN,MASK,ARMS,scopes


def accepts(p,q,model):
    exact=q["exact"]
    if not q["finite"] or not q["aligned"]:
        return False
    if p==DW:
        if model:
            return q["labels"] and q["relative"]<.002 and q["maximum"]<.02
        return q["scaled"]<=1 and q["relative"]<.0005
    if p==LOG:
        return q["labels"] and q["normal"]<.0001 and q["maximum"]<.0002
    if p==SCAN and not model:
        return q["maximum"]<.00001
    return bool(exact)


def coherent(nodes,m):
    result={}
    for phase in scopes(m):
        group=nodes[phase]
        assert set(group)==set(ARMS)
        for arm,z in group.items():
            assert z and all(not t.get("status") for t in z)
        assert signature(group["old"],True)==signature(group["aa"],True)
        result[phase]=dict(old=len(group["old"]),new=len(group["new"]),
                           same_launch=int(signature(group["old"],True)==signature(group["new"],True)))
    common=set()
    for a in ARMS:
        rest=difference(nodes["full"][a],nodes["local"][a])
        common.add((signature(rest,True),len(rest)))
        if "site" in nodes:
            tail=difference(nodes["local"]["old"],nodes["site"]["old"])
            assert tail and len(nodes["site"][a])>0
            body=difference(nodes["first"][a],tail+nodes["site"][a])
            common.add((signature(body,True),len(body)))
    other,n=common.pop()
    assert not common and n>0
    return dict(background=other,remaining=n,summary=result)
