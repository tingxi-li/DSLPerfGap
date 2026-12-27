"""Check that TopK is the only operation exchanged within the recorded computation."""
from collections import Counter
from .framework_check import node_key,signature,validate
from .warper_design import changes,names


def difference(total,items):
    pending=Counter(node_key(t,True) for t in items)
    rest=[]
    for t in total:
        k=node_key(t,True)
        if pending[k]:
            pending[k]-=1
        else:
            rest.append(t)
    assert not +pending
    return rest


def split(traces):
    rest=difference(traces["model"],traces["filter"])
    assert len(rest)>100
    return dict(op=traces["op"],filter=traces["filter"],model_count=len(rest),
                model=signature(rest,True),total=len(traces["model"]))


def check(c,info):
    b,v,k=c["batch"],c["vocab"],c["k"]
    assert set(info)==set(names(k))
    paths={}
    for a,t in info.items():
        assert t["model_count"]==info["native"]["model_count"]>100
        assert len(t["model"])==64 and t["model"]==info["native"]["model"]
        assert t["total"]==len(t["filter"])+t["model_count"]
        assert all(y.get("status",0)==0 for y in t["filter"]+t["op"])
        paths[a]=difference(t["filter"],t["op"])
        assert len(paths[a])>=2
    for a,items in paths.items():
        if a!="40941_set" or k==1:
            assert signature(items,True)==signature(paths["native"],True)
        else:
            extra=difference(items,paths["native"])
            assert extra and any(x["kind"]==0 and "reduce" in x["kernel"].lower() for x in extra)
    for p in changes(k):
        base={a:info[f"{p}_{a}"]["op"] for a in ("old","aa","new")}
        case=dict(pr=p,n=v,m=b,k=k,mode=1)
        validate(case,base)
        if p==40941:
            validate(dict(case,mode=0),dict(base,new=info["40941_set"]["op"]))
            if b==2:
                assert signature(base["new"],True)==signature(info["40941_set"]["op"],True)
        if p==78409:
            assert any("mbtopk" in x.get("kernel","") for x in base["new"])
    return {a:len(t["op"]) for a,t in info.items()}
