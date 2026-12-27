"""Check the provenance and output contract on the complete RPN experiments."""
import re
from .bias_check import check_time
from .bounds_build import validate
from .bounds_nodes import machine
from .build import RESULTS
from .design import read
from .nms_assets import verify
from .proposal_design import (ALL,CASES,LEVELS,LOCAL,PREP,SOURCE,VERSION,limit,requests,
                              schedule,seed,verify_graph)
from .stats import data

def digest(value):
    assert re.fullmatch("[0-9a-f]{64}",value)


def read_header(raw,group,r,smoke,root):
    a,b=raw[:2]
    model,prec=CASES[group]
    assert a["seed"]==seed(group,r,smoke)
    assert b["kind"]=="panel" and b["run"]==r and b["group"]==group and b["smoke"]==smoke
    assert b["source"]==SOURCE and b["torchvision"]==VERSION and (b["model"],b["mode"])==(model,prec)
    assert b["weights"]==next(v for v in verify()[0] if v["source"]==model)
    assert b["builds"]==validate(root) and b["codes"]==read(root/"bounds_machine.csv")
    assert raw[-2]["kind"]=="complete"
    return machine(b["codes"])


def compare_graphs(trace,levels,lookup):
    assert trace.keys()==set(ALL)
    for arm,graph in trace.items():
        verify_graph(graph,lookup,levels,arm)


def inventory(c,cap):
    assert c["k"]==min(c["n"],cap) and c["dtype"] in (16,32)
    assert c["stride"][1]==1 and c["offset"]>=0
    assert c["offset"]*(c["dtype"]//8)%16==c["mod16"]
    digest(c["score"])


def checks(get,scope,smoke,level=None):
    names,kind=(ALL,"selected") if level is None else (LOCAL,"isolated")
    def verified(stage):
        d=get(kind)
        assert d["stage"]==stage
        if level is not None:
            assert d["level"]==level
        vals=d["valid" if level is None else "correct"]
        assert vals.keys()==set(names) and all(vals.values())
    verified("before")
    times={}
    if not smoke:
        for _ in PREP:
            t=get("time")
            phase=t["phase"]
            assert phase not in times and t["scope"]==scope
            times[phase]=check_time(t,names,phase,PREP[phase],1,31)
            verified(phase)
        assert set(times)==PREP.keys()
    return times


def level(get,q,i,c,lookup,smoke):
    d=get("level")
    assert d["level"]==i and d["params"]==c
    assert d["ties"] in (0,1) and d["repeated"] in (0,1)
    assert set(d["nodes"])==set(LOCAL)
    for a in LOCAL:
        verify_graph(d["nodes"][a],lookup,[c],a,local=True)
    assert set(d["keys"])==set(d["equal"])==set(LOCAL)|{"native"}
    for a,z in d["keys"].items():
        digest(z)
        assert d["equal"][a]==(z==d["keys"]["old"])
    digest(d["values"])
    assert d["equal"]["aa"]
    details={k:v for k,v in c.items() if k!="stride"}
    meta=dict(**q,**details,level=i,step=c["stride"][0],ties=d["ties"],repeated=d["repeated"],
              values=d["values"],**{"same_"+k:int(v) for k,v in d["equal"].items()})
    return meta,checks(get,"level"+str(i),smoke,i),d["equal"]


def predictions(get,native,stage):
    t=get("predictions")
    assert t["stage"]==stage
    parent=t["parent"]
    assert parent["fields"]==native["fields"] and parent["n"]>=0
    digest(parent["hash"])
    d=t["checks"]
    assert set(d)==set(ALL)
    assert d["native"]["native"] and d["aa"]["same"] and d["old"]["same"]
    assert d["native"]["same"]==d["old"]["native"]==(native["hash"]==parent["hash"])
    for v in d.values():
        assert v["indices"] and v["count"]>=0
        if v["native"]:
            assert v["count"]==native["n"]
        if v["same"]:
            assert v["count"]==parent["n"]
            assert v["native"]==d["old"]["native"]
    return parent,d


def experiment(get,q,obs,lookup,smoke):
    n=LEVELS[q["model"]]
    assert len(obs["levels"])==n
    precision,={t["dtype"] for t in obs["levels"]}
    assert q["mode"]!="fp32" or precision==32
    for k in ("image","scores","indices"):
        digest(obs[k])
    native=obs["native"]
    digest(native["hash"])
    assert native["n"]>=0 and set(native["fields"])==(
        {"boxes","labels","scores","masks"} if q["model"]=="mask" else {"boxes","labels","scores"})
    local=[]
    for i,c in enumerate(obs["levels"]):
        inventory(c,q["cap"])
        local.append(level(get,q,i,c,lookup,smoke))
    chosen=get("selector")
    assert chosen["calls"]==len(ALL)*n*4
    compare_graphs(chosen["nodes"],obs["levels"],lookup)
    same=chosen["equal"]
    assert same.keys()==chosen["hashes"].keys()==set(ALL)
    assert chosen["hashes"]["native"]==obs["indices"] and same["aa"]
    for arm in ALL:
        digest(chosen["hashes"][arm])
        assert same[arm]==(chosen["hashes"][arm]==chosen["hashes"]["old"])
        assert same[arm]==all(t[2][a] for t,a in zip(local,schedule(arm,n),strict=True))
    times=checks(get,"selector",smoke)
    before,flags=predictions(get,native,"before")
    t=get("time")
    count,warm=(2,1) if smoke else (11,2)
    assert t["warm"]==warm and "prep" not in t
    full=check_time(dict(**t,prep=None),ALL,"detector",None,1,count)
    after,again=predictions(get,native,"after")
    assert before==after and flags==again
    assert get("bindings")["total"]==len(ALL)*n*(2+warm+count)
    end=get("final")
    assert end["image"]==obs["image"] and end["scores"]==obs["scores"] and end["allocated"]>0 and end["elapsed"]>0
    meta=dict(**q,precision=precision,image=obs["image"],scores=obs["scores"],levels=n,
              native_n=native["n"],native=native["hash"],parent_n=before["n"],parent=before["hash"],
              seconds=end["elapsed"],memory=end["allocated"],wall=t["wall_s"],
              **{"indices_"+a:int(v) for a,v in same.items()},
              **{"exact_"+a:int(v["same"]) for a,v in flags.items()},
              **{"native_"+a:int(v["native"]) for a,v in flags.items()})
    return meta,local,times,full


def parse(group,r,smoke=False,folder=None,root=RESULTS):
    folder=folder or root/"proposals"
    raw=data(folder/f"{group}-{r}.jsonl.gz")
    lookup=read_header(raw,group,r,smoke,root)
    body=iter(raw[2:-2])
    model,mode=CASES[group]
    work=requests(group,r,smoke)
    assert raw[-2]["count"]==len(work)
    fixed={}
    for j,(row,setting) in enumerate(work):
        tags=dict(run=r,pos=j,group=group,slot=int(row["slot"]),setting=setting)
        def get(kind):
            t=next(body)
            assert t["kind"]==kind and all(t[k]==v for k,v in tags.items())
            return t
        a=get("request")
        assert a["asset"]==row and a["cap"]==limit(model,setting)
        q=dict(**tags,model=model,mode=mode,cap=a["cap"],image_id=row["image_id"])
        obs=get("inventory")
        sig=(obs["image"],obs["scores"])
        assert fixed.setdefault(q["slot"],sig)==sig
        yield experiment(get,q,obs,lookup,smoke)
    assert not list(body)
