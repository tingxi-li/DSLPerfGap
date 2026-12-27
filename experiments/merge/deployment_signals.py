"""Process-zero warnings for a target deployment, without looking up confirmation labels."""
from statistics import median

from .build import RESULTS
from .design import read
from .fidelity import join
from .graph_report import N,ROOT,request_effect
from .model_sensitivity import PRIMARY
from .policies import POLICIES
from .transfer import split


def signals(sites,call,paired_change,local,old_us,one,entire):
    """Compare only signed differences expressed in the same clock domain."""
    assert min(local,old_us,one,entire)>0 and sites>=0
    if sites==1:
        assert one==entire
    return dict(sites=sites,comparable=int(call),local_delta=paired_change,local=local,old_us=old_us,
                single=one,full=entire,forecast=(1+sites*paired_change/old_us if sites and call else None))


def first(root=RESULTS):
    for study in PRIMARY:
        if study=="attention_scope":
            continue
        files=sorted(p for p in (root/study).glob("*.jsonl.gz") if not p.name.startswith("mixed-"))
        for info,scope,local,blocks in split(study,files):
            if int(info["pr"])==4733:
                continue
            single,full,n,active,index=scope
            assert active in (0,n)
            key="/".join(join(study,info,full))
            primary=[v for v in blocks if v["run"]==0]
            assert len(primary)==N
            def effect(arm,field):
                return median(request_effect(b,arm)[field] for b in primary)
            row=signals(active,True,local["new"]["delta0"],local["new"]["ratio0"],
                        effect(full,"old_us"),effect(single,"ratio"),effect(full,"ratio"))
            yield dict(key=key,**row)


def later(dest=ROOT):
    table={(z["case"],z["effect"]):z for z in read(dest/"later_transfer_runs.csv")
           if z["base"]=="old" and z["run"]=="0"}
    for t in read(dest/"later_transfer_cases.csv"):
        if t["rule"]!="primary":
            continue
        case=t["case"]
        local=table[case,"local"]
        full=table[case,"full"]
        one=table[case,"one"]
        assert full["left_us"]==one["left_us"]
        assert t["timer"] in ("events","host")
        assert (t["timer"]=="host")== (t["study"] in ("zoo_replay","gat"))
        row=signals(int(t["sites"])*int(t["active"]),t["timer"]=="events",
                    float(local["delta"]),float(local["ratio"]),float(full["left_us"]),
                    float(one["ratio"]),float(full["ratio"]))
        yield dict(key=case,**row)


def flags(parents,alarms):
    """A random policy draws a single review prefix per PR. Reuse its marginal."""
    result={}
    for v in parents:
        if not int(v["selected"]):
            continue
        url=v["url"]
        assert url not in result
        result[url]=dict(frame=v["frame"],passed=int(v["admitted"]),test_count=int(v["n"] or 0),
                         all=int(int(v["alarms"])>0) if int(v["admitted"]) else None)
    for z in alarms:
        if not int(z["selected"]) or z["target"]!="relative" or int(z["budget"])!=2:
            continue
        item=result[z["url"]]
        assert item["passed"] and item["frame"]==z["frame"]
        key=z["policy"]
        assert key in POLICIES and key not in item and 0<=float(z["alarm"])<=1+1e-12
        item[key]=min(1.,float(z["alarm"]))
    for item in result.values():
        if item["passed"]:
            assert all(k in item and 0<=item[k]<=item["all"] for k in POLICIES)
    return result


def decisions(info,margin):
    """Independent of any delayed outcomes or review history."""
    assert margin in (.01,.02)
    extra=info["forecast"]
    return dict(local20=int(info["local"]>1.2),
                local20us=int(info["local"]>1.2 and info["local_delta"]>2),
                local_band=int(info["local"]>1+margin),
                projected=None if extra is None else int(extra>1+margin),
                single_site=int(info["single"]>1+margin),
                complete=int(info["full"]>1+margin))


def link(nodes,measurements,authors):
    lookup={t["key"]:t for t in measurements}
    assert len(lookup)==len(nodes)==len(measurements)
    used=set()
    for t in nodes:
        key=t["key"]
        assert key not in used
        used.add(key)
        ref=authors[t["url"]]
        assert int(t["admitted"])==ref["passed"]
        q=lookup[key].copy()
        q.pop("key")
        assert float(t["screen"])==q["full"],(key,t["screen"],q["full"])
        assert (t["status"]=="bypass")== (q["sites"]==0)
        issued={"review_"+s:ref.get(s) for s in (*POLICIES,"all")}
        early=t["panel"]=="first"
        source="extracted" if early and ref["frame"]=="A" and t["study"] not in ("kv_history","air_model") else "git"
        different=int(ref["frame"]=="A" and source=="git")
        assert bool(different)==(early and t["study"] in ("kv_history","air_model"))
        info=dict(panel=t["panel"],key=key,study=t["study"],model=t["model"],pr=t["pr"],detail=t["detail"],
                  frame=ref["frame"],url=t["url"],admitted=ref["passed"],model_source=source,
                  source_changed=different,review_inputs=ref["test_count"],**q,**issued)
        for name,m in (("primary",.01),("double",.02)):
            trial=dict(**info,rule=name,**decisions(q,m))
            valid=t["status"]=="eligible"
            shift=100*(q["forecast"]-float(t["ratio"])) if q["forecast"] is not None and valid else None
            yield dict(**trial,status=t["status"],label=t[name],confirmed=float(t["ratio"]),
                       signed_error=shift,abs_error=None if shift is None else abs(shift))
    assert used==set(lookup)
