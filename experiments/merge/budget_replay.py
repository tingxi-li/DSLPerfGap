"""Audit the location of the first alarm against every input's held decisions."""
from collections import Counter,defaultdict
import json
from math import comb,isclose

import numpy as np

from .build import HERE
from .design import read
from .graph_report import ROOT,by
from .ledger import CODE
from .policies import COUNTS,FIXED,POLICIES,first_alarms,uniform_count

LEGACY="ABCDEF"
LATER="IJK"
MODES={"I":"direct","J":"graph","K":"graph"}
SOURCES={"I":"ggml","J":"ort","K":"aten"}
AUDIT=("hit","located","false","unconfirmed","alarm","miss","seconds","cases")
VALUES=(*AUDIT,"coverage","possible","not_selected","not_screened","stopped")
DUPLICATE="https://github.com/vllm-project/vllm/pull/20331"


def uniform(n,m,k):
    assert 0<=m<=n and k>0 and n
    k=min(k,n)
    return (comb(n,k)-comb(n-m,k))/comb(n,k)


def recover(queries,policy,k):
    full=sorted(queries,key=lambda x:int(x["index"]))
    n=len(full)
    assert n and len({x["index"] for x in full})==n
    assert all(int(z["valid"]) and not int(z["dev"]) for z in full)
    a=[int(q["alarm"]) for q in full]
    l=[int(q["harmed"]) for q in full]
    c=[float(q["seconds0"]) for q in full]
    assert min(c)>0
    matches=[int(b and u) for b,u in zip(a,l,strict=True)]
    if policy=="uniform":
        potential=uniform(n,sum(l),k)
        screened=uniform(n,sum(matches),k)
        scores=uniform_count(a,l,c,k)
        prefix=alarm=None
    else:
        assert sorted(int(q[policy]) for q in full)==list(range(1,n+1))
        order=sorted(range(n),key=lambda j:int(full[j][policy]))
        potential=float(any(l[i] for i in order[:k]))
        screened=float(any(matches[i] for i in order[:k]))
        scores=first_alarms(np.array([order]),a,l,c,"queries",k)
        prefix=json.dumps([int(full[i]["index"]) for i in order[:k]])
        alarm=next((int(full[i]["index"]) for i in order[:k] if a[i]),None)
    out={f:float(scores[f]) for f in AUDIT}
    out.update(coverage=potential,possible=screened,not_selected=int(any(l))-potential,
               not_screened=potential-screened,stopped=screened-out["located"],prefix=prefix,
               alarm_index=alarm)
    for u in ("not_selected","not_screened","stopped"):
        assert out[u]>=-1e-12
        if abs(out[u])<1e-12:
            out[u]=0.
    assert isclose(sum(out[x] for x in ("not_selected","not_screened","stopped","located")),int(any(l)))
    assert isclose(out["alarm"],out["located"]+out["unconfirmed"])
    return out


def score(subject,cells,archived):
    assert len(cells)==subject["n"] and len(archived)==len(POLICIES)*len(COUNTS)
    assert sum(int(x["harmed"]) for x in cells)==subject["losses"]
    assert all((float(q["ratio0"])>1.2)==bool(int(q["alarm"])) for q in cells)
    index={(z["policy"],int(z["budget"])):z for z in archived}
    for policy in POLICIES:
        for k in COUNTS:
            source=index[policy,k]
            assert source["unit"]=="queries" and source["pr"]==subject["pr"]
            z=recover(cells,policy,k)
            assert all(isclose(float(source[f]),z[f],abs_tol=1e-10) for f in AUDIT),(subject,policy,k)
            yield dict(**subject,policy=policy,budget=k,**z)


def subject(frame,ident,url,pr,mode,complete,admitted,repeated,harm,losses,n,tier,public=None,panel=None):
    assert url.endswith("/pull/"+pr)
    contribution=int(admitted)
    assert (not contribution or int(complete)) and (contribution or not int(repeated or 0))
    return dict(frame=frame,identifier=ident,mode=mode,url=url,repository="/".join(url.split("/")[3:5]),
                pr=pr,eligible=int(complete),admitted=contribution,repeated=int(repeated or 0),
                harm=int(harm or 0) if contribution else None,losses=int(losses or 0) if contribution else None,
                n=int(n or 0) if contribution else None,tier=tier,public=public,panel=panel)


def earlier(dest=ROOT):
    evidence=[*read(dest/"evidence.csv"),*read(dest/"replication/evidence.csv")]
    assert len(evidence)==123 and len({x["url"] for x in evidence})==122
    menus,original=defaultdict(list),defaultdict(list)
    for tab in ("pairs","native_cells","replication/pairs"):
        for x in read(dest/(tab+".csv")):
            if x["dev"]=="0":
                menus[CODE[x["study"]],x["id"]].append(x)
    for tab in ("policy_prs","native_policy_prs","replication/policy_prs"):
        for x in read(dest/(tab+".csv")):
            if x["unit"]=="queries":
                original[CODE[x["study"]],x["id"]].append(x)
    for p in evidence:
        s=subject(p["arm"],p["id"],p["url"],p["pr"],"original",p["complete"],p["admitted"],
                  p["repeated"],p["confirmed"],p["confirmed_inputs"],p["held"],p["dev_source"])
        key=p["arm"],p["id"]
        assert s["admitted"]==int(bool(original[key]))
        yield s,list(score(s,menus[key],original[key])) if s["admitted"] else []


def later(frame,mode,dest=ROOT):
    name=SOURCES[frame]
    assert mode=="direct" or (mode=="graph" and frame!="I")
    def match(x):
        return x.get("phase",mode)==mode and x.get("queries","all")=="all"
    def load(table):
        return [q for q in read(dest/(name+"_"+table+".csv")) if match(q)]
    selected="anchor" if frame=="I" else "dev"
    urls={r["pr"]:r["url"] for r in read(HERE/(name+"_revisions.csv"))}
    policies=by([x for x in load("strategies" if frame=="K" else "strategy")
                 if x.get("gate",selected)==selected and x["unit"]=="queries"],("pr",))
    cases=by([x for x in load("cells") if x.get("relation","primary")=="primary" and int(x["core"])],("pr",))
    gates={(x["gate"],x["pr"]):x for x in load("gates")}
    n={"I":9,"J":20,"K":8}[frame]
    assert len(cases)==n
    for (p,),group in sorted(cases.items(),key=lambda z:int(z[0][0])):
        assert len(group)==17
        anchor,=[x for x in group if x["dev"]=="1"]
        queries=[x for x in group if x["dev"]=="0"]
        z=gates[selected,p]
        public=int(anchor["public"])
        panel="panel" if frame=="K" else "public"
        extra=int(gates[panel,p]["primary"]) if public else None
        tier=(("body" if public else "repository" if int(anchor["repo"]) else "proxy") if frame=="I"
              else z["anchor"] if frame=="J" else z["evidence"])
        s=subject(frame,p,urls[p],p,mode,z.get("eligible",z["complete"]),z["primary"],
                  z.get("stable",z.get("repeated")),z["harm"],z.get("harmful_inputs",z.get("harms")),
                  z["n_held"],tier,public,extra)
        if s["admitted"]:
            assert int(anchor["valid"]) and 1/float(anchor["ratio0"])>=1.10
            yield s,list(score(s,queries,policies[p,]))
        else:
            assert not policies[p,]
            yield s,[]
