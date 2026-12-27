"""Sensitivity to repeated submission accounts on fixed, measured review lists."""
from collections import defaultdict
from statistics import fmean

from .account_source import INDEX,verify
from .design import read
from .graph_report import ROOT
from .stats import write_csv


def partition(items,col):
    groups=defaultdict(list)
    for r in items:
        groups[r[col]].append(r)
    return groups


def matching(positives):
    # One edge per observed repository × account combination.
    edges=defaultdict(dict)
    for v in sorted(positives,key=lambda t:t["url"]):
        edges[v["repository"]].setdefault(v["account"],v["url"])
    owner={}
    def augment(repo,seen):
        for u in sorted(edges[repo]):
            if u in seen:
                continue
            seen.add(u)
            if u not in owner or augment(owner[u],seen):
                owner[u]=repo
                return True
        return False
    for repo in sorted(edges):
        augment(repo,set())
    chosen={edges[repo][u] for u,repo in owner.items()}
    # Alternating reachability from free vertices on the repository side.
    free=set(edges)-set(owner.values())
    active=list(sorted(free))
    touched=set()
    while active:
        repo=active.pop()
        for u in edges[repo]:
            if u in touched or owner.get(u)==repo:
                continue
            touched.add(u)
            if u in owner and owner[u] not in free:
                free.add(owner[u])
                active.append(owner[u])
    cover=set(edges)-free
    # Matching proves at least k edges. Cover proves at most k.
    selected=[x for x in positives if x["url"] in chosen]
    k=len(chosen)
    assert len(selected)==len(owner)==k==len(cover)+len(touched)
    assert all(len(partition(selected,key))==k for key in ("repository","account"))
    assert all(x["repository"] in cover or x["account"] in touched for x in positives)
    return chosen,cover,touched


def bounds(items,col):
    groups=partition(items,col)
    counts=[sum(t["loss"] for t in group) for group in groups.values()]
    yes=sum(y>0 for y in counts)
    certain=sum(y==len(g) for y,g in zip(counts,groups.values(),strict=True))
    average=sum(fmean(t["loss"] for t in g) for g in groups.values())
    return {col+"_"+name:val for name,val in (
        ("n",len(groups)),("max_prs",max(map(len,groups.values()),default=0)),
        ("min",certain),("average",average),("max",yes))}


def analyze(items,label,repeat=False,floor=False):
    included=[v for v in items if v["admitted"] and (not repeat or v["repeated"])]
    live=[dict(x,loss=x["plus2" if floor else "harm"]) for x in included]
    assert all(v["loss"] in (0,1) for v in live)
    positive=[t for t in live if t["loss"]]
    selected,r,a=matching(positive)
    head=dict(subset=label,gate="repeated" if repeat else "admitted",target="plus2" if floor else "relative")
    c=dict(**head,attempted=len(items),eligible=sum(v["eligible"] for v in items),
           admitted=len(live),harm=len(positive),matching=len(selected))
    for col in ("account","repository"):
        c[col+"_attempted"]=len(partition(items,col))
        c[col+"_eligible"]=len(partition([v for v in items if v["eligible"]],col))
        c.update(bounds(live,col))
        assert c[col+"_max"]>=len(selected)
    witnesses=[dict(**head,**v,selected=int(v["url"] in selected),
                    cover_account=int(v["account"] in a),cover_repo=int(v["repository"] in r))
               for v in positive]
    return c,witnesses


def inputs(dest=ROOT):
    index,_=verify(read(INDEX))
    lookup={}
    for row in read(dest/"frontier_inventory.csv"):
        if row["selected"]!="1":
            continue
        u=row["url"]
        assert u not in lookup
        v={k:row[k] for k in ("frame","repository","url","pr","op")}
        v.update(account=int(index[u]["account"]))
        v.update({k:int(row[k]) for k in ("eligible","admitted","repeated")})
        if v["admitted"]:
            v.update(harm=int(row["harm"]),plus2=int(row["plus2"]))
        lookup[u]=v
    assert set(index)==set(lookup)
    candidates=list(lookup.values())
    yield "early",[v for v in candidates if v["frame"] in "ABCDEF"]
    yield "review",[v for v in candidates if v["frame"] in "IJKLM"]
    yield "inventory",candidates
    for frame in "ABCDEFIJKLM":
        yield frame,[v for v in candidates if v["frame"]==frame]
    public=[]
    for row in read(dest/"review_panels.csv"):
        if row["reported_pass"]=="1":
            item=lookup[row["url"]].copy()
            item.update({k:int(row[k]) for k in ("eligible","admitted","repeated")})
            if item["admitted"]:
                item.update(harm=int(row["confirmed"]),plus2=int(row["confirm_plus2"]))
            public.append(item)
    yield "reported_pass",public


def main(dest=ROOT):
    tables=[]
    cases=[]
    for name,items in inputs(dest):
        for repeated in (False,True):
            for floor in (False,True):
                c,w=analyze(items,name,repeated,floor)
                tables.append(c)
                cases.extend(w)
                if not repeated and not floor and name in ("early","review","inventory","reported_pass"):
                    print(name,"admitted",c["admitted"],"loss",c["harm"],"accounts",c["account_n"],
                          "unique repositories and accounts",c["matching"])
    write_csv(dest/"account_counts.csv",tables)
    write_csv(dest/"account_cases.csv",cases)


if __name__=="__main__":
    main()
