"""Independent of Git, check and join recorded tag, source and PR evidence."""
from collections import defaultdict
from datetime import datetime
import re

from .build import HERE
from .design import read
from .graph_report import ROOT
from .stats import write_csv

TABLES=("sources","releases","builds","candidates")
REPOS={"I":"ggml-org/llama.cpp","J":"microsoft/onnxruntime","K":"pytorch/pytorch",
       "L":"pytorch/pytorch","M":"InternLM/lmdeploy"}
CUTOFF="2026-12-25T11:20:00Z"
FIX="0bad5b1b5ab9277108f3bbcbe5c62d60a67bbd5f"
TIP="237d04487aef89b40e1b564bda5843308ac71b48"
SEMVER=r"[vV]?[0-9]+\.[0-9]+\.[0-9]+"


def selected():
    files=("ggml_revisions","ort_revisions","aten_revisions","lanes_revisions","lm_pairs")
    source={t["url"]:t for name in files for t in read(HERE/(name+".csv"))}
    claims=read(HERE/"review_claims.csv")
    for z in sorted(claims,key=lambda t:t["url"]):
        g=z["frame"]
        v=source[z["url"]]
        repo=REPOS[g]
        assert z["url"]=="https://github.com/"+repo+"/pull/"+z["pr"]
        for k in ("pr","new","old","op"):
            assert v[k]==z[k],(z["url"],k,z[k],v[k])
        if g=="I":
            path="ggml/src/ggml-cuda/"+v["op"]+".cu"
        else:
            path=v["new_url"].split("/blob/"+z["new"]+"/")[1]
        assert "#" not in path and not path.startswith("/") and ".." not in path
        yield dict(frame=g,repo=repo,url=z["url"],pr=z["pr"],op=z["op"],
                   old=z["old"],new=z["new"],path=path)


def official(z):
    return z["published"]<CUTOFF and not int(z["draft"]) and not int(z["pre"]) and bool(
        re.fullmatch(SEMVER,z["tag"]))


def qualify(u,menu):
    return sorted((x for x in menu if x["repo"]==u["repo"] and official(x)
                   and x["published"]>=u["landed"]),key=lambda z:(z["published"],z["tag"]))


def annotate(z,t):
    return z["old_file"]==t["file"],z["new_file"]==t["file"]


def oid(value):
    return bool(re.fullmatch("[0-9a-f]{40}",value))


def load():
    return {k:read(HERE/("landing_"+k+".csv")) for k in TABLES}


def check_menu(d):
    menu=d["releases"]
    assert set(z["repo"] for z in menu)=={REPOS[k] for k in ("J","K","M")}
    assert len({z["id"] for z in menu})==len(menu)==len({(z["repo"],z["tag"]) for z in menu})
    def utc(x):
        return datetime.fromisoformat(x).strftime("%Y-%m-%dT%H:%M:%SZ")==x
    for z in menu:
        assert utc(z["published"]) and z["draft"] in ("0","1") and z["pre"] in ("0","1")
        assert re.fullmatch(SEMVER,z["tag"]) and oid(z["oid"]) and z["published"]<CUTOFF
        assert z["link"]=="https://github.com/"+z["repo"]+"/releases/tag/"+z["tag"]
    tags=d["builds"]
    assert len(tags)==len({z["tag"] for z in tags})
    assert all(oid(z["oid"]) and re.fullmatch(r"b[0-9]+",z["tag"]) for z in tags)
    assert tags==sorted(tags,key=lambda v:(int(v["rank"]),v["tag"]))
    records=defaultdict(list)
    for t in d["candidates"]:
        assert utc(t["target_time"])
        if t["published"]:
            assert utc(t["published"])
        if t["contains"]=="0":
            assert not t["file"]
        records[t["url"]].append(t)
    return records


def check_candidate(z,entries,menu,builds):
    if z["frame"]=="I":
        assert z["tip"]==TIP and int(z["rank"])<=int(z["last"]) and int(builds[-1]["rank"])<=int(z["last"])
        assert re.fullmatch("[0-9a-f]{64}",z["trail"])
        possible=[v for v in builds if int(v["rank"])>=int(z["rank"])]
        assert len(entries)==int(bool(possible))
        if not possible:
            return
        selected=entries[0]
        tag=possible[0]
        assert selected["contains"]=="1" and (tag["tag"],tag["oid"])==(selected["tag"],selected["oid"])
        assert int(selected["distance"])==int(tag["rank"])-int(z["rank"])
        assert bool(selected["id"])==bool(selected["published"])==bool(selected["link"])
        if selected["id"]:
            assert selected["link"]=="https://github.com/"+z["repo"]+"/releases/tag/"+tag["tag"]
        return selected,selected
    possible=qualify(z,menu)
    assert len(entries)<=len(possible)
    for i,t in enumerate(entries):
        assert t["contains"] in ("0","1")
        assert (t["oid"],t["tag"])==(possible[i]["oid"],possible[i]["tag"])
        if z["pr"]=="11053":
            assert t["contains_fix"] in ("0","1")
            assert int(t["contains_fix"])<=int(t["contains"])
        if t["contains"]=="1":
            assert i==len(entries)-1
            return t,possible[i]
    assert len(entries)==len(possible)


def check(d):
    records=check_menu(d)
    u=list(selected())
    assert len(d["sources"])==len(u)==52
    for src,z in zip(u,d["sources"],strict=True):
        assert {k:z[k] for k in src}==src
        for key in ("old_file","new_file"):
            assert oid(z[key]),(key,z["pr"])
        entries=records.pop(z["url"],[])
        answer=check_candidate(z,entries,d["releases"],d["builds"])
        result=dict(**src,landed=z["landed"],old_file=z["old_file"],new_file=z["new_file"],
                    changed=int(z["old_file"]!=z["new_file"]),tried=len(entries),
                    kind="build" if z["frame"]=="I" else "release",selected=int(bool(answer)))
        if answer:
            hit,label=answer
            published=label["published"]
            age=lambda t:(datetime.fromisoformat(t)-datetime.fromisoformat(z["landed"])).total_seconds()/86400
            same_old,same_new=annotate(z,hit)
            assert not hit["file"] or oid(hit["file"])
            ok=int(bool(published) and hit["target_time"]<=published<CUTOFF and published>=z["landed"])
            result.update(tag=hit["tag"],target=hit["oid"],target_time=hit["target_time"],
                          published=published,phase_days=age(hit["target_time"]),
                          public_days=age(published) if published else "",consistent=ok,
                          link=label["link"],tag_file=hit["file"],same_old=int(same_old),same_new=int(same_new),
                          annotated_post=int(same_new and result["changed"]),
                          strict_post=int(same_new and result["changed"] and ok),
                          file_url="https://github.com/"+z["repo"]+"/blob/"+hit["oid"]+"/"+z["path"]
                                   if hit["file"] else "")
            if z["pr"]=="11053":
                assert oid(z["fix_file"])
                result.update(contains_fix=int(hit["contains_fix"]),fix_file=z["fix_file"],
                              same_fix=int(hit["file"]==z["fix_file"]))
        yield result
    assert not records


def outcome(cases,dest):
    inventory={q["url"]:q for q in read(dest/"frontier_inventory.csv")
               if q["frame"] in REPOS}
    assert len(inventory)==52
    for z in cases:
        q=inventory.pop(z["url"])
        assert q["frame"]==z["frame"] and q["repository"]==z["repo"]
        yield dict(**z,**{k:q[k] for k in ("eligible","admitted","repeated","harm","plus2")})
    assert not inventory


def groups(cases):
    for label,frames in [*((k,k) for k in REPOS),("releases","JKLM")]:
        allrows=[x for x in cases if x["frame"] in frames]
        for condition in ("attempt","admitted","harm","plus2"):
            subset=[t for t in allrows if condition=="attempt" or int(t[condition] or "0")]
            n=len(subset)
            yield dict(sample=label,condition=condition,n=n,
                       changed=sum(z["changed"] for z in subset),
                       **{key:sum(z.get(key,0) for z in subset) for key in
                       ("selected","same_old","same_new","annotated_post","consistent","strict_post")})


def main(dest=ROOT):
    results=list(outcome(check(load()),dest))
    counts=list(groups(results))
    write_csv(dest/"landing_prs.csv",results)
    write_csv(dest/"landing_summary.csv",counts)
    for row in counts:
        if row["sample"] in ("releases","I") and row["condition"] in ("attempt","harm"):
            print(row)


if __name__=="__main__":
    main()
