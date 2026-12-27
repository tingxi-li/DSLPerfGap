"""Trace public GitHub release tags to merged changes, without running packages.

The default path is offline. --source checks every recorded Git relationship,
--fetch may obtain missing Git objects and --metadata compares release lists.
"""
from argparse import ArgumentParser
from collections import defaultdict
import ast
from datetime import datetime,timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess as sp

from .build import HERE,RESULTS,CACHE
from .design import read
from .ledger import frame,canonical
from .stats import write_csv

CUTOFF="2026-12-24T23:10:00Z"
RELEASES=HERE/"ship_releases.csv"
CHECKS=HERE/"ship_ancestry.csv"
PATHS=HERE/"ship_paths.csv"
ROOT=Path(os.environ.get("MERGE_DATA",CACHE.parent))
PATTERNS=dict(triple=r"[vV]?\d+\.\d+\.\d+",project=r"[vV]?\d+\.\d+(?:\.\d+){0,2}(?:\.post\d+)?")
REMAP={"bd138d8164120958acdd737b29e217f7271b26ad":"577372567440b0e5922071441ac060cafd8c61bd"}
MAIN={
    "6818":"cpp/tensorrt_llm/kernels/customMoeRoutingKernels.cu",
    "7068":"cpp/tensorrt_llm/kernels/customMoeRoutingKernels.cu",
    "2752":"include/flashinfer/air_top_p.cuh",
    "1112":"src/liger_kernel/ops/group_norm.py",
    "13321":"csrc/moe/moe_wna16.cu",
    "16828":"vllm/attention/ops/triton_unified_attention.py",
    "20331":"csrc/quantization/compressed_tensors/int8_quant_kernels.cu",
    "952":"src/flag_gems/ops/argmax.py",
    "12859":"src/flag_gems/ops/any.py",
    "4733":"include/flashinfer/activation.cuh",
    "5013":"include/flashinfer/activation.cuh",
    "19152":"vllm/attention/ops/triton_unified_attention.py",
    "20308":"vllm/attention/ops/triton_unified_attention.py",
}
PRIMARY=set("6818 2752 1112 13321 16828 20331 952 12859".split())
ZERO="0"*40


def rows():
    for r in canonical(frame()[0],None):
        yield r["url"],r["arms"],r["merged"],r["merge_commit"]
    for r in read(HERE/"warp_history.csv"):
        yield r["url"],"H",r["merged_at"],r["new"]
    for r in read(HERE/"long_history.csv"):
        if r["pr"]=="19152":
            yield r["url"],"long",r["merged"],r["after"]
    yield ("https://github.com/NVIDIA/cccl/pull/12763","G","2026-11-23T13:25:36Z",
           "9c6a2e9cab491f4a9dfb8fa39b3fcc355b4dced6")
    # Context only. This change was discussed in C, not timed.
    yield ("https://github.com/flashinfer-ai/flashinfer/pull/5013","reference","2026-09-10T16:27:34Z",
           "b8d2b3f07827c8377fd905ff34389ceeddbe1de5")


def utc(when):
    return datetime.fromisoformat(when).astimezone(timezone.utc).isoformat().replace("+00:00","Z")


def subjects():
    result={}
    for url,arm,date,commit in rows():
        repo="/".join(url.split("/")[3:5])
        pr=url.split("/")[-1]
        assert pr not in result and utc(date)<CUTOFF
        result[pr]=dict(repo=repo,pr=pr,url=url,arm=arm,merged=utc(date),merge=commit)
    assert len(result)==136 and set(MAIN)<=set(result)
    return result


def metadata(source,repos):
    records=[]
    for name in sorted(repos):
        project=name.split("/")[-1]
        refs={}
        for value in (source/("tags_"+project+".txt")).read_text().splitlines():
            sha,tag=value.split("\t")
            refs[tag.removeprefix("refs/tags/").removesuffix("^{}")]=sha
        i=1
        while True:
            page=source/("release_"+project+"_"+str(i)+".json")
            items=json.loads(page.read_bytes())
            for z in items:
                if z["published_at"]>=CUTOFF:
                    continue
                t=z["tag_name"]
                records.append(dict(repo=name,id=str(z["id"]),published=z["published_at"],tag=t,
                                    oid=refs[t],draft=str(int(z["draft"])),pre=str(int(z["prerelease"])),
                                    url=z["html_url"]))
            if len(items)<100:
                break
            i+=1
    return sorted(records,key=lambda r:(r["repo"],r["published"],r["tag"]))


def releases(repos):
    records=read(RELEASES)
    assert len(records)==len({(z["repo"],z["tag"]) for z in records})==931
    assert {z["repo"] for z in records}==repos
    assert all(z["published"]<CUTOFF and re.fullmatch("[0-9a-f]{40}",z["oid"]) for z in records)
    tagged={z["tag"]:z["oid"] for z in records if z["repo"]=="vllm-project/vllm"}
    assert all(tagged[z["tag"]]==z["commit"] for z in read(HERE/"long_tags.csv"))
    assert records==sorted(records,key=lambda r:(r["repo"],r["published"],r["tag"]))
    return records


def eligible(z,x,policy):
    return (z["repo"]==x["repo"] and z["pre"]==z["draft"]=="0" and z["published"]>=x["merged"]
            and bool(re.fullmatch(PATTERNS[policy],z["tag"])))


def git(repo,*args,check=True):
    project=repo.split("/")[-1]
    path=ROOT/("cccl-research" if project=="cccl" else project)
    p=sp.run(["git","-C",path,*args],stdout=sp.PIPE,stderr=None if check else sp.DEVNULL,check=check)
    return p.stdout.decode().rstrip("\n") if check else p.returncode


@lru_cache(None)
def require(repo,commit,fetch):
    name=repo.split("/")[-1]
    path=ROOT/("cccl-research" if name=="cccl" else name)
    url="https://github.com/"+repo+".git"
    if fetch and not path.exists():
        sp.run(["git","clone","--filter=blob:none","--no-tags","--no-checkout",
                "--single-branch",url,path],check=True)
    if git(repo,"cat-file","-e",commit+"^{commit}",check=False):
        if fetch:
            git(repo,"fetch","--no-tags",url,commit)
        git(repo,"cat-file","-e",commit+"^{commit}")
    assert git(repo,"rev-parse","--is-shallow-repository")=="false"


def diff(repo,commit):
    # Keep postimages of all modified and added paths, including tests.
    # Count deletions separately. A rename is one delete and one add.
    out=git(repo,"diff-tree","--raw","-r","--no-renames","--no-abbrev",
            "--no-commit-id","-z",commit+"^1",commit).split("\0")
    assert out[-1]==""
    result={}
    for h,path in zip(out[0:-1:2],out[1::2],strict=True):
        before,after,h1,h2,mode=h.split()
        assert path not in result and mode in ("A","M","D","T")
        if h1==h2:
            continue
        result[path]=(mode,h1,h2)
    return result


@lru_cache(None)
def dated(repo,sha):
    return utc(git(repo,"show","-s","--format=%cI",sha))


def ancestor(repo,sha,tag):
    status=git(repo,"merge-base","--is-ancestor",sha,tag,check=False)
    assert status in (0,1)
    return str(int(status==0))


def probe(x,z,fetch):
    repo,commit,h=x["repo"],x["merge"],z["oid"]
    require(repo,h,fetch)
    alt=REMAP.get(commit)
    if alt:
        require(repo,alt,fetch)
        assert diff(repo,commit)==diff(repo,alt) and dated(repo,commit)==dated(repo,alt)
        assert git(repo,"show","-s","--format=%s",commit)==git(repo,"show","-s","--format=%s",alt)
    return dict(pr=x["pr"],tag=z["tag"],merge=commit,oid=h,committed=dated(repo,h),
                ancestor=ancestor(repo,commit,h),alt=alt or "",alt_ancestor=ancestor(repo,alt,h) if alt else "")


def path_data(x,z):
    repo=x["repo"]
    entries=diff(repo,x["merge"])
    present={}
    if entries:
        tree=git(repo,"--literal-pathspecs","ls-tree","-r","-z",z["oid"],"--",*entries)
        for line in tree.split("\0")[:-1]:
            fields,name=line.split("\t",1)
            if name in entries:
                present[name]=fields.split()[-1]
    for path,(mode,first,last) in sorted(entries.items()):
        yield dict(pr=x["pr"],tag=z["tag"],file=path,mode=mode,before=first,after=last,
                   snapshot=present.get(path,ZERO))


def selected(x,records,callback):
    for policy in PATTERNS:
        checks=[]
        for z in records:
            if eligible(z,x,policy):
                r=callback(z)
                checks.append((r,z))
                if r["ancestor"]=="1":
                    break
        result=checks[-1] if checks and checks[-1][0]["ancestor"]=="1" else None
        yield policy,checks,result


def collect(items,records,fetch):
    attempts={}
    paths={}
    for x in items.values():
        require(x["repo"],x["merge"],fetch)
        def callback(z):
            key=(x["pr"],z["tag"])
            if key not in attempts:
                attempts[key]=probe(x,z,fetch)
            return attempts[key]
        for policy,checks,chosen in selected(x,records,callback):
            if chosen:
                z=chosen[1]
                key=(x["pr"],z["tag"])
                if key not in paths:
                    paths[key]=list(path_data(x,z))
    return list(attempts.values()),[r for rows in paths.values() for r in rows]


def summarize(items,records,attempts,files):
    checks={(r["pr"],r["tag"]):r for r in attempts}
    assert len(checks)==len(attempts)
    seen=set()
    images=defaultdict(dict)
    for r in files:
        key=(r["pr"],r["tag"])
        assert r["file"] not in images[key]
        assert r["before"]!=r["after"] and (r["mode"]=="D")==(r["after"]==ZERO)
        images[key][r["file"]]=r
    used=set()
    for x in items.values():
        def callback(z):
            k=(x["pr"],z["tag"])
            seen.add(k)
            r=checks[k]
            assert (r["oid"],r["merge"])==(z["oid"],x["merge"])
            assert r["ancestor"] in ("0","1")
            assert r["alt"]==REMAP.get(x["merge"],"")
            return r
        for policy,visited,hit in selected(x,records,callback):
            alternate=next((p["tag"] for r,p in visited if r["alt_ancestor"]=="1"),"")
            output=dict(**x,rule=policy,candidates=len(visited),tag="",published="",committed="",
                        release_url="",oid="",status="no_ancestor" if visited else "no_candidate",
                        alternate=alternate,postdated="",modified_or_added="",deleted="",
                        same="",all_same="",main=MAIN.get(x["pr"],""),main_same="")
            if hit:
                r,z=hit
                key=(x["pr"],z["tag"])
                used.add(key)
                group=images[key]
                present=[a for a in group.values() if a["after"]!=ZERO]
                same=sum(a["after"]==a["snapshot"] for a in present)
                output.update(tag=z["tag"],published=z["published"],committed=r["committed"],
                              release_url=z["url"],oid=z["oid"],status="ancestor",
                              postdated=int(r["committed"]>z["published"]),modified_or_added=len(present),
                              deleted=len(group)-len(present),same=same,
                              all_same=int(same==len(present)) if present else "")
                if output["main"]:
                    a=group[output["main"]]
                    assert a in present
                    output["main_same"]=int(a["after"]==a["snapshot"])
            yield output
    assert set(checks)==seen and set(images)==used


def counts(rows):
    for rule in PATTERNS:
        source=[r for r in rows if r["rule"]==rule]
        for k in ("A","B","C","D","E","F","G","H","followup","long","reference","A_B_confirmed"):
            if k=="A_B_confirmed":
                group=[r for r in source if r["pr"] in PRIMARY]
            else:
                group=[r for r in source if k in r["arm"].split("+")]
            hits=[r for r in group if r["status"]=="ancestor"]
            yield dict(rule=rule,arm=k,n=len(group),matched=len(hits),
                       no_candidate=sum(r["status"]=="no_candidate" for r in group),
                       no_ancestor=sum(r["status"]=="no_ancestor" for r in group),
                       postdated=sum(r["postdated"] for r in hits),
                       main_checked=sum(r["main_same"]!="" for r in hits),
                       main_same=sum(r["main_same"]==1 for r in hits),
                       any_identical=sum(r["same"]>0 for r in hits),
                       all_identical=sum(r["all_same"]==1 for r in hits))


def confirm_heuristics(table):
    record,=[r for r in table if r["pr"]=="952" and r["rule"]=="triple"]
    name="src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py"
    def part(ref):
        tree=ast.parse(git(record["repo"],"show",ref+":"+name))
        found={}
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name.startswith("argmax_"):
                found[node.name]=ast.dump(node)
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Dict):
                for k,v in zip(node.value.keys,node.value.values):
                    if isinstance(k,ast.Constant) and str(k.value).startswith("argmax_"):
                        found[k.value]=ast.dump(v)
        assert len(found)==8
        return found
    assert part(record["merge"])==part(record["oid"])


def exposure(rows):
    ev=[r for r in read(RESULTS/"tables/evidence.csv") if r["arm"] in ("A","B")]
    assert {r["pr"] for r in ev if int(r["confirmed"])}==PRIMARY
    for rule in PATTERNS:
        tags={r["url"]:r for r in rows if r["rule"]==rule}
        for arm,series in [("A","all"),("A","new"),("B","all")]:
            original=[r for r in ev if r["arm"]==arm and series in ("all",r["series"])]
            for name,pred in [
                ("original",lambda t:True),("ancestor",lambda t:t["status"]=="ancestor"),
                ("chronological",lambda t:t["postdated"]==0),
                ("chronological_any",lambda t:t["postdated"]==0 and t["same"]>0),
                ("chronological_all",lambda t:t["postdated"]==0 and t["all_same"]==1)]:
                group=[r for r in original if pred(tags[r["url"]])]
                yield dict(rule=rule,arm=arm,series=series,criterion=name,changes=len(group),
                           complete=sum(int(r["complete"]) for r in group),
                           admitted=sum(int(r["admitted"]) for r in group),
                           confirmed=sum(int(r["confirmed"]) for r in group),
                           prs=" ".join(r["pr"] for r in group if int(r["confirmed"])))


def main(args):
    items=subjects()
    repos={r["repo"] for r in items.values()}
    records=releases(repos)
    if args.metadata:
        assert records==metadata(args.metadata,repos)
    if args.source:
        checks,files=collect(items,records,args.fetch)
        if args.record:
            write_csv(CHECKS,checks)
            write_csv(PATHS,files)
        assert checks==read(CHECKS) and files==read(PATHS)
    table=list(summarize(items,records,read(CHECKS),read(PATHS)))
    summary=list(counts(table))
    if args.source:
        confirm_heuristics(table)
    write_csv(RESULTS/"tables/ship_sensitivity.csv",list(exposure(table)))
    write_csv(RESULTS/"tables/ship.csv",table)
    write_csv(RESULTS/"tables/ship_counts.csv",summary)
    print("Trace",len(items)-1,"examined PRs and one reference",len(records),"published releases")
    print([r for r in summary if r["rule"]=="triple" and r["arm"]=="A_B_confirmed"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--source",action="store_true")
    p.add_argument("--record",action="store_true")
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--metadata",type=Path)
    opts=p.parse_args()
    assert opts.source or not (opts.record or opts.fetch)
    main(opts)
