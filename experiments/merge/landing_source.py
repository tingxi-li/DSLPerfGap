"""Rebuild the Git evidence for I through M. No training or performance measurements."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
import subprocess as sp

from .build import HERE
from .landing import CUTOFF,FIX,REPOS,SEMVER,TABLES,TIP,load,official,oid,qualify,selected
from .stats import write_csv


def run(path,*args,binary=False,stdin=None):
    v=sp.check_output(["git","-C",str(path),*args],input=stdin)
    return v if binary else v.decode().strip()


def stamp(path,ref):
    v=run(path,"log","-1","--format=%ct",ref)
    return datetime.fromtimestamp(int(v),timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def advert(meta,name):
    refs={}
    for line in (meta/f"tags_{name}.txt").read_text().splitlines():
        sha,ref=line.split()
        assert ref.startswith("refs/tags/") and oid(sha)
        k=ref[10:]
        refs[k]=sha
    return {k:refs.get(k+"^{}",v) for k,v in refs.items() if not k.endswith("^{}")}


def release(z,repo,target):
    tag=z["tag_name"]
    assert not any(c.isspace() for c in tag)
    return dict(repo=repo,tag=tag,oid=target,id=z["id"],published=z["published_at"],
                pre=int(z["prerelease"]),draft=int(z["draft"]),link=z["html_url"])


def tagged(repo,meta,tags):
    name=repo.split("/")[1]
    raw=json.loads((meta/f"release_{name}_1.json").read_bytes())
    assert len(raw)<100
    for z in raw:
        k=z["tag_name"]
        if re.fullmatch(SEMVER,k) and z.get("published_at") and z["published_at"]<CUTOFF:
            yield release(z,repo,tags[k])


def location(root,sym,source):
    repo=REPOS[sym]
    name=repo.split("/")[1]
    path=root/name
    assert run(path,"rev-parse","--git-dir")
    for v in source:
        sha=v["new"]
        assert run(path,"rev-parse",sha+"^1")==v["old"]
        v["landed"]=stamp(path,sha)
        if sym=="I" or sym=="J" or sym=="M":
            assert run(path,"merge-base","--is-ancestor",sha,"HEAD")==""
    if run(path,"rev-parse","--is-shallow-repository")=="true":
        assert sym=="J"
        shallow=(path/".git/shallow").read_text().splitlines()
        ref=run(path,"rev-parse","HEAD")
        assert not any(includes(path,n,ref) for n in shallow)
    return path


def has(path,ref):
    command=["git","-C",str(path),"cat-file","--batch-check=%(objecttype)"]
    from os import environ
    return sp.check_output(command,env={**environ,"GIT_NO_LAZY_FETCH":"1"},
                           input=(ref+"\n").encode()).strip()==b"commit"


def fetch(path,ref,allowed):
    if has(path,ref):
        return
    if not allowed:
        raise FileNotFoundError((path,ref))
    print("Fetch",path.name,ref[:12],flush=True)
    run(path,"-c","pack.threads=2","fetch","-q","--no-tags","--filter=tree:0",
        "--no-write-fetch-head","--recurse-submodules=no","origin",ref)
    assert has(path,ref)


def includes(path,first,second):
    for v in (first,second):
        assert has(path,v)
    ret=sp.run(["git","-C",str(path),"merge-base","--is-ancestor",first,second])
    assert ret.returncode in (0,1)
    return int(ret.returncode==0)


def first_build(path,meta,source,tags):
    commits=run(path,"rev-list","--first-parent",TIP).splitlines()[::-1]
    idx={c:j for j,c in enumerate(commits)}
    assert len(commits)==len(idx)
    candidates=[(idx[ref],tag,ref) for tag,ref in tags.items() if re.fullmatch("b[0-9]+",tag) and ref in idx]
    start=min(idx[t["new"]] for t in source)
    menu=[dict(rank=j,tag=tag,oid=ref) for j,tag,ref in sorted(candidates) if j>=start]
    for t in source:
        past=idx[t["new"]]
        t.update(rank=past,tip=TIP,last=len(commits)-1,
                 trail=sha256(("\n".join(commits[past:])+"\n").encode()).hexdigest())
    return menu


def builds(path,menu,source,meta,fetch_api):
    for t in source:
        hit=next((a for a in menu if a["rank"]>=t["rank"]),None)
        if not hit:
            continue
        tag=hit["tag"]
        api=meta/f"release_llama_{tag}.json"
        if not api.is_file() and fetch_api:
            url=f'https://api.github.com/repos/{t["repo"]}/releases/tags/{tag}'
            status=sp.check_output(["curl","-sSL","--retry","2","-o",str(api),"-w","%{http_code}",url])
            if status not in (b"200",b"404"):
                api.unlink()
                raise RuntimeError((tag,status))
        z=json.loads(api.read_bytes())
        evidence={}
        if "id" in z:
            assert z["tag_name"]==tag
            ev=release(z,t["repo"],hit["oid"])
            evidence={k:ev[k] for k in ("id","published","pre","draft","link")}
        else:
            assert z["message"]=="Not Found"
        yield dict(url=t["url"],tag=tag,oid=hit["oid"],distance=hit["rank"]-t["rank"],
                   contains=includes(path,t["new"],hit["oid"]),target_time=stamp(path,hit["oid"]),
                   **evidence)


def tags_for(path,menu,source,allowed):
    for z in source:
        for t in qualify(z,menu):
            target=t["oid"]
            fetch(path,target,allowed)
            if (path/".git/shallow").exists():
                for boundary in (path/".git/shallow").read_text().splitlines():
                    assert not includes(path,boundary,target)
            status=includes(path,z["new"],target)
            row=dict(url=z["url"],tag=t["tag"],oid=target,contains=status,
                     target_time=stamp(path,target))
            if z["frame"]=="J" and z["pr"]=="11053":
                row["contains_fix"]=includes(path,FIX,target)
            yield row
            if status:
                break


def contents(path,source,versions):
    # Resolve only a tree entry, never the file content. The main path
    # is fixed before inspecting the tag.
    for z in source:
        def file(ref):
            key=run(path,"ls-tree",ref,"--",z["path"])
            if not key:
                return ""
            kind,typ,h,p=key.split(maxsplit=3)
            assert typ=="blob" and p==z["path"] and oid(h)
            return h
        z.update(old_file=file(z["old"]),new_file=file(z["new"]))
        if z["frame"]=="J" and z["pr"]=="11053":
            z["fix_file"]=file(FIX)
        for w in versions:
            if w["url"]==z["url"] and w["contains"]:
                w["file"]=file(w["oid"])


def gather(root,meta,allowed):
    decisions=list(selected())
    releases,out,build=[],[],[]
    for repo,items in groupby(decisions,key=lambda z:z["repo"]):
        group=list(items)
        sym=group[0]["frame"]
        path=location(root,sym,group)
        tags=advert(meta,path.name)
        if sym=="I":
            build=first_build(path,meta,group,tags)
            observed=list(builds(path,build,group,meta,allowed))
        else:
            menu=sorted(tagged(repo,meta,tags),key=lambda t:t["published"])
            releases.extend(menu)
            observed=list(tags_for(path,menu,group,allowed))
        print("Tag observations",repo,len(group),len(observed),sum(t["contains"] for t in observed),flush=True)
        contents(path,group,observed)
        out.extend(observed)
    return dict(sources=decisions,releases=releases,builds=build,candidates=out)


def recheck(root,allowed):
    # A second independent walk needs only the fixed menu and Git objects.
    # The published date and tag list stay fixed even if the remote ref moves.
    from .landing import check
    d=load()
    assert len(list(check(d)))==52
    for repo,entries in groupby(d["sources"],key=lambda z:z["repo"]):
        originals=list(entries)
        sym=originals[0]["frame"]
        group=[dict(z) for z in originals]
        path=location(root,sym,group)
        urls={z["url"] for z in group}
        retained=[r for r in d["candidates"] if r["url"] in urls]
        if sym=="I":
            tags={t["tag"]:t["oid"] for t in d["builds"]}
            build=first_build(path,None,group,tags)
            assert [(t["tag"],str(t["rank"])) for t in build]==[
                    (t["tag"],t["rank"]) for t in d["builds"]]
            observed=[]
            for z in group:
                t=next(r for r in retained if r["url"]==z["url"])
                observed.append(dict(t,contains=includes(path,z["new"],t["oid"]),
                                     target_time=stamp(path,t["oid"])))
        else:
            observed=list(tags_for(path,d["releases"],group,allowed))
        contents(path,group,observed)
        clean=lambda u:{k:str(v) for k,v in u.items() if str(v)!=""}
        assert list(map(clean,group))==list(map(clean,originals))
        assert list(map(clean,observed))==list(map(clean,retained))
        print("Validated local histories",repo,len(group),len(observed))


def cli():
    p=ArgumentParser()
    p.add_argument("--clones",type=Path,required=True)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--recheck",action="store_true")
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    if args.recheck:
        assert not args.write and not args.metadata
        return recheck(args.clones,args.fetch)
    if args.metadata is None:
        p.error("--metadata is required for a new menu")
    results=gather(args.clones,args.metadata,args.fetch)
    if args.write:
        for k,v in results.items():
            write_csv(HERE/f"landing_{k}.csv",v)
    old=load()
    for k in TABLES:
        clean=lambda r:{a:str(b) for a,b in r.items() if b!="" and b is not None}
        assert list(map(clean,old[k]))==list(map(clean,results[k])),k
        print("Verified",k,len(old[k]))


if __name__=="__main__":
    cli()
