"""Did recorded PR heads change the same source files as mainline?

Compare the primary implementation with a stricter source inventory.
No GPU, compilation or checkout. Git is used only by --collect.
"""
import argparse
from hashlib import sha1,sha256
import json
from pathlib import Path
import subprocess
from .aten_extract import original_path as native
from .lanes_extract import original_path as apply
from .build import HERE,RESULTS
from .design import read
from .graph_report import ROOT
from .landing import check,load,oid
from .stats import write_csv

PIN=HERE/"later_lineage_sources.csv"
ROLES={"old":"old","new":"new","ancestor":"old","head":"new"}


def source_inventory():
    heads={t["url"]:t for t in read(HERE/"suite_heads.csv")}
    api={t["url"]:t for t in read(HERE/"accounts.csv")}
    inputs={c:{(t["pr"],t["side"]):t for t in read(RESULTS/f)}
            for c,f in (("J","ort_builds.csv"),("I","ggml_build.csv"))}
    revisions={q["url"]:q for table in ("aten_revisions","lanes_revisions","lm_pairs")
               for q in read(HERE/(table+".csv"))}
    for row in check(load()):
        url=row["url"]
        f=row["frame"]
        t=heads[url]
        assert t["pr"]==row["pr"] and t["landing"]==row["new"]
        assert t["head"]==api[url]["head_sha"] and oid(t["head"])
        plan={}
        for side in ("old","new"):
            if f in inputs:
                rec=inputs[f][row["pr"],side]
                if f=="J":
                    assert rec["revision"]==row[side]
                    files=json.loads(rec["inputs"])
                else:
                    assert rec["sha"]==row[side]
                    files={row["path"]:rec["source"]}
            else:
                q=revisions[url]
                assert row[side]==q[side]
                convert={"K":native,"L":apply,"M":lambda x:"lmdeploy/pytorch/kernels/cuda/"+x}[f]
                files={convert(k):v for k,v in json.loads(q[side+"_files"]).items()}
            assert row["path"] in files,(f,row["pr"],side)
            plan[side]=files
        yield row,t["head"],plan


def compact(d):
    return json.dumps(d,sort_keys=True,separators=(",",":"))


def git(path,*args):
    return subprocess.check_output(["git","-C",path,*args])


def history(path,r,head):
    parents=git(path,"rev-list","-1","--parents",r["new"]).decode().split()
    assert parents[:2]==[r["new"],r["old"]]
    if git(path,"rev-parse","--is-shallow-repository").strip()==b"true":
        # Known shallow tag fetches are OK only outside both histories.
        shallow=(path/".git"/"shallow").read_text().splitlines()
        for s in shallow:
            for h in (r["old"],head):
                assert subprocess.call(["git","-C",path,"merge-base","--is-ancestor",s,h])==1
    common,=git(path,"merge-base","--all",r["old"],head).decode().split()
    assert oid(common)
    return dict(old=r["old"],new=r["new"],ancestor=common,head=head),"|".join(parents[1:])


def extract(path,rev,files,measured,ggml):
    # Retain missing paths in the comparison. The parent and landing
    # are verified against the build or extraction manifest, even if
    # their supplemental dependency lists differ.
    listing=git(path,"ls-tree","-z",rev,"--",*sorted(files)).split(b"\0")
    blobs={f:"" for f in files}
    for s in listing:
        if not s:
            continue
        meta,f=s.decode().split("\t")
        mode,kind,blob=meta.split()
        assert f in files and kind=="blob" and oid(blob)
        blobs[f]=blob
        if measured:
            content=git(path,"cat-file","blob",blob)
            assert sha256(content).hexdigest()==files[f],(rev,f)
            assert sha1(f"blob {len(content)}\0".encode()+content,usedforsecurity=False).hexdigest()==blob
    if measured:
        assert all(blobs.values())
    tree=git(path,"rev-parse",rev+":ggml").decode().strip() if ggml else ""
    assert not ggml or oid(tree)
    return compact(blobs),tree


def collect(clones,dest):
    assert not dest.exists()
    raw=[]
    for r,h,plan in source_inventory():
        path=clones/r["repo"].split("/")[1]
        revs,parents=history(path,r,h)
        print(r["frame"],r["pr"],flush=True)
        key=dict(url=r["url"],frame=r["frame"],pr=r["pr"],parents=parents)
        for role,side in ROLES.items():
            blobs,tree=extract(path,revs[role],plan[side],role==side,r["frame"]=="I")
            raw.append(dict(**key,role=role,revision=revs[role],files=blobs,ggml=tree))
    write_csv(dest,raw)
    print(len(raw),"records",dest)




BINDINGS=HERE/"later_lineage_bindings.csv"


def sha(text):
    return sha256(text.encode()).hexdigest()


def public_unit(f,p,side,body):
    from . import aten_extract as k,lanes_extract as l,ort_build as j
    if f=="J":
        visited=set()
        def get(filename):
            visited.add(filename)
            return body[filename].decode()
        result,meta=j.compose(p,j.OPS[p],side,get)
        assert visited==set(body)
        return result,meta["headers"]
    raw={Path(x).name:v for x,v in body.items()}
    assert len(raw)==len(body)
    if f=="K":
        main=raw.pop(k.FILES[k.SELECT[p]]).decode()
        result=k.compose(p,side,main)
        inc=dict(k.header(t,v.decode()) for t,v in raw.items())
    else:
        assert f=="L"
        result=l.compose(p,side,raw)
        inc=l.headers(p,raw)
    return result,json.dumps({n:sha(v) for n,v in inc.items()},sort_keys=True)


def compilation(pr,frame,side,revision,base):
    v=base[frame,pr,side]
    assert v["revision"]==revision
    return v["source" if frame=="J" else "adapted"],v["headers"]


def manifests():
    return {(f,t["pr"],t["side"]):t for f,name in (("J","ort"),("K","aten"),("L","lanes"))
            for t in read(RESULTS/(name+"_builds.csv"))}


def bind(clones,pin,dest):
    assert not dest.exists()
    base=manifests()
    out=[]
    by_url={t["url"]:t for t,h,files in source_inventory()}
    for r in read(pin):
        f=r["frame"]
        if f not in ("J","K","L"):
            continue
        p=r["pr"]
        role=r["role"]
        side=ROLES[role]
        path=clones/by_url[r["url"]]["repo"].split("/")[1]
        body={}
        for k,h in json.loads(r["files"]).items():
            assert oid(h)
            b=git(path,"cat-file","blob",h)
            assert sha1(f"blob {len(b)}\0".encode()+b,usedforsecurity=False).hexdigest()==h
            body[k]=b
        text,headers=public_unit(f,int(p),side,body)
        output=sha(text)
        if role==side:
            assert (output,headers)==compilation(p,f,side,r["revision"],base)
        out.append(dict(url=r["url"],frame=f,pr=p,role=role,revision=r["revision"],inputs=sha(r["files"]),
                        source=output,headers=headers))
    assert len(out)==140
    write_csv(dest,out)
    print(len(out),"extractions",dest)


def validate_bindings(records,rows,base):
    frame=records["old"]["frame"]
    if frame not in ("J","K","L"):
        assert not rows
        return {}
    assert set(rows)==set(ROLES)
    out={}
    for role,side in ROLES.items():
        x,src=rows[role],records[role]
        assert all(x[k]==src[k] for k in ("frame","pr","revision","url","role"))
        assert x["inputs"]==sha(src["files"])
        assert len(x["source"])==64 and x["headers"]
        pair=(x["source"],x["headers"])
        actual=records[side]
        want=compilation(x["pr"],frame,side,actual["revision"],base)
        if actual["files"]==src["files"]:
            assert pair==want
        if role!=side:
            out[side+"_binding"]=int(pair==want)
    return out

def compare(pin=PIN,units=BINDINGS):
    rows=read(pin)
    raw=read(units)
    assert len(raw)==140
    base_units=manifests()
    assert len(rows)==52*len(ROLES)
    result=[]
    names,values={},{}
    for t,head,plan in source_inventory():
        url=t["url"]
        records={r["role"]:r for r in rows if r["url"]==url}
        assert set(records)==set(ROLES)
        base=records["ancestor"]["revision"]
        assert oid(base)
        revs=dict(old=t["old"],new=t["new"],head=head,ancestor=base)
        parents=records["new"]["parents"]
        assert parents.split("|")[0]==t["old"] and all(oid(z) for z in parents.split("|"))
        binding=validate_bindings(records,{t['role']:t for t in raw if t['url']==url},base_units)
        files={}
        for role,side in ROLES.items():
            q=records[role]
            assert q["revision"]==revs[role] and q["parents"]==parents
            assert q["pr"]==t["pr"] and q["frame"]==t["frame"]
            assert (oid(q["ggml"]) if t["frame"]=="I" else q["ggml"]=="")
            blobs=json.loads(q["files"])
            assert set(blobs)==set(plan[side])
            assert all(oid(x) if x else role!=side for x in blobs.values())
            if side==role:
                assert blobs[t["path"]]==t[side+"_file"]
                for path,blob in blobs.items():
                    digest=plan[side][path]
                    assert names.setdefault(blob,digest)==digest and values.setdefault(digest,blob)==blob
            if side!=role and q["revision"]==t[side]:
                assert (q["files"],q["ggml"])==(records[side]["files"],records[side]["ggml"])
            files[role]=blobs
        r=dict(frame=t["frame"],pr=t["pr"],url=url,op=t["op"],path=t["path"],**revs,
               common=int(base==t["old"]),head_parent=int(head in parents.split("|")[1:]))
        primary=listed=scope=True
        for role in ("ancestor","head"):
            side=ROLES[role]
            changed=sorted(k for k in plan[side] if files[role][k]!=files[side][k])
            r[side+"_changed"]="|".join(changed)
            r[side+"_tree_change"]=int(records[role]["ggml"]!=records[side]["ggml"])
            r[side+"_files"]=len(files[role])
            primary &= t["path"] not in changed
            listed &= not changed
            scope &= not changed and not r[side+"_tree_change"]
            if t["frame"]=="I" and changed:
                assert r[side+"_tree_change"]
        r.update(primary=int(primary),listed=int(listed),scope=int(scope),**binding)
        r["generated"]=int(all(binding.values())) if binding else int(scope)
        assert r["generated"]>=r["scope"]
        assert r["scope"]<=r["listed"]<=r["primary"]
        result.append(r)
    assert len(result)==len({t["url"] for t in result})==52
    return result


def sensitivity(data,subjects,panels):
    paired=[t for t in panels if t["exact"]=="1" and t["reported_pass"]=="1"]
    assert len(subjects)==52 and len(panels)==16 and len(paired)==13
    by_url={t["url"]:t for t in data}
    assert set(by_url)=={t["url"] for t in subjects}
    for gate,bag in (("anchor",subjects),("mapped",panels),("paired",paired),
                     ("reported_all",[t for t in paired if t["reported_all"]=="1"]),
                     ("non_alt",[t for t in paired if t["alternatives"]=="0"])):
        for label in ("all","primary","listed","scope","generated"):
            available=[t for t in bag if label=="all" or by_url[t["url"]][label]]
            admitted=[t for t in available if t["admitted"]=="1"]
            harmed=[t for t in admitted if t["confirmed"]=="1"]
            assert all(t["eligible"]=="1" for t in admitted)
            assert all((t["confirmed"]=="1")==(int(t["held_harmed"])>0) for t in admitted)
            dropped=[t for t in bag if t not in available]
            def ids(items):
                return "|".join(map(str,sorted(int(t["pr"]) for t in items)))
            yield dict(gate=gate,scope=label,n=len(available),eligible=sum(int(t["eligible"]) for t in available),
                       admitted=len(admitted),harm=len(harmed),confirmed_prs=ids(harmed),removed=ids(dropped),
                       excluded_confirmed=ids(t for t in dropped if t["confirmed"]=="1"),
                       examples=sum(int(t.get("inputs",1)) for t in admitted),held=16*len(admitted),
                       hits=sum(int(t["held_harmed"]) for t in admitted),
                       repeated=sum(int(t["repeated"]) for t in admitted),
                       repeat_harm=sum(int(t["confirm_repeat"]) for t in harmed))


def main(dest=ROOT):
    data=compare()
    sums=list(sensitivity(data,read(dest/"review_subjects.csv"),read(dest/"review_panels.csv")))
    write_csv(dest/"later_lineage_changes.csv",data)
    write_csv(dest/"later_lineage_panels.csv",sums)
    print(len(data),"mainline changes",len(sums),"scope checks")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path,help="write a new inventory to this path")
    parser.add_argument("--clones",type=Path)
    parser.add_argument("--units",type=Path,help="destination for the reconstructed translation units")
    args=parser.parse_args()
    if args.collect:
        if not args.clones:
            parser.error("--collect requires --clones")
        if not args.units:
            parser.error("--collect requires --units")
        collect(args.clones,args.collect)
        bind(args.clones,args.collect,args.units)
    else:
        main()
