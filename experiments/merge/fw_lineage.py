"""Check the PR tip and base against the pair actually benchmarked.

The default is offline and rebuilds tables. --collect is a separate Git
and CPU-only build step, never required to read the archived measurements.
"""
from argparse import ArgumentParser
from hashlib import sha1
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .build import HERE, RESULTS
from .design import read
from .framework_frame import ATTEMPT,git,verify
from . import framework_build as fw
from .framework_check import validate_manifest
from .graph_report import ROOT
from .stats import write_csv

ROLES={"parent":"old","landing":"new","ancestor":"old","head":"new","api_base":"old"}
ACTUAL={"old":"parent","new":"landing"}
REVIEW={"old":"ancestor","new":"head"}
INPUT="fw_lineage_sources.csv"
ELF="fw_lineage_objects.csv"
PARTS="fw_lineage_sections.csv"


def inventory():
    entries=verify()
    meta={int(x["pr"]):x for x in read(HERE/"framework_records.csv")}
    builds={(int(x["pr"]),x["side"]):x for x in validate_manifest()}
    for p in sorted(entries):
        t,m=entries[p],meta[p]
        assert m["project"]==t["project"] and t["op"]==ATTEMPT[p]
        yield p,t,m,{side:builds[p,side] for side in ACTUAL}


def gitsha(content):
    return sha1(f"blob {len(content)}\0".encode()+content,usedforsecurity=False).hexdigest()


def bindings(p,t,m,baseline):
    from . import framework_paddle as pd,framework_flow as of
    project=t["project"]
    engine=pd if project=="pd" else of
    assert git(project,"rev-parse","--is-shallow-repository").strip()==b"false"
    parents=git(project,"rev-list","-1","--parents",m["landing"]).decode().split()
    assert parents[:2]==[m["landing"],m["parent"]]
    ancestor,=git(project,"merge-base","--all",m["parent"],m["head"]).decode().split()
    for role,side in ROLES.items():
        rev=ancestor if role=="ancestor" else m[role]
        assert git(project,"rev-parse","--verify",rev+"^{commit}").decode().strip()==rev
        source=fw.Raw(dict(t,**{side:rev}),side)
        unit=engine.generate(p,side,source)
        ref=baseline[side]
        links=(["libcudnn.so.9@"+version("nvidia-cudnn-cu12")] if unit.dnn else [])
        links.extend(fw.check_dep(token) for token in unit.links)
        assert "|".join(links)==ref["links"] and "|".join(unit.types)==ref["types"]
        assert set(source.files)==set(json.loads(ref["files"]))
        blobs={k:gitsha(v) for k,v in source.files.items()}
        hashes={k:fw.digest(v) for k,v in source.files.items()}
        tree=git(project,"ls-tree",rev,"--",*sorted(source.files)).decode().splitlines()
        assert all(x.split()[1]=="blob" for x in tree)
        assert {x.split()[3]:x.split()[2] for x in tree}==blobs
        yield dict(pr=p,project=project,role=role,side=side,revision=rev,parents="|".join(parents[1:]),
                   types=ref["types"],links=ref["links"],source=fw.digest(fw.code(unit)),
                   files=json.dumps(hashes,sort_keys=True),blobs=json.dumps(blobs,sort_keys=True))


def inspect(p,t,side,o,r):
    # Only the pinned, manually inspected source differences are compiled.
    from .clean_code import package
    assert (p,side) in {(32396,"old"),(32396,"new"),(38992,"new")}
    rel=f"{p}-{side}/operator.so"
    with TemporaryDirectory() as name:
        directory=Path(name)
        info,parts=[],[]
        for key,entry in (("measured",o),("rebuild",o),("review",r)):
            if key=="measured":
                where=fw.DIRECTORY
                binary=entry["library"]
            else:
                where=directory/key
                q={p:dict(t,**{side:entry["revision"]})}
                with patch.object(fw,"DIRECTORY",where):
                    out=fw.build(p,side,q)
                assert out["source"]==entry["source"] and out["files"]==entry["files"]
                assert all(out[k]==o[k] for k in ("arch","flags","nvcc","compiler","host","exports","types","links"))
                binary=out["library"]
            obj,code=package(where,rel)
            assert binary==obj["binary"]
            head=dict(pr=p,side=side,arm=key)
            info.append(dict(**head,revision=entry["revision"],source=entry["source"],**obj,sections=len(code)))
            parts.extend(dict(**head,**c) for c in code)
        return info,parts


def collect(target):
    target.mkdir(parents=True,exist_ok=True)
    assert all(not (target/file).exists() for file in (INPUT,ELF,PARTS))
    sources,objects,sections=[],[],[]
    for p,t,m,base in inventory():
        entries={q["role"]:q for q in bindings(p,t,m,base)}
        sources.extend(entries.values())
        for side,original in base.items():
            o=entries[ACTUAL[side]]
            assert all(original[k]==o[k] for k in ("revision","files","source"))
            candidate=entries[REVIEW[side]]
            if original["source"]!=candidate["source"]:
                print("Rebuild",p,side,flush=True)
                obj,parts=inspect(p,t,side,original,candidate)
                objects.extend(obj)
                sections.extend(parts)
    for path,rows in ((INPUT,sources),(ELF,objects),(PARTS,sections)):
        write_csv(target/path,rows)
        print(path,len(rows))


def valid_hex(x,n):
    assert re.fullmatch("[0-9a-f]{"+str(n)+"}",x)


def filecheck(rows,base,file_ids,git_ids):
    assert set(rows)==set(ROLES)
    same_commit={}
    for role,side in ROLES.items():
        x=rows[role]
        q=base[side]
        valid_hex(x["source"],64)
        assert x["types"]==q["types"] and x["links"]==q["links"]
        files=json.loads(x["files"])
        blobs=json.loads(x["blobs"])
        assert set(files)==set(blobs)==set(json.loads(q["files"]))
        if role==ACTUAL[side]:
            assert (x["files"],x["source"])==(q["files"],q["source"])
        for f,d in files.items():
            valid_hex(d,64)
            valid_hex(blobs[f],40)
            assert file_ids.setdefault(blobs[f],d)==d
            assert git_ids.setdefault(d,blobs[f])==blobs[f]
        key=(side,x["revision"])
        value=x["source"],x["files"],x["blobs"]
        assert same_commit.setdefault(key,value)==value


def verify_objects(tag,table,parts,base,candidate):
    arms=("measured","rebuild","review")
    h={}
    signatures={}
    out={}
    for arm in arms:
        k=(*tag,arm)
        x=table.pop(k)
        assert (x["source"],x["revision"])==tuple((candidate if arm=="review" else base)[j]
                                                  for j in ("source","revision"))
        for field in ("host","binary"):
            valid_hex(x[field],64)
        assert int(x["size"])>int(x["host_size"])>0
        if arm=="measured":
            assert x["binary"]==base["library"]
        a=parts.pop(k,[])
        assert len(a)==int(x["sections"])
        assert len({(s["cubin"],s["index"]) for s in a})==len(a)
        for s in a:
            assert s["arch"]==base["arch"]=="80" and int(s["size"])>0 and int(s["size"])%16==0
            valid_hex(s["symbol"],64)
            valid_hex(s["text"],64)
        h[arm]=(x["host_size"],x["host"])
        signatures[arm]=[(s["cubin"],s["index"],s["symbol"],s["size"],s["text"]) for s in a]
        out[arm+"_n"]=len(a)
        out[arm+"_bytes"]=sum(int(s["size"]) for s in a)
    assert signatures["measured"]==signatures["rebuild"] and h["measured"]==h["rebuild"]
    by_symbol=[{(a,c):d for a,b,c,n,d in signatures[k]} for k in ("measured","review")]
    assert all(len(t)==len(signatures[k]) for t,k in zip(by_symbol,("measured","review"),strict=True))
    left,right=by_symbol
    out.update(shared=len(left.keys()&right.keys()),
               changed=sum(left[s]!=right[s] for s in left.keys()&right.keys()),
               same_host=int(h["review"]==h["measured"]),
               same_device=int(signatures["review"]==signatures["measured"])
               if signatures["review"] or signatures["measured"] else "")
    return dict(pr=tag[0],side=tag[1],**out)


def compare(root=HERE):
    raw=read(root/INPUT)
    objs=read(root/ELF)
    table={(int(x["pr"]),x["side"],x["arm"]):x for x in objs}
    assert len(table)==len(objs)
    parts={}
    for z in read(root/PARTS):
        parts.setdefault((int(z["pr"]),z["side"],z["arm"]),[]).append(z)
    cases=[]
    built=[]
    file_ids,git_ids={},{}
    assert len(raw)==len(ATTEMPT)*len(ROLES)
    for p,t,m,base in inventory():
        rows={r["role"]:r for r in raw if int(r["pr"])==p}
        filecheck(rows,base,file_ids,git_ids)
        ancestor=rows["ancestor"]["revision"]
        parents=rows["landing"]["parents"].split("|")
        assert parents[0]==m["parent"] and len(set(parents))==len(parents)
        for rev in [*parents,ancestor]:
            valid_hex(rev,40)
        for role,x in rows.items():
            assert x["side"]==ROLES[role] and x["project"]==t["project"]
            assert x["revision"]==(ancestor if role=="ancestor" else m[role])
            assert x["parents"].split("|")==parents
        record=dict(pr=p,project=t["project"],op=t["op"],url=m["url"],
                    parent=m["parent"],landing=m["landing"],head=m["head"],
                    api_base=m["api_base"],ancestor=ancestor,n_parents=len(parents),
                    head_parent=int(m["head"] in parents[1:]),
                    base_parent=int(m["api_base"]==m["parent"]),
                    base_ancestor=int(m["api_base"]==ancestor),common_parent=int(m["parent"]==ancestor))
        for role in ("ancestor","head","api_base"):
            r=rows[role]
            side=r["side"]
            q=base[side]
            a,b=(json.loads(z["files"]) for z in (q,r))
            changed=sorted(name for name in a if a[name]!=b[name])
            record[role+"_diff"]="|".join(changed)
            record[role+"_same"]=int(r["source"]==q["source"])
            assert changed or record[role+"_same"]
            if role!="api_base" and not record[role+"_same"]:
                built.append(verify_objects((p,side),table,parts,q,r))
        record.update(exact_files=int(not (record["ancestor_diff"] or record["head_diff"])),
                      exact_source=record["ancestor_same"]*record["head_same"],
                      api_files=int(not (record["api_base_diff"] or record["head_diff"])),
                      api_source=record["api_base_same"]*record["head_same"])
        cases.append(record)
    assert not table and not parts
    return cases,built


def totals(cases,dest):
    changes=read(dest/"framework_changes.csv")+read(dest/"framework_public.csv")
    reported=read(dest/"fw_published_panels.csv")
    for stage,gate,cohort,rules in [
        *[(phase,gate,[t for t in changes if t["gate"]==gate and t["phase"]==phase],rules)
          for phase in ("graph","direct") for gate,rules in
          (("dev",("primary",)),("public",("primary","guarded","every")))],
        ("graph","reported",reported,("paired","all_pass","strict"))]:
        assert cohort
        assert len(set(q["pr"] for q in cohort))==len(cohort)
        for mode in ("all","exact_files","exact_source","api_files","api_source"):
            frame={str(x["pr"]) for x in cases if mode=="all" or x[mode]}
            bag=[q for q in cohort if q["pr"] in frame]
            for rule in rules:
                ready=[q for q in bag if int(q[rule])]
                assert all(int(q["complete"]) for q in ready)
                bad=[int(q["pr"]) for q in ready if int(q["harm"])]
                yield dict(phase=stage,gate=gate,criterion=rule,mode=mode,
                           n=len(bag),complete=sum(int(q["complete"]) for q in bag),
                           admitted=len(ready),harm=len(bad),robust=sum(int(q["robust"]) for q in ready),
                           examples=sum(int(q["examples"]) for q in ready),held=16*len(ready),
                           hits=sum(int(q["hits" if gate=="reported" else "harmful_inputs"]) for q in ready),
                           losses="|".join(map(str,sorted(bad))),
                           removed="|".join(map(str,sorted(int(q["pr"]) for q in cohort if q["pr"] not in frame))))


def main(dest=ROOT):
    cases,built=compare()
    sums=list(totals(cases,dest))
    write_csv(dest/"fw_lineage_changes.csv",cases)
    write_csv(dest/"fw_lineage_compiled.csv",built)
    write_csv(dest/"fw_lineage_panels.csv",sums)
    print(len(cases),"landings",len(built),"differing sides",len(sums),"sensitivity rows")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path,help="rederive provenance into a new directory")
    options=parser.parse_args()
    if options.collect is not None:
        collect(options.collect)
    else:
        main()
