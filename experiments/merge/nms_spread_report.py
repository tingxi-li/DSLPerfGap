"""Reconstruct NMS_SPREAD.md on CPU, including geometry and every compared input."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from .build import RESULTS
from .design import read
from .graph_report import by
from .nms_design import REPEATS, input_seed, labels, seed as public_seed
from .nms_report import effects, order_info
from .nms_spread_design import (FAMILY, GROUPS, MODES, RANK, anchors, certificate, endpoint,
                                grid, key, packed, seed, transformed, unpacked)
from .nms_validate import details, output, passed, path_info, phase_records, source
from .stats import pair, write_csv


def paired(base,comparison,eligible,time,smoke=False):
    t=time["samples"]
    a,d,b=comparison.old,comparison.duplicate,comparison.new
    assert set(eligible)==set(t)=={a,b,d}
    aa=pair(t[a],t[d])
    rank=1 if smoke else RANK
    row=dict(base,pr=comparison.pr,name=comparison.name,old=a,new=b,
             valid=int(all(eligible.values())),active=1,aa=aa["ratio"],aa_us=aa["delta"],
             stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
             first=sum(q.index(a)<q.index(b) for q in time["order"]),rank=rank)
    for src,prefix in [(a,""),(d,"dup_")]:
        rs=dict(**pair(t[src],t[b]),**order_info(t[src],t[b],rank))
        row.update({prefix+k:v for k,v in rs.items()})
    return row


def verify_case(out,block,x,g,which,r,expected,anchor,smoke):
    assert len(block)==6 and all(q["key"]==key(x,g,which) for q in block)
    head=block[0]
    phase,comparison=endpoint(x)
    names=labels((comparison,))
    assert head["ancestor"]==x.key and head["input_seed"]==input_seed(x,3 if smoke else r)
    assert head["mode"]==which
    assert (head["anchor"] is not None)==(g==1 and which=="draw")
    info,paths=head["info"],head["paths"]
    details(info,paths,names)
    output(info,head["reference"])
    assert info==expected[0] and head["spread"]==expected[1]
    if g==1 and which=="draw" and not smoke:
        assert info==anchor
    assert info["invalid_area"]==0
    if which=="rank":
        assert info["ties"]==0
    cross,mem,time=phase_records(block,phase,names,3 if smoke else REPEATS,1,1 if smoke else 3,info)
    base=dict(key=head["key"],panel="spread",phase=phase,run=r,n=x.n,classes=x.classes,
              geometry=g,distribution=which)
    keep=head["reference"]
    ok={k:bool(keep["exact"] and passed(info,paths,cross,k)) for k in names}
    same=keep["same_set"] and all(q["same_set"] for q in paths.values())
    same &= all(v["same_set"] for z in cross for v in z.values())
    out["inputs"].append(dict(**base,ancestor=x.key,**head["spread"],
        stocked=int(keep["exact"]),valid=int(all(ok.values())),same_set=int(same),
        **{k:info[k] for k in ("kept","ties","kept_ties","boxes","scores","labels","oracle","occupancy")}))
    for k in names:
        out["arms"].append(dict(**base,arm=k,valid=int(ok[k]),peak_bytes=mem[k],
            median_us=median(time["samples"][k]),exact=int(all(z[k]["exact"] for z in cross)),
            same_set=int(all(z[k]["same_set"] for z in cross)),**path_info(paths,k)))
    out["runs"].append(paired(base,comparison,ok,time,smoke))


def collect(folder,smoke=False):
    assert len(list(grid(False)))*8==FAMILY and RANK==6
    out={k:[] for k in ("inputs","arms","runs")}
    for r in range(1 if smoke else 3):
        blocks=source(folder/f"shift-{r}.jsonl.gz",dict(run=r,smoke=smoke,panel="spread"),seed(3 if smoke else r))
        lookup={z[0]["key"]:z for z in blocks}
        assert len(lookup)==len(blocks) and set(lookup)=={key(*t) for t in grid(smoke)}
        attached={}
        for x in anchors():
            encoded=lookup[key(x,1,"draw")][0]["anchor"]
            bundle=unpacked(encoded,x.n)
            assert packed(bundle)==encoded
            box,scores,idx=bundle
            assert np.all((box[:,:2]>=0)&(box[:,:2]<1)) and np.all((box[:,2:]>=10)&(box[:,2:]<11))
            assert ((scores>=0)&(scores<1)).all() and np.all((idx>=0)&(idx<max(1,x.classes)))
            attached[x.key]=bundle
        prior={}
        if not smoke:
            checks=source(RESULTS/"nms_bench"/f"public-{r}.jsonl.gz",dict(run=r,smoke=False,panel="public"),
                          public_seed("public",r),True)
            prior={q[0]["key"]:q[0]["info"] for q in checks}
            assert len(prior)==21
        for x,g,which in grid(smoke):
            array,indices,metadata=transformed(attached[x.key],g,which)
            desc=certificate(array,indices)
            verify_case(out,lookup[key(x,g,which)],x,g,which,r,(desc,metadata),prior.get(x.key),smoke)
    for group in by(out["inputs"],("run","ancestor","grid")).values():
        a,b=sorted(group,key=lambda t:t["distribution"])
        assert (a["distribution"],b["distribution"])==MODES
        assert all(a[k]==b[k] for k in ("boxes","labels","oracle","kept","occupied"))
    for group in by(out["inputs"],("run","ancestor","distribution")).values():
        for k in ("scores","labels"):
            assert len({t[k] for t in group})==1
    return out


def linked(samples,rows,public):
    public_id={(t["key"],t["name"]):t for t in public if t["panel"]=="public"}
    terms=by(samples,("key",))
    index={t["key"]:t for t in rows}
    assert len(index)==len(rows)==len(list(grid(False)))
    for x,g,m in grid(False):
        t=index[key(x,g,m)]
        base=index[key(x,1,m)]
        historical=public_id[x.key,t["name"]]
        cases=terms[t["key"],]
        assert len(cases)==3 and all(z["ancestor"]==x.key for z in cases)
        count=[z["kept"] for z in cases]
        assert t["valid"]==min(z["valid"] for z in cases)
        def flip(tag):
            return int({t[tag],base[tag]}=={"gain","loss"})
        yield dict(**t,ancestor=x.key,grid=g,kept_min=min(count),kept_max=max(count),
                   ties_max=max(z["ties"] for z in cases),kept_ties_max=max(z["kept_ties"] for z in cases),
                   same_set=min(z["same_set"] for z in cases),anchor=base["decision"],anchor_ratio=base["ratio"],
                   public=historical["decision"],public_ratio=historical["ratio"],
                   reversal=flip("decision"),strict_flip=flip("strict"),
                   to_loss=int(base["decision"]=="gain" and t["decision"]=="loss"))


def summaries(observed):
    for (m,),group in sorted(by(observed,("distribution",)).items()):
        assert len(group)==5*(len(GROUPS)+1)
        anchors_=[q for q in group if q["grid"]==1]
        assert len(anchors_)==5
        stats=Counter(q["decision"] for q in group)
        usable={"gain","loss","open"}
        yield dict(distribution=m,planned=len(group),eligible=sum(stats[w] for w in usable),
                   **{w:stats[w] for w in ("gain","loss","open","unstable","invalid")},
                   order_only=sum(t["decision"]=="invalid" and t["same_set"] for t in group),
                   anchor_gains=sum(t["decision"]=="gain" for t in anchors_),
                   anchor_matches=sum(t["decision"]==t["public"] for t in anchors_),
                   comparable=sum(t["grid"]!=1 and {t["anchor"],t["decision"]}<=usable for t in group),
                   reversed=sum(t["reversal"] for t in group),strict=sum(t["strict_flip"] for t in group),
                   settings=len({t["ancestor"] for t in group if t["reversal"]}))


def main(smoke=None):
    out=collect(smoke or RESULTS/"nms_spread",smoke is not None)
    print("Valid comparisons",Counter(r["valid"] for r in out["runs"]))
    if smoke:
        print("Preflight",Counter((r["distribution"],r["valid"],r["same_set"]) for r in out["inputs"]))
        return
    dest=RESULTS/"tables"
    out["effects"]=list(linked(out["inputs"],list(effects(out["runs"])),read(dest/"nms_effects.csv")))
    out["summary"]=list(summaries(out["effects"]))
    for k,t in out.items():
        write_csv(dest/f"nms_spread_{k}.csv",t)
        print(k,len(t))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    main(cli.parse_args().smoke)
