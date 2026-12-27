"""Offline checks on paired NMS and host allocation experiments."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean,median

import numpy as np

from .build import RESULTS
from .graph_report import by
from .nms_heap_plan import ARMS,BLOCKS,CENTERS,DATA,MODES,PAIRS,mask,policy,schedule,seed
from .nms_validate import details,output,phase_records,source
from .stats import data,lower_rank,write_csv

KEY=("mode","geometry","n","phase","pr")
FAMILY=len(DATA)*len(MODES)*len(PAIRS)*2*2*2
assert FAMILY==864


def inputs(info,n,geometry):
    a=np.arange(n,dtype=np.float32)
    x=a*2 if geometry=="disjoint" else np.zeros_like(a)
    z=np.zeros_like(x)
    y=np.stack([x,z,x+1,z+1],axis=1)
    values=dict(boxes=y,scores=1-a/32768,labels=np.zeros(n,dtype=np.int64),
                oracle=np.arange(n if geometry=="disjoint" else 1,dtype=np.int64))
    assert info["n"]==n and info["kept"]==len(values["oracle"]) and info["threshold"]==.7
    assert info["invalid_area"]==info["ties"]==0 and info["sizes"]==[n]
    for k,v in values.items():
        assert sha256(v.tobytes()).hexdigest()==info[k]


def band(times):
    a=sorted(times)
    k=lower_rank(len(a),2)
    q=lower_rank(len(a),FAMILY)
    assert 0<q<=k
    return dict(ratio=median(a),lo=a[k-1],hi=a[-k],joint_lo=a[q-1],joint_hi=a[-q])


def ratio(a,b):
    return [v/u for u,v in zip(a,b,strict=True)]


def test(times,triple):
    a,d,b=[times[t] for t in triple]
    aa=median(ratio(a,d))
    shift=median(y-x for x,y in zip(a,d,strict=True))
    out=dict(aa=aa,aa_us=shift,stable=int(1/1.05<=aa<=1.05 or abs(shift)<2),
             old_us=median(a),new_us=median(b),dup_us=median(d),
             delta=median(y-x for x,y in zip(a,b,strict=True)))
    for part,suffix in ((a,""),(d,"_dup")):
        out.update({k+suffix:v for k,v in band(ratio(part,b)).items()})
    return out


def process(root,mode,r,smoke):
    path=root/f"{mode}-{r}.jsonl.gz"
    lib=data(path)[1]
    assert lib["tunables"]==policy(mode) and lib["page"]==4096 and lib["glibc"]
    settings=dict(mode=mode,run=r,smoke=smoke)
    records=source(path,settings,seed(r))
    obs=[]
    probes=[]
    for block,(n,geom) in zip(records,schedule(r,smoke),strict=True):
        assert all(t["n"]==n and t["geometry"]==geom for t in block)
        assert len(block)==10
        head=block[0]
        info,paths=head["info"],head["paths"]
        inputs(info,n,geom)
        details(info,paths,ARMS["op"])
        output(info,head["reference"])
        for phase,names in ARMS.items():
            isop=phase=="op"
            checks,_,clock=phase_records(block,phase,names,3 if smoke else BLOCKS,1,1 if smoke else 3,
                                          info if isop else None)
            tag=dict(mode=mode,geometry=geom,n=n,phase=phase,run=r,bytes=mask(n),
                     boundary=lib["tunables"].get("MALLOC_MMAP_THRESHOLD_",""),
                     glibc=lib["glibc"],page=lib["page"])
            for j,c in enumerate(checks):
                for arm,h in c.items():
                    if not isop:
                        assert h["bytes"]==mask(n) and not h["pinned"]
                    assert h["faults"]>=0
                    probes.append(dict(**tag,moment=("before","after")[j],arm=arm,exact=int(h["exact"]),
                                       faults=h["faults"],maps=h["maps"],mapped=h["mapped"]))
            for pr,triple in PAIRS.items():
                if not set(triple)<=set(names):
                    continue
                valid=all(c[u]["exact"] for c in checks for u in triple)
                if isop:
                    valid=valid and head["reference"]["exact"] and all(paths[u]["exact"] for u in triple[::2])
                if smoke:
                    assert valid
                    continue
                old,dup,new=triple
                timings=test(clock["samples"],triple)
                obs.append(dict(**tag,pr=pr,old=old,duplicate=dup,new=new,valid=int(valid),**timings))
    return obs,probes


def classify(lo,hi):
    return "loss" if lo>1.2 else "gain" if hi<1/1.1 else "open"


def verdict(g):
    screen,a,b=sorted(g,key=lambda z:z["run"])
    assert [t["run"] for t in (screen,a,b)]==[0,1,2]
    valid=all(t["valid"] for t in g)
    stable=a["stable"] and b["stable"]
    est={k:mean((a[k],b[k])) for k in ("ratio","ratio_dup","old_us","new_us","dup_us","delta")}
    for k in ("lo","hi","joint_lo","joint_hi"):
        fn=min if k.endswith("lo") else max
        est[k]=fn(z[k+s] for z in (a,b) for s in ("","_dup"))
    reject="invalid" if not valid else "unstable" if not stable else ""
    return dict(valid=int(valid),stable=int(stable),screen=screen["ratio"],**est,
                decision=reject or classify(est["lo"],est["hi"]),
                strict=reject or classify(est["joint_lo"],est["joint_hi"]))


def effects(obs,probes):
    aux=by(probes,KEY[:4])
    for key,g in sorted(by(obs,KEY).items()):
        tag=dict(zip(KEY,key))
        h=g[0]
        row=dict(**tag,bytes=h["bytes"],boundary=h["boundary"],old=h["old"],new=h["new"],**verdict(g))
        for base in ("old","new"):
            subset=[t for t in aux[key[:4]] if t["arm"]==h[base] and t["run"]]
            assert len(subset)==4
            row[base+"_faults"]=median(t["faults"] for t in subset)
            row[base+"_mapped"]=sum(t["mapped"]>=h["bytes"] for t in subset)
        yield row


def transitions(left,right):
    for name in ("geometry","pr","phase"):
        assert left[name]==right[name]
    tag=dict(geometry=left["geometry"],pr=left["pr"],phase=left["phase"],
             mode1=left["mode"],mode2=right["mode"],n1=left["n"],n2=right["n"],
             relation="size" if left["mode"]==right["mode"] else "allocator")
    for k in ("decision","strict"):
        a,b=left[k],right[k]
        tag[k+"1"],tag[k+"2"]=a,b
        tag[k+"_flip"]=int({a,b}=={"loss","gain"})
    tag["old_multiple"]=right["old_us"]/left["old_us"]
    tag["new_multiple"]=right["new_us"]/left["new_us"]
    return tag


def differences(rows):
    for key,g in sorted(by(rows,KEY[:2]+KEY[3:]).items()):
        v={q["n"]:q for q in g}
        for k in (*CENTERS,16385):
            if k in v and k-1 in v:
                yield transitions(v[k-1],v[k])
    for key,g in sorted(by(rows,KEY[1:]).items()):
        v={q["mode"]:q for q in g}
        assert set(v)==set(MODES)
        for a,b in combinations(MODES[1:],2):
            yield transitions(v[a],v[b])


def main(args):
    if args.smoke:
        process(args.smoke,"middle",0,True)
        print("Preflight passed")
        return
    obs=[]
    probes=[]
    for run in range(3):
        for mode in MODES:
            u,v=process(RESULTS/"nms_heap",mode,run,False)
            obs.extend(u)
            probes.extend(v)
    assert len({t["glibc"] for t in obs})==1
    results=list(effects(obs,probes))
    diff=list(differences(results))
    assert len(results)==108 and len(obs)==324 and len(probes)==1944
    assert len(diff)==60+81
    for name,values in (("runs",obs),("probes",probes),("effects",results),("transitions",diff)):
        print("nms_heap_"+name,len(values))
        write_csv(RESULTS/"tables"/("nms_heap_"+name+".csv"),values)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",type=Path)
    main(cli.parse_args())
