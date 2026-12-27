"""Link operator comparisons reported in PR bodies to release dimensions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import geometric_mean

from .build import HERE,RESULTS
from .design import TABLE,read
from .stats import write_csv

TARGETS = set(TABLE)-{48,82}
GROUPED = (100,131,136)
COUNTS = {36:16,41:8,79:75,83:96,85:6,91:9,98:8,100:28,129:56,131:40,136:30,151:4,153:2}
RANGES = {
    36:(34,70),41:(70,96),79:(27,27),83:(33,33),85:(12,12),91:(37,37),98:(76,76),100:(17,83),
    129:(56,56),131:(33,80),136:(28,65),151:(53,53),153:(25,25),
}
assert set(COUNTS)==set(RANGES)==TARGETS


def token(value):
    return float(value.replace("*","").strip("\x60 ").split()[0])


def table(word):
    assert word.strip().startswith("|")
    return [x.strip() for x in word.strip().strip("|").split("|")]


def parse(i,a,b):
    if i in (36,41):
        m=re.compile(r"^(.*?), duration: ([\d.]+) us")
        key,old=m.match(a).groups()
        right,new=m.match(b).groups()
        assert key==right
        if i==36:
            for k,v in (("normal_distribution(std=1)","normal1"),("normal_distribution(std=5)","normal5")):
                key=key.replace(k,v)
        return key,token(old),token(new),1
    if i in GROUPED:
        left,right=[list(map(float,x.split())) for x in (a,b)]
        assert left[:3 if i==100 else 4]==right[:3 if i==100 else 4]
        if i==100:
            key,j=(int(left[1]*left[2]),),4
        if i==131:
            key,j=(int(left[2]*left[3]),int(left[1]*128)),6
        if i==136:
            key,j=(int(left[1]*left[2]),int(left[3]/2)),4
        return key,left[j],right[j],1
    c=table(a)
    if i==79:
        key,x,y=(int(c[0]),int(c[1])),5,3
    if i==83:
        key,x,y=(c[0].replace(" ",""),c[1],int(c[2])),3,6
    if i==85:
        key,x,y=(int(c[0]),),2,1
    if i in (91,153):
        key,x,y=(int(c[0]),),1,2
    if i==98:
        key,x,y=c[0],2,3
    if i==129:
        key,x,y=(int(c[0]),int(c[1]),c[2]),3,4
    if i==151:
        key,x,y=(int(c[0]),),2,3
    return key,token(c[x]),token(c[y]),int(c[1]) if i==98 else 1


def identity(i,params):
    p=params
    if i==36:
        return "vocab_size: {vocab_size}, batch_size: {batch_size}, distrib: {distribution}, k: {k}".format(**p)
    if i==41:
        assert p["top_p"]==.8
        return "vocab_size: {vocab_size}, batch_size: {batch_size}".format(**p)
    if i==79:
        return p["item_size"],p["batch_size"]
    if i==83:
        return f'{p["num_qo_heads"]},{p["num_kv_heads"]}',str(p["is_neox"]),p["batch_size"]
    if i==85:
        return p["size"],
    if i==91:
        return p["batch_size"],
    if i==98:
        return p["name"]
    if i==129:
        return p["num_tokens"],p["hidden_size"],"half" if p["dtype"]=="float16" else p["dtype"]
    if i==131:
        return p["num_tokens"],p["hidden_size"]
    if i==136:
        return p["num_tokens"],p["d"]
    assert i in (100,151,153)
    return p["num_tokens"],


def measure(values):
    assert values and min(values)>0
    ratio=geometric_mean(values)
    return dict(n=len(values),gain=1/ratio,worst=max(values),slower=sum(x>1 for x in values),
                gains=sum(x<=1/1.1 for x in values),loss=sum(x>1.2 for x in values),
                admit=int(ratio<=1/1.1 and max(values)<=1.2))


def extract(bodies):
    coded={r["url"]:r["body_sha"] for r in read(HERE/"claims.csv")}
    urls={int(r["id"]):r["url"] for r in read(HERE/"merges.csv")}
    workloads={(int(r["id"]),int(r["index"])):json.loads(r["params"]) for r in read(HERE/"workloads.csv")}
    source,matched=[],[]
    for i in sorted(TARGETS):
        url=urls[i]
        body=bodies[url]["body"].replace("\r","")
        digest=hashlib.sha256(body.encode()).hexdigest()
        assert digest==coded[url]
        lines=body.splitlines()
        old,new=RANGES[i]
        buckets=defaultdict(list)
        total=[]
        for j in range(COUNTS[i]):
            a,b=old+j,new+j
            k,u,v,weight=parse(i,lines[a-1],lines[b-1])
            assert u>0 and v>0
            buckets[k].append((a,b,v/u,weight))
            total.append(v/u)
        assert i in GROUPED or len(buckets)==COUNTS[i]
        source.append(dict(id=i,url=url,body_sha=digest,**measure(total)))
        keys=set()
        for idx in TABLE[i]:
            key=identity(i,workloads[i,idx])
            assert key not in keys and key in buckets,(i,key)
            keys.add(key)
            rows=buckets[key]
            ratios=[z[2] for z in rows]
            matched.append(dict(id=i,index=idx,url=url,body_sha=digest,
                                old_lines=" ".join(str(x[0]) for x in rows),
                                new_lines=" ".join(str(x[1]) for x in rows),
                                factorizations=len(rows),min_ratio=min(ratios),max_ratio=max(ratios),
                                new_old=geometric_mean(ratios),calls=rows[0][3] if i==98 else None))
    return source,matched


def assemble(dest):
    coded={r["url"]:r["body_sha"] for r in read(HERE/"claims.csv")}
    orig={int(r["id"]):r for r in read(HERE/"panel_summary.csv")}
    assert set(orig)==TARGETS
    selected={(int(r["id"]),int(r["index"])):r for r in read(HERE/"panel_overlap.csv")}
    assert set(selected)=={(i,j) for i in TARGETS for j in TABLE[i]}
    screens={int(r["id"]):r for r in read(dest/"prs.csv") if r["study"]=="cohort"}
    pairs={(int(r["id"]),int(r["index"])):r for r in read(dest/"pairs.csv") if r["study"]=="cohort"}
    rows=[]
    for i in sorted(TABLE):
        t=screens[i]
        r=dict(id=i,pr=t["pr"],url=t["url"],scope="product" if i in GROUPED else "dimensions",
               comparable=int(i in TARGETS),overlap=len(TABLE[i]),outside=int(t["n"])-len(TABLE[i]))
        overlap=[pairs[i,j] for j in TABLE[i]]
        assert all(x["valid"]=="1" and x["documented"]=="1" for x in overlap)
        if i in TARGETS:
            source=orig[i]
            a=[selected[i,j] for j in TABLE[i]]
            assert all(z["url"]==t["url"] and coded[t["url"]]==z["body_sha"] for z in [source,*a])
            assert int(source["n"])==COUNTS[i]
            r.update({"panel_"+k:type(v)(source[k]) for k,v in measure([1.0]).items()})
            r.update({"reported_"+k:v for k,v in measure([float(z["new_old"]) for z in a]).items()})
            r["equivalent_rows"]=sum(int(z["factorizations"]) for z in a)
        for trial in range(3):
            r.update({f"trial{trial}_"+k:v for k,v in measure([float(z["ratio"+str(trial)]) for z in overlap]).items()})
        untested=[x for (p,j),x in pairs.items() if p==i and x["documented"]=="0"]
        assert len(untested)==r["outside"]
        r["confirmed_outside"]=sum(int(x["harmed"]) for x in untested)
        r["confirmed_inside"]=sum(int(x["harmed"]) for x in overlap)
        rows.append(r)
    return rows


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--bodies",type=Path)
    arg.add_argument("--record",action="store_true")
    opts=arg.parse_args()
    if opts.bodies:
        summary,overlap=extract(json.loads(opts.bodies.read_text()))
        if opts.record:
            write_csv(HERE/"panel_summary.csv",summary)
            write_csv(HERE/"panel_overlap.csv",overlap)
        else:
            for name,v in (("summary",summary),("overlap",overlap)):
                for x,y in zip(v,read(HERE/f"panel_{name}.csv"),strict=True):
                    assert {k:str(w) if w is not None else "" for k,w in x.items()}==y
    assert not opts.record or opts.bodies
    output=assemble(RESULTS/"tables")
    write_csv(RESULTS/"tables/panels.csv",output)
    print(len(output),"panels",sum(x["comparable"] for x in output),"with pairs")
