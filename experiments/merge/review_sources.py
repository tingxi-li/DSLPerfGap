"""Join the later evidence panels with published before/after statements."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .build import HERE
from .design import read
from .stats import write_csv

FILES=dict(I="ggml",J="ort",K="aten",L="lanes",M="lm")
SIZES=dict(I=9,J=20,K=8,L=7,M=8)
# Lines, overall level, basis, attributable forward operator, note.
ANNOTATIONS="""
33137 7-16 op pair pair BF16 RMS normalization on several GPUs
28713 22-61,70-99 both pair gain Relative operator table and paired throughput
25929 1 model gain - Approximate decoding gain on ROCm
18930 3-25 op pair pair Sort durations on a different device
18362 3-16 op pair pair Both paths printed despite subsequent synchronization repair
18343 7-17 op pair pair Explicit comparison of fallback paths in a separate harness
15715 8-45 model pair - End-to-end throughput covering multiple changes
15132 19-24,26-41 both pair gain Relative kernel improvement and measured throughput
10441 9-17 op pair pair Both Argmax levels
2624 1 - - - Model motivation only
2626 1 - - - Model motivation only
2628 1 - - - Model motivation only
3799 3-5 other - - No standalone forward comparison
4012 6 other - - Training-context OneHot numbers excluded from the forward panel
4233 1,7-13 both pair pair Three permutations and aggregate throughput estimate
4753 3-14 other - - No isolated forward values in the text
4989 2-10 both pair gain Operator factor and paired runtime latency across broader edits
6376 8-17 model gain - Relative improvement and CPU control
6561 18-20 model gain - Relative tail latency at batch five
7592 3-14 op pair pair Forward kernel timings without a fully specified shape
8154 1-3 op gain gain Single kernel speed factor and fractions of total time
8408 3-11 display - - Other references linked
8928 1-6 - - - Description of supported permutations
9648 3-17 op pair pair Approximate Tile estimates for one case
10891 3-7 op pair pair A100 transpose with both precisions
11053 3-31 op pair pair Three tables including final vectorized choice
11374 8-16 op gain gain Forward GatherElements relative improvements
12175 6-20 model pair - ORTModule profiling with separate forward numbers and kernel screenshots
13641 5-10 op pair pair Cycle counts on two V100 workloads
38557 1-3 - - - Refers to a different record
46170 56-78 op pair pair Explicit forward V100 measurements
67977 1-3 op pair pair Approximate LayerNorm times with no specified precision
70271 1-4 other - - Named reference ratio does not isolate this landing
83971 1 - - - Linked issue only
107287 1,116-147 op gain gain Mean gain stated and benchmark code provided
122970 12-44 op pair pair Native throughput at the ten visible widths
144679 1 - - - Linked issue only
43354 1-5 - - - Implementation description
97090 19-21,40-54 op pair pair Float histogram data against PyTorch 2.0.0
103314 1-21 op pair pair Custom prefix sum against torch
115013 4-10,13-46 op pair pair Upper triangles against 2.1.1
125362 9-47 op pair pair Depthwise forward CUDA times at two precisions
151917 1-17 - - - Reland notes and an input example for correctness
152380 13-21 op gain gain Reported bandwidth gains by divisibility with screenshots
3356 1 - - - Removed sorting
3465 1-25 - - - Template
3510 1 - - - Split choice described
3814 1-7 display - - Before and after shown in figures
4056 1-25 - - - Template
4140 1-2 - - - Descriptive only
4153 1-3 - - - Descriptive only
4529 1-6 other - - Qualitative memory statement
"""

TABLE=HERE/"review_claims.csv"
PAIRS=HERE/"review_pairs.csv"
PANEL={
    10441:"public",18362:"public",18930:"public",33137:"public",
    4233:"public",9648:"public",10891:"public",11053:"public",13641:"public",
    46170:"panel",67977:"panel",122970:"visible",
    97090:"panel",103314:"panel",115013:"panel",125362:"panel",
}
METRIC={
    4233:("latency","unspecified","fp32 assumed"),
    9648:("latency","unspecified","approximate values and fp32 assumed"),
    10891:("latency","A100","interpret permutation as 0 2 1"),
    11053:("cycles","V100","fp32 assumed and V100 label from first table"),
    13641:("cycles","V100","fp32 assumed"),
    46170:("latency","V100","forward only"),
    67977:("latency","Volta","approximate with two dtype alternatives"),
    122970:("throughput","A100","row count and precision from linked example"),
    97090:("latency","RTX 3080","float histogram only"),
    103314:("latency","A100","fp32 assumed"),
    115013:("latency","RTX 3080","upper triangle, duplicates retained"),
    125362:("latency","unspecified","unit stride and dilation, no padding or bias assumed"),
}
ALTERNATE={97090:"release",103314:"custom",115013:"release"}
APPROX=(67977,9648)


def digest(text):
    return sha256(text.encode()).hexdigest()


def revisions():
    all_urls=set()
    keys=set()
    for f,name in FILES.items():
        source=HERE/(name+("_pairs" if f=="M" else "_revisions")+".csv")
        refs=[r for r in read(source) if r.get("include","1")=="1"]
        assert len(refs)==SIZES[f]
        for r in refs:
            p=int(r["pr"])
            assert r["url"].endswith("/pull/"+str(p)) and r["url"] not in all_urls and p not in keys
            assert len(r["old"])==len(r["new"])==40 and r["old"]!=r["new"]
            all_urls.add(r["url"])
            keys.add(p)
            yield f,p,r


def annotated():
    d={}
    for row in ANNOTATIONS.strip().splitlines():
        p,lines,level,basis,operator,note=row.split(maxsplit=5)
        p=int(p)
        assert p not in d
        d[p]=dict(lines=lines,level=level,basis=basis,operator=operator,note=note)
    assert len(d)==52 and len(PANEL)==16 and set(PANEL)<=set(d)
    return d


def verify_claims(claims):
    by={int(x["pr"]):x for x in claims}
    labels=annotated()
    assert set(by)==set(labels) and len(by)==len(claims)
    held=dict(I="ggml_revisions",K="aten_evidence",L="lanes_evidence",M="lm_frame")
    known={k:{q["pr"]:q for q in read(HERE/(v+".csv"))} for k,v in held.items()}
    for f,p,r in revisions():
        x=by[p]
        assert f==x["frame"] and all(r[k]==x[k] for k in ("old","new","url","op"))
        assert int(x["api_merged"])==int(f not in "KL")
        assert all(x[k]==v for k,v in labels[p].items())
        assert all(0<int(i)<=int(x["nlines"]) for i in re.split("[,-]",x["lines"]))
        assert x["panel"]==PANEL.get(p,"")
        assert all(re.fullmatch("[a-f0-9]{64}",x[k]) for k in ("body_sha","original_sha"))
        assert (x["basis"] in {"gain","pair"})==(x["level"] in {"op","model","both"})
        assert (x["operator"] in {"gain","pair"})==(x["level"] in {"op","both"})
        if x["panel"]:
            assert x["operator"]=="pair"
        if f=="I":
            assert x["body_sha"]==known[f][str(p)]["body_sha256"]
        elif f in "KL":
            assert x["original_sha"]==known[f][str(p)]["body_hash"]
        elif f=="M":
            assert x["original_sha"]==known[f][str(p)]["body_sha"]


def labels(raw):
    ref=annotated()
    for f,p,r in revisions():
        url=r["url"]
        meta=raw[url]
        assert meta["url"]==url and int(meta["number"])==p
        if f not in "KL":
            assert meta["merged"] and meta["merge_commit_sha"]==r["new"]
        text=meta["body"] or ""
        normalized=text.replace("\r","")
        yield dict(frame=f,pr=p,url=url,old=r["old"],new=r["new"],api_merged=int(meta["merged"]),
                   body_sha=digest(normalized),original_sha=digest(text),nlines=len(normalized.splitlines()),
                   op=r["op"],panel=PANEL.get(p,""),**ref[p])


def targets():
    for f in "IJKL":
        source=HERE/(FILES[f]+("_public" if f in "IJ" else "_grid")+".csv")
        for r in read(source):
            p=int(r["pr"])
            if p not in PANEL or f in "KL" and r[PANEL[p]]!="1":
                continue
            if f=="I":
                yield f,p,r,0
            elif f=="J":
                yield f,p,r,int(r["public"])-1
            else:
                for ordinal in map(int,r["ordinal"].split()):
                    yield f,p,r,ordinal


def numbers(p,r,j,L):
    if p==4233:
        a=j+11
        perm,old,new,_=L[a].split("|")
        assert list(map(int,re.findall(r"\d+",perm)))==json.loads(r["extra"])[0]
        return a,a,old,new
    if p==9648:
        assert "550+us" in L[6] and "11+us" in L[17]
        return 6,17,550,11
    if p==10891:
        a=6+j
        assert "FP"+r["dtype"][1:] in L[a]
        old,new=re.findall(r"([\d.]+)us",L[a])
        return a,a,old,new
    if p==11053:
        a,b,h,k=((7,8,5,j) if j<4 else (15,18,13,j-4) if j<10 else (25,28,23,j-10))
        shape,*spec=L[h].split("|")
        assert json.loads(shape)==json.loads(r["shape"])
        assert list(map(int,re.findall(r"\d+",spec[k])))==json.loads(r["extra"])[0]
        assert "old" in L[a] and ("vectorized" in L[b] or "4 ele" in L[b])
        return a,b,L[a].split("|")[k+1],L[b].split("|")[k+1]
    if p==13641:
        a=9+j
        shape,old,new=L[a].split("|")
        assert json.loads(shape.split("]")[0]+"]")==json.loads(r["shape"])
        return a,a,old,new
    if p==46170:
        a,b=72+j*3,59+j*3
        for k in (a,b):
            assert "avg_forward_time" in L[k]
            m,n,*spatial=map(int,re.findall(r"\d+",L[k-1]))
            assert (m,n,math.prod(spatial))==tuple(int(r[v]) for v in ("m","n","spatial"))
        return a,b,*(re.search(r"([\d.]+)us",L[k])[1] for k in (a,b))
    if p==67977:
        a,b=re.findall(r"~(\d+)\s*us",L[2])
        assert int(r["n"])==1024 and int(r["m"])==32*196
        return 2,2,a,b
    if p==122970:
        assert L[14].strip()=="Before" and L[30].strip()=="After"
        values=[]
        for start in (18,34):
            (pos,part),=[(i,L[i].split()) for i in range(start,start+11)
                         if L[i].strip() and L[i].split()[0]==str(j)]
            assert int(float(part[1]))==int(r["n"]) and len(part)==5
            values.append((pos,part[3]))
        (a,old),(b,new)=values
        return a,b,old,new
    if p==97090:
        a=j+43
        n,bins,mode,_,old,new,_=L[a].split("|")
        assert 2**int(n.split("**")[1])==int(r["shape"]) and int(bins)==int(r["params"])
        assert ("random" in mode)==(r["values"]=="wide")
        return a,a,old,new
    if p==103314:
        a=j+10
        dims,old,new,_=L[a].strip(" |").split("|")
        assert "x".join(re.findall(r"\d+",dims))==r["shape"]
        return a,a,old,new
    if p==115013:
        ids=[i for i,line in enumerate(L) if re.search(r"\| (triu_?) \| (\w+) \| (\[[\d, ]+\]) \| (-?\d+) \|",line)]
        assert len(ids)==32
        a=ids[j]
        _,op,dt,dims,k,old,new,*_=map(str.strip,L[a].split("|"))
        assert "x".join(re.findall(r"\d+",dims))==r["shape"]
        assert list(map(int,r["params"].split()))==[1,int(k),int(op=="triu_")]
        assert dt.replace("float","fp").replace("int","i")==r["dtype"]
        return a,a,old,new
    if p==125362:
        a,b=j//2+14,j//2+34
        assert ["fp32","fp16"][j%2]==r["dtype"]
        for k in (a,b):
            row=L[k].split()
            assert int(row[0])==j//2 and len(row)==10
            assert "x".join(str(int(float(x))) for x in row[1:5])==r["shape"]
            assert list(map(int,map(float,row[5:7])))==list(map(int,r["params"].split()))[:2]
        return a,b,L[a].split()[j%2-2],L[b].split()[j%2-2]
    raise ValueError(p)


def mapped(raw,claims):
    docs={int(c["pr"]):[""]+(raw[c["url"]]["body"] or "").replace("\r","").splitlines() for c in claims}
    for f,p,r,j in targets():
        if f=="I":
            metric,device,note="latency",r["device"],"ggml_public in microseconds"
            a,b,old,new=r["old_line"],r["new_line"],r["old_us"],r["new_us"]
            j=int(r["index"])
        else:
            metric,device,note=METRIC[p]
            a,b,old,new=numbers(p,r,j,docs[p])
        assert min(float(old),float(new))>0
        speed=float(new)/float(old) if metric=="throughput" else float(old)/float(new)
        yield dict(frame=f,pr=p,index=int(r["index"]),ordinal=j,device=device,metric=metric,
                   before_line=int(a),after_line=int(b),approx=int(p in APPROX),
                   basis=ALTERNATE.get(p,"reported"),speedup=speed,note=note)


def verify_pairs(pairs,claims):
    counts=Counter()
    nlines={int(x["pr"]):int(x["nlines"]) for x in claims}
    expected=list(targets())
    assert len(pairs)==len(expected)==147
    unique=set()
    areas=defaultdict(set)
    for x,(f,p,r,j) in zip(pairs,expected,strict=True):
        assert x["frame"]==f and p==int(x["pr"]) and int(x["index"])==int(r["index"])
        assert int(x["ordinal"])==(int(r["index"]) if f=="I" else j)
        assert 1<=min(int(x[k]) for k in ("before_line","after_line"))
        assert max(int(x[k]) for k in ("before_line","after_line"))<=nlines[p]
        assert int(x["approx"])==int(p in APPROX) and x["basis"]==ALTERNATE.get(p,"reported")
        assert 0<float(x["speedup"])<math.inf
        if f=="I":
            assert x["device"]==r["device"] and x["metric"]=="latency"
            assert (int(x["before_line"]),int(x["after_line"]))==(int(r["old_line"]),int(r["new_line"]))
            assert math.isclose(float(x["speedup"])*float(r["ratio"]),1,rel_tol=1e-10)
        else:
            assert (x["metric"],x["device"],x["note"])==METRIC[p]
        unique.add((p,int(x["index"])))
        areas[p].add((int(x["before_line"]),int(x["after_line"])))
        counts[f]+=1
    assert {p for p,i in unique}==set(PANEL) and len(unique)==137
    assert counts==dict(I=22,J=26,K=15,L=84)
    assert len(areas[67977])==1


def main():
    parser=ArgumentParser()
    parser.add_argument("--bodies",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    if args.publish and not args.bodies:
        parser.error("--publish needs the body snapshot")
    if args.bodies:
        raw=json.loads(args.bodies.read_text())
        claims=list(labels(raw))
        pairs=list(mapped(raw,claims))
        verify_claims(claims)
        verify_pairs(pairs,claims)
        with TemporaryDirectory() as tmp:
            for file,data in ((TABLE,claims),(PAIRS,pairs)):
                target=Path(tmp)/file.name
                write_csv(target,data)
                if args.publish:
                    file.write_bytes(target.read_bytes())
                else:
                    assert target.read_bytes()==file.read_bytes()
    claims,pairs=list(read(TABLE)),list(read(PAIRS))
    verify_claims(claims)
    verify_pairs(pairs,claims)
    print("Checked",len(claims),"PRs,",len(pairs),"pairs including approximate statements and dtype alternatives")


if __name__=="__main__":
    main()
