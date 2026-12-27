"""J3c. Match decoder requests before differencing the measured PR penalties."""
from math import comb
from statistics import median

from .design import read
from .graph_report import ROOT
from .stats import write_csv
from .zoo_design import menu
from .zoo_inputs import REPS,identity
from .zoo_report import percentile

EFFECTS=("new","fix","aa")


def pairs():
    grid=menu(10)
    for b in (1,4):
        for s in (512,1024):
            for e in (-1,1):
                yield ("below" if e<0 else "above"),(b,s+e),(b,s)
    for b,s in grid:
        if b==4 and (1,2*s) in grid:
            yield "equal_elements",(1,2*s),(b,s)


def same_request(run,j,b1,b2):
    x=identity(10,run,j,b1)
    y=identity(10,run,j,b2)
    k=min(b1,b2)
    assert x[:k]==y[:k]
    return k


def indexed(rows):
    d={}
    for x in rows:
        if int(x["entry"])!=10 or x["base"]!="old" or x["arm"] not in EFFECTS:
            continue
        phase=x["phase"]
        request=int(x["request"]) if phase=="model" else None
        key=(int(x["run"]),int(x["batch"]),int(x["size"]),phase,x["arm"],request)
        assert key not in d
        d[key]=x
    return d


def sign_test(values):
    n=len(values)
    k=max(sum(x>0 for x in values),sum(x<0 for x in values))
    # Count ties against either direction.
    return min(1.,2*sum(comb(n,j) for j in range(k,n+1))/(2**n))


def measurements(d,arm,kind,x,y,r):
    b1,s1=x
    b2,s2=y
    g=dict(contrast=kind,b1=b1,t1=s1,b2=b2,t2=s2,arm=arm,run=r)
    for j in range(REPS):
        common=same_request(r,j,b1,b2)
        def extract(case,phase="model"):
            return d[(r,*case,phase,arm,j if phase=="model" else None)]
        def contrast(phase):
            return float(extract(y,phase)["delta"])-float(extract(x,phase)["delta"])
        z=contrast("model")
        a=extract(x)
        c=extract(y)
        single=contrast("single")
        steady=contrast("repeated")
        yield dict(**g,request=j,common=common,penalty1=float(a["delta"]),penalty2=float(c["delta"]),
                   model_delta=z,single=single,repeated=steady,
                   residual=z-single,steady_residual=z-steady,
                   pp=(float(c["ratio"])-float(a["ratio"]))*100,
                   aa=max(abs(float(q["aa"])-1) for q in (a,c)))


def reduce(q):
    assert len(q)==REPS and len({z["single"] for z in q})==1
    first=q[0]
    row={k:first[k] for k in
         ("contrast","b1","t1","b2","t2","arm","run","common","single","repeated")}
    for k in ("model_delta","penalty1","penalty2","residual","steady_residual","pp"):
        p=percentile([z[k] for z in q])
        row.update({k:p["ratio"],k+"_lo":p["lo"],k+"_hi":p["hi"]})
    row["aa"]=median(z["aa"] for z in q)
    return row


def summarize(rows,samples):
    a,b,c=rows
    assert [q["run"] for q in rows]==[0,1,2]
    out={k:a[k] for k in ("contrast","b1","t1","b2","t2","arm","common")}
    out.update(stable=int(max(b["aa"],c["aa"])<.01),aa=max(b["aa"],c["aa"]))
    for k in ("model_delta","penalty1","penalty2","residual","steady_residual","pp","single","repeated"):
        out[k]=(b[k]+c[k])/2
        if k+"_lo" in b:
            out[k+"_lo"]=min(b[k+"_lo"],c[k+"_lo"])
            out[k+"_hi"]=max(b[k+"_hi"],c[k+"_hi"])
        for q in rows:
            out[k+str(q["run"])]=q[k]
    d=[q["model_delta"] for q in samples if q["run"] in (1,2)]
    assert len(d)==2*REPS
    p=sign_test(d)
    return dict(**out,positive=sum(v>0 for v in d),negative=sum(v<0 for v in d),
                n=len(d),sign_p=p,adjusted=min(1.,p*len(EFFECTS)*len(list(pairs()))),
                direction="unstable" if not out["stable"] else "positive" if out["model_delta_lo"]>0 else
                "negative" if out["model_delta_hi"]<0 else "unresolved")


def main(dest=ROOT):
    idx=indexed(read(dest/"zoo_pairs.csv"))
    obs,run,summary=[],[],[]
    for kind,x,y in pairs():
        for arm in EFFECTS:
            q=[list(measurements(idx,arm,kind,x,y,r)) for r in range(3)]
            m=[reduce(z) for z in q]
            samples=sum(q,[])
            obs.extend(samples)
            run.extend(m)
            summary.append(summarize(m,samples))
    assert len(summary)==36 and len(obs)==756
    for key,rows in (("requests",obs),("runs",run),("summary",summary)):
        write_csv(dest/f"zoo_contrast_{key}.csv",rows)
    print("Paired decoder contrasts",len(summary),len(obs))


if __name__=="__main__":
    main()
