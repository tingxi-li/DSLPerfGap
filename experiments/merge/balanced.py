"""Fixed-count allocation between earlier holdouts and unseen single-argument inputs."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb

from .augment import observed
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .neighbors_report import ticks,pair
from .stats import write_csv,lower_rank


BUDGETS=(2,4,8,16)
DESIGNS=("held","half","edited")
LABELS=("loss","plus2","joint_loss")
PANELS={"later":9,"framework":8}
assert lower_rank(31,(2455+272)*2**5)==3


def old_rows(root,dest):
    """Recompute both control bounds for every prior holdout under the new protocol."""
    old=[t for t in read(dest/"augment_inputs.csv") if t["public"]=="0"]
    keys={(t["frame"],t["pr"],int(t["index"])) for t in old}
    assert len(keys)==len(old)==272
    runs=list(observed(root,keys))
    for v in old:
        f,p,j=v["frame"],v["pr"],int(v["index"])
        phase="direct" if f=="I" else "graph"
        rec=dict(sample=v["sample"],frame=f,pr=p,index=j,phase=phase,valid=1,
                 original_loss=int(v["loss"]),original_alarm=int(v["alarm"]))
        stable=True
        bounds=[]
        for r,current in enumerate(runs):
            t=current[f,p,j]
            assert (t["run"],t["phase"],t["prep"],t["inner"])==(r,phase,"evict",1)
            assert len(t["order"])==31 and all(sorted(x)==sorted(t["samples"]) for x in t["order"])
            samples={k:ticks(x) for k,x in t["samples"].items()}
            screen=pair(samples["old"],samples["new"])
            if r==0:
                rec.update(alarm=int(5*screen["num"]>6*screen["den"]),ratio0=screen["ratio"])
                continue
            aa=pair(samples["old"],samples["aa"])
            check=20/21<=aa["ratio"]<=1.05 or abs(aa["delta"])<2
            rec.update({f"control{r}":aa["ratio"],f"diff{r}":aa["delta"],f"ok{r}":int(check)})
            stable&=check
            for source in ("old","aa"):
                score=screen if source=="old" else pair(samples[source],samples["new"])
                bounds.append(score)
                rec.update({f"{source}{r}_{k}":score[k] for k in ("lo","low","dlo")})
        assert len(bounds)==4
        lo,low,dlo=(min(t[k] for t in bounds) for k in ("lo","low","dlo"))
        rec.update(stable=int(stable),lo=lo,low=low,dlo=dlo,loss=int(stable and lo>1.2),
                   plus2=int(stable and lo>1.2 and dlo>2),joint_loss=int(stable and low>1.2))
        yield rec


def counts(group,key):
    """n, confirmed, alarming, alarming and confirmed."""
    return (len(group),sum(int(x[key]) for x in group),sum(int(x["alarm"]) for x in group),
            sum(int(x["alarm"])*int(x[key]) for x in group))


def draw(pop,take):
    n,loss,warn,dual=pop
    assert 0<=take<=n and 0<=dual<=min(loss,warn) and loss+warn-dual<=n
    denominator=comb(n,take)
    no_loss=F(comb(n-loss,take),denominator)
    alerts={}
    for a in range(max(0,take-n+warn),min(take,warn)+1):
        mass=F(comb(warn,a)*comb(n-warn,take-a),denominator)
        alerts[a]=(mass,F(dual*a,warn) if a else F())
    assert sum(t[0] for t in alerts.values())==1
    return no_loss,alerts


def mix(x,y,left,right):
    """Independent samples, uniform interleaving and censoring at the first alarm."""
    budget=left+right
    assert budget>0
    miss_x,hist_x=draw(x,left)
    miss_y,hist_y=draw(y,right)
    coverage=1-miss_x*miss_y
    alarm=located=tests=F()
    for a,(s,i) in hist_x.items():
        for b,(t,j) in hist_y.items():
            if a+b:
                alarm+=s*t
                located+=s*t*(i+j)/(a+b)
                tests+=s*t*F(budget+1,a+b+1)
            else:
                tests+=s*t*budget
    assert 0<=located<=coverage<=1 and located<=alarm<=1 and 1<=tests<=budget
    return dict(coverage=coverage,located=located,alarm=alarm,unconfirmed=alarm-located,tests=tests)


def pmf(probabilities):
    """Distribution over distinct changes when lists are shuffled independently."""
    out=[F(1)]
    for p in probabilities:
        assert 0<=p<=1
        out=[v*(1-p)+u*p for u,v in zip([F()]+out,out+[F()],strict=True)]
    assert sum(out)==1
    return out


def frozen(old,extra):
    assert {int(t["index"]) for t in old}==set(range(1,17)) and len(old)==16
    assert len(extra)>=27 and len({t["index"] for t in extra})==len(extra)
    sample,p=old[0]["sample"],old[0]["pr"]
    assert all(t["pr"]==p and t["phase"]==old[0]["phase"] for t in old+extra)
    assert all(t["overlap"]=="new" and not t["prior_index"] for t in extra)
    for label in LABELS:
        x,y=(counts(t,label) for t in (old,extra))
        head=dict(sample=sample,pr=p,rule=label,phase=old[0]["phase"],original=sum(t["original_loss"] for t in old))
        for name,group,data in (("held",old,x),("edited",extra,y)):
            head.update({name+"_"+k:v for k,v in zip(("inputs","loss","alarm","both"),data,strict=True)})
            head[name+"_stable"]=sum(int(t["stable"]) for t in group)
        for cap in BUDGETS:
            for design,left in zip(DESIGNS,(cap,cap//2,0),strict=True):
                res=mix(x,y,left,cap-left)
                yield dict(**head,budget=cap,design=design,from_held=left,from_edited=cap-left,**res)


def summarize(raw):
    summary=[]
    chance=[]
    key=("sample","rule","budget","design")
    for args,group in by(raw,key).items():
        sample,rule,k,choice=args
        n=PANELS[sample]
        assert len(group)==n==len({t["pr"] for t in group})
        label=dict(zip(key,args,strict=True))
        row=dict(**label,changes=n)
        for x in ("held","edited"):
            for metric in ("inputs","stable","loss"):
                q=x+"_"+metric
                row[q]=sum(t[q] for t in group)
        for i,j,cat in ((True,True,"both"),(True,False,"held_only"),(False,True,"edited_only"),(False,False,"neither")):
            row[cat]=sum((bool(t["held_loss"]),bool(t["edited_loss"]))==(i,j) for t in group)
        row["union"]=n-row["neither"]
        for metric in ("coverage","located","alarm","unconfirmed","tests"):
            total=sum(t[metric] for t in group)
            row[metric]=total
            if metric in ("coverage","located"):
                dist=pmf(t[metric] for t in group)
                assert sum(i*v for i,v in enumerate(dist))==total
                for i,v in enumerate(dist):
                    chance.append(dict(**label,metric=metric,changes=i,mass=v,at_least=sum(dist[i:])))
        if choice=="held" and k==16:
            assert row["coverage"]==row["both"]+row["held_only"]
        assert row["located"]<=row["coverage"]<=row["union"]
        summary.append(row)
    assert len(summary)==72 and len(chance)==1368
    return summary,chance


def floats(records):
    return [{k:float(v) if isinstance(v,F) else v for k,v in t.items()} for t in records]


def main(root=RESULTS,dest=ROOT):
    before=list(old_rows(root,dest))
    measured=[x for x in read(dest/"neighbors_inputs.csv") if x["primary"]=="1"]
    assert Counter(t["overlap"] for t in measured)=={"held":9,"other":4,"new":2271,"public":171}
    removed=[x for x in measured if x["overlap"] in ("held","other")]
    fresh=by((t for t in measured if t["overlap"]=="new"),("pr",))
    prior=by(before,("pr",))
    assert set(fresh)==set(prior) and len(prior)==17
    rows=[v for k,vals in prior.items() for v in frozen(vals,fresh[k])]
    assert len(rows)==612
    summary,dist=summarize(rows)
    for table,records in (("held",before),("overlap",removed),("changes",rows),("summary",summary),("mass",dist)):
        write_csv(dest/f"balanced_{table}.csv",floats(records))
        print("balanced",table,len(records))


if __name__=="__main__":
    main()
