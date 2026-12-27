"""Same-image changes in the local and model effects of each NMS revision."""
from itertools import product
from statistics import mean, median

from .build import RESULTS
from .design import read
from .graph_report import by
from .nms_cases import CONFIGS, PAIRS, MODELS, sites
from .nms_detector_report import order
from .stats import write_csv

METRICS = ("relative","absolute","scaled","full")
CHOICES = tuple(product((0,1), repeat=2))
KEY = ("model","pr","change")
FAMILY = len(PAIRS)*len(MODELS)*(len(CONFIGS)-1)*len(METRICS)*len(CHOICES)*2
assert FAMILY == 2240


def endpoints(records, duplicate):
    model = records["full"]["model"]
    ops = [records[p] for p in sites(model)]
    goal = records["full"]
    def base(row):
        return float(row["dup_us" if duplicate else "old_us"])
    def effect(row, key):
        return float(row[key+"_dup" if duplicate else key])
    old = sum(base(op) for op in ops)
    micro = sum(effect(op,"delta") for op in ops)
    assert min(old,base(goal))>0
    relative = sum(base(op)*(effect(op,"ratio")-1) for op in ops)/old
    return dict(relative=relative*100, absolute=micro, scaled=micro*100/base(goal),
                full=(effect(goal,"ratio")-1)*100)


def group(records):
    result = {}
    for t in records:
        model = t["model"]
        p = int(t["pr"] or 0)
        if p==0 or t["scope"]!=("all" if t["phase"]=="full" else "site"):
            continue
        obs = result.setdefault((model,p,int(t["slot"])),{}).setdefault(t["config"],{})
        assert t["phase"] not in obs
        obs[t["phase"]] = t
    return result


def paired(records):
    for (model,pr,slot),cfg in sorted(group(records).items()):
        assert set(cfg)==set(CONFIGS)
        for c in CONFIGS:
            assert set(cfg[c])=={"full",*sites(model)}
        (run,img), = {(int(t["run"]),int(t["image_id"])) for op in cfg.values() for t in op.values()}
        for a,b,change in zip(CONFIGS[:-1],CONFIGS[1:],("score","limit"),strict=True):
            goal = [cfg[c]["full"] for c in (a,b)]
            head = dict(model=model,pr=pr,change=change,before=a,after=b,run=run,slot=slot,
                        image_id=img,valid=int(all(int(o["valid"]) for c in (a,b) for o in cfg[c].values())),
                        switches=int(any(int(o["active"]) for o in goal)),
                        aa_pp=(float(goal[1]["aa"])-float(goal[0]["aa"]))*100)
            for x,y in CHOICES:
                left,right = endpoints(cfg[a],x),endpoints(cfg[b],y)
                yield dict(**head,parents=f"{x}-{y}",**{k:right[k]-left[k] for k in METRICS})


def bounds(sets,k):
    screen = []
    separate = []
    joint = []
    for lab,rows in sorted(sets.items()):
        part = [[t[k] for t in rows if t["run"]==r] for r in range(3)]
        assert all(len(t)==12 for t in part)
        screen.append(median(part[0]))
        for values in part[1:]:
            separate.append(order(values))
        joint.append(order(part[1]+part[2],FAMILY))
    assert sorted(sets)==["0-0","0-1","1-0","1-1"]
    return dict(screen=screen[0], prediction=int(min(screen)>0)-int(max(screen)<0),
                point=mean(z[0] for z in separate[:2]),
                lo=min(z[1] for z in separate),hi=max(z[2] for z in separate),
                joint_lo=min(z[1] for z in joint),joint_hi=max(z[2] for z in joint),
                nneg=sum(o[k]<0 for o in sets["0-0"] if o["run"]),
                npos=sum(o[k]>0 for o in sets["0-0"] if o["run"]))


def direction(stats, gap=0, pooled=True):
    if stats["lo"]>gap and (not pooled or stats["joint_lo"]>gap):
        return 1
    if stats["hi"]<-gap and (not pooled or stats["joint_hi"]<-gap):
        return -1
    return 0


def results(observations,effects):
    base = {}
    for t in effects:
        if not int(t["pr"] or 0) or t["scope"]!=("all" if t["phase"]=="full" else "site"):
            continue
        key = (t["model"],int(t["pr"]),t["config"],t["phase"])
        assert key not in base
        base[key] = t["decision"]
    for (m,p,c),block in sorted(by(observations,KEY).items()):
        choice = {tag:v for (tag,),v in by(block,("parents",)).items()}
        main = choice["0-0"]
        assert all(len(v)==len({t["image_id"] for t in v})==36 for v in choice.values())
        a,b = main[0]["before"],main[0]["after"]
        status = [base[m,p,f,z] for f in (a,b) for z in ("full",*sites(m))]
        aa = [median(t["aa_pp"] for t in main if t["run"]==r) for r in (1,2)]
        active = sum(t["switches"] for t in main if t["run"]!=0)
        valid = sum(t["valid"] for t in main)
        assert (valid==36)==("invalid" not in status)
        mask = ("invalid" if valid<36 else "unstable" if "unstable" in status else
                "inactive" if not active else "aa_shift" if max(map(abs,aa))>=1 else "eligible")
        for k in METRICS:
            stats = bounds(choice,k)
            keep = mask=="eligible"
            yield dict(model=m,pr=p,change=c,before=a,after=b,metric=k,
                       valid=valid,switched=active,aa1=aa[0],aa2=aa[1],state=mask,**stats,
                       separate=direction(stats,pooled=False) if keep else "",
                       robust=direction(stats) if keep else "",
                       over1=direction(stats,1) if keep and k=="full" else "")


def comparisons(effects):
    for key,group in sorted(by(effects,KEY).items()):
        tests = {t["metric"]:t for t in group}
        assert len(tests)==len(group)==len(METRICS)
        target = tests["full"]
        for gate in ("separate","robust","over1"):
            goal = target[gate]
            for k in METRICS[:-1]:
                observed = tests[k]["prediction"]
                label = target["state"]
                if label=="eligible":
                    label = ("open" if not goal else "abstain" if not observed else
                             "correct" if observed==goal else "wrong")
                yield dict(**dict(zip(KEY,key)),gate=gate,metric=k,screen=observed,goal=goal,label=label)


def main(dest=RESULTS/"tables"):
    obs = list(paired(read(dest/"nms_model_requests.csv")))
    data = list(results(obs,read(dest/"nms_model_effects.csv")))
    comp = list(comparisons(data))
    assert len(obs)==70*36*4 and len(data)==70*4 and len(comp)==70*3*3
    for name,records in (("differences",obs),("contrasts",data),("direction",comp)):
        key="nms_model_"+name
        write_csv(dest/(key+".csv"),records)
        print(key,len(records))


if __name__=="__main__":
    main()
