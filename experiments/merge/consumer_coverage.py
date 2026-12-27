"""One evidence ledger for every paired change, with original screen strata fixed."""
from fractions import Fraction as F
from math import comb,isclose
from .graph_report import ROOT,by
from .design import read
from .published_models import CATEGORIES,SIZES,compare,summarize
from .stats import write_csv
from .unflagged_plan import OP,KEYS

NAMES={10441:"Argmax",103314:"Cumsum",115013:"Triu",32396:"LogSoftmax",4233:"Transpose",
       10891:"Transpose",125362:"Depthwise",51131:"PReLU",77098:"RMSNorm"}
MENU={**SIZES,**{p:4*len(v) for p,v in KEYS.items()},77098:16}
assert set(NAMES)==set(OP)|{77098} and len(MENU)==17 and sum(MENU.values())==624
STUDIES=("original","additional","rms")
STRATA={"original":("original",),"additional":("additional",),"rms":("rms",),
        "complement":("additional","rms"),"all":STUDIES}
SIZE={"original":(8,552),"additional":(8,56),"rms":(1,16),"complement":(9,72),"all":(17,624)}
FIELDS=("any_loss","any_gain","both","rejected_draw","only_rejected")
KEYS_MODEL=("pr","model","setting")


def group(p):
    return "original" if p in SIZES else "rms" if p==77098 else "additional"


def all_settings(folder):
    for t in read(folder/"published_deployments.csv"):
        p=int(t["pr"])
        assert p in SIZES
        z=compare(p,t["table"],t,t["status"],t["ratio"],t["setting"])
        assert int(t["eligible"])==z["eligible"]
        if z["eligible"]:
            assert isclose(float(t["pct"]),z["pct"],abs_tol=1e-10)
        yield z
    for f in ("unflagged_settings","rms_model_cells"):
        for t in read(folder/(f+".csv")):
            if f=="rms_model_cells":
                if t["phase"]!="model" or t["contrast"]!="all":
                    continue
                p=77098
                pattern=t["label"]
                value=t["ratio"]
                assert (t["arm"],t["ref"])==("new","old") and int(t["calls_old"])==0
                key=f'{t["context"]} batch={t["batch"]} n={t["prompt"]} prefix={t["prefix"]} bf16'
            else:
                p=int(t["pr"])
                assert p in OP and t["model"] in KEYS[p]
                pattern=t["full_label"]
                value=t.get("full_ratio","")
                key=f'{t["context"]} batch={t["batch"]} n={t["length"]} {t["dtype"]}'
            z=compare(p,f,t,"unresolved" if pattern=="open" else pattern,value,key)
            if f=="unflagged_settings":
                assert int(t["eligible"])==z["eligible"]
            yield z


def draw(count,n):
    total=sum(count[k] for k in CATEGORIES)
    assert total>=n>=1 and min(count[k] for k in CATEGORIES)>=0
    loss,gain,rejected=count["loss"],count["gain"],count["invalid"]+count["unstable"]
    def included(m):
        return 1-F(comb(total-m,n),comb(total,n))
    a,b=included(loss),included(gain)
    return dict(any_loss=a,any_gain=b,both=a+b-included(loss+gain),
                rejected_draw=included(rejected),only_rejected=F(comb(rejected,n),comb(total,n)))


def changes(folder,observed):
    data=read(folder/"published_models.csv")
    assert len(data)==len({v["url"] for v in data})==17
    held=[t for t in read(folder/"balanced_changes.csv")
          if (t["rule"],t["budget"],t["design"])==("loss","2","held")]
    assert len(held)==17 and {int(t["pr"]) for t in held}==set(MENU)
    for v in data:
        p=int(v["pr"])
        local,=[x for x in held if int(x["pr"])==p]
        assert v["phase"]==local["phase"] and local["held_inputs"]=="16" and v["sample"]==local["sample"]
        assert int(v["loss_inputs"])==int(local["held_loss"]) and int(v["selected"])==(p in SIZES)
        assert bool(int(local["held_loss"]))==(p in SIZES)
        if p not in SIZES:
            assert (p==77098)==bool(int(local["edited_loss"]))
        q={k:v[k] for k in ("sample","phase","public","reported","speed")}
        q.update({k:int(local[k]) for k in ("held_inputs","held_loss","held_stable","edited_inputs",
                                            "edited_loss","edited_stable")})
        stats=summarize(observed[p,])
        assert stats["settings"]==MENU[p]
        if p in SIZES:
            assert all(str(value)==v[k] for k,value in stats.items())
        outcome="loss" if stats["loss"] else ("excluded" if not stats["eligible"] else
              "incomplete" if sum(stats[k] for k in ("invalid","unresolved","unstable")) else "all_bounded_or_gain")
        yield dict(pr=p,url=v["url"],op=NAMES.get(p,v["op"]),study=group(p),**q,**stats,
                   any_loss=int(stats["loss"]>0),any_gain=int(stats["gain"]>0),outcome=outcome)


def aggregate(study,members,k):
    out=dict(group=study,k=k,changes=len(members))
    for name in FIELDS:
        out[name]=sum(draw(t,k)[name] for t in members)
    return out


def groups(ledger):
    results=[]
    for sample,parts in STRATA.items():
        members=[t for t in ledger if t["study"] in parts]
        assert (len(members),sum(t["settings"] for t in members))==SIZE[sample]
        for code in ("all","later","framework"):
            q=[t for t in members if code=="all" or t["sample"]==code]
            if not q:
                continue
            out=dict(group=sample,sample=code,changes=len(q))
            for key in ("held_loss","edited_loss","eligible"):
                out[key+"_changes"]=sum(bool(v[key]) for v in q)
            for key in ("held_loss","held_inputs","held_stable","edited_loss","edited_inputs","edited_stable",
                        "settings","eligible","any_loss","any_gain","both",*CATEGORIES):
                out[key]=sum(t[key] for t in q)
            for name in ("excluded","incomplete","all_bounded_or_gain"):
                out[name]=sum(t["outcome"]==name for t in q)
            assert out["changes"]==out["any_loss"]+out["incomplete"]+out["excluded"]+out["all_bounded_or_gain"]
            for k in (1,4):
                a=aggregate(sample,q,k)
                out.update({field+str(k):a[field] for field in FIELDS})
            results.append(out)
    return results


def tables(dest=ROOT):
    observations=list(all_settings(dest))
    assert len(observations)==len(by(observations,KEYS_MODEL))==624
    grouped=by(observations,("pr",))
    ledger=list(changes(dest,grouped))
    key={t["pr"]:t for t in ledger}
    assert key.keys()==set(MENU)
    details=[]
    for t in observations:
        source=key[t["pr"]]
        details.append(dict(study=source["study"],url=source["url"],**t))
    draws=[dict(pr=t["pr"],study=t["study"],k=k,settings=t["settings"],**draw(t,k))
           for t in ledger for k in (1,4)]
    return dict(settings=details,changes=ledger,groups=groups(ledger),draws=draws)


def main(dest=ROOT):
    for tag,values in tables(dest).items():
        rows=[{k:float(v) if isinstance(v,F) else v for k,v in z.items()} for z in values]
        write_csv(dest/f"consumer_{tag}.csv",rows)
        print(tag,len(rows))


if __name__=="__main__":
    main()
