"""Revisit the all-site model schedules at request group granularity."""
from .later_contexts import menu,timed
from .stats import data

FIRST=(11053,46170,122970)
TOP=(40941,45312,78409)
BASES=("old","aa")
ARMS=(*BASES,"new")


def triple(samples,prefix=""):
    return {name:samples[prefix+name] for name in ARMS}


def prior(root):
    for c in menu():
        if c.pr not in FIRST:
            continue
        for r in (1,2):
            for i,x in timed(root,c,r,False):
                yield c.pr,c.model,c.case,r,i,triple(x)
    for study in ("warper","coat","bias_full"):
        phase=dict(warper="model",coat="model",bias_full="full")[study]
        for path in sorted((root/study).glob("*-[12].jsonl.gz")):
            for t in data(path):
                if t["kind"]!="time" or t["phase"]!=phase:
                    continue
                x=t["samples"]
                m,r=t["model"],t["run"]
                assert r in (1,2) and t["inner"]==1
                if study=="warper":
                    setting=f'{t["context"]} batch={t["batch"]} prefix={t["prefix"]} k={t["k"]}'
                    for p in TOP:
                        if str(p)+"_new" in x:
                            yield p,m,setting,r,t["doc"],triple(x,str(p)+"_")
                elif study=="coat":
                    setting=f'{t["dtype"]} batch={t["batch"]} together'
                    yield 38602,m,setting,r,t["request"],triple(x,"together-")
                elif t["panel"]=="scope":
                    from .bias_design import CACHED
                    if m not in CACHED:
                        yield 72225,m,f'{t["dtype"]} batch={t["batch"]}',r,t["request"],triple(x)


def supplemental(root):
    from .unflagged_plan import ALL
    from .unflagged_suite import checked
    from .rms_model_plan import MODELS
    from .rms_model_suite import checked as rms
    for r in (1,2):
        for p,m in ALL:
            groups,_=checked(root/"unflagged",p,m,r,root)
            for rows in groups:
                u=rows[0]["c"]
                name=f'{u["context"]} batch={u["batch"]} n={u["length"]} {u["dtype"]}'
                for t in rows:
                    if t["kind"]=="time" and t["phase"]=="full":
                        yield p,m,name,r,0,triple(t["samples"])
        for key in MODELS:
            for t,case,refs,graphs,clocks in rms(root/"rms_model",key,r,root):
                setting=f'{t["context"]} batch={t["batch"]} n={t["prompt"]} prefix={t["prefix"]} bf16'
                yield 77098,key,setting,r,0,triple(clocks["model"]["samples"],"norm_")
