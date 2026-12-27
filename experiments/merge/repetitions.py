"""Within a budget of 34 pairs, compare one input to two without reducing checks."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import permutations
from statistics import mean, median

from .analyze import THRESH, DEFAULT
from .build import RESULTS
from .design import read
from .orders import eligible, path, prefix
from .policies import POLICIES
from .stats import data, write_csv


def grouped(rows,*keys):
    table = defaultdict(list)
    for x in rows:
        table[tuple(x[k] for k in keys)].append(x)
    return dict(table)


def extract(row,cell,wall):
    assert row["valid"] and len(row["checks"])==10 and int(cell["valid"])
    samples = row["samples"]
    old, new = samples["old"],samples["new"]
    assert len(old)==len(new)==len(row["order"])==31
    ratios = [b/a for a,b in zip(old,new,strict=True)]
    gaps = [b-a for a,b in zip(old,new,strict=True)]
    out = dict(index=row["index"],label=int(cell["harmed"]),name=cell["name"])
    for k in (14,31):
        r = median(ratios[:k])
        delta = median(gaps[:k])
        out[k] = dict(event_us=sum(old[:k])+sum(new[:k]),ratio=r,delta=delta,
                      alarm=int(r>THRESH),plus2=int(r>THRESH and delta>2))
    if wall:
        assert 0 < row["prefix14"] <= row["prefix31"]
        for k in (14,31):
            out[k]["seconds"]=row["prefix"+str(k)]
    else:
        assert out[31]["alarm"] == int(cell["alarm"])
    return out


def strategy(ordered, rule, truth, wall):
    """One fixed ordered prefix. Score equal allocation and first-alarm cost."""
    n = len(ordered)
    pairs = 14 if n==2 else 31
    assert n*(pairs+3)==34
    t = [r[pairs] for r in ordered]
    alarm = [i for i,x in enumerate(t) if x[rule]]
    stops = alarm[0]+1 if alarm else n
    assert not any(x["label"] for x in ordered) or truth
    alert = int(bool(alarm))
    located = int(bool(alarm) and ordered[alarm[0]]["label"])
    result = dict(hit=alert*truth, miss=(1-alert)*truth, false=alert*(1-truth),
                  located=located, alert=alert, unsupported=alert-located,
                  located_any=int(any(ordered[i]["label"] for i in alarm)), checks=10*n,
                  invoked_pairs=n*(pairs+3), checked_before_stop=10*stops,
                  invoked_to_stop=stops*(pairs+3), event_us=sum(x["event_us"] for x in t),
                  stop_event_us=sum(x["event_us"] for x in t[:stops]))
    if wall:
        result.update(elapsed=sum(x["seconds"] for x in t),stop_elapsed=sum(x["seconds"] for x in t[:stops]))
    return result


def score(orders,inputs,truth,wall=False):
    for cap in (1,2):
        for rule in ("alarm","plus2"):
            choices = [o[:cap] for o in orders]
            scores = [strategy([inputs[i] for i in seq],rule,truth,wall) for seq in choices]
            selection = " ".join(str(i) for i in choices[0]) if len(orders)==1 else ""
            yield dict(cap=cap,n_inputs=len(choices[0]),rule=rule,first_indices=selection,
                       draws=len(scores),**{k:mean(r[k] for r in scores) for k in scores[0]})


def replay(root,dest,actual):
    prs = eligible(dest)
    lookup = {(c["study"],int(c["id"]),int(c["index"])):c for c in read(dest/"pairs.csv")}
    for (arm,i),p in sorted(prs.items()):
        truth = int(p["harm"])
        initial = {k:c for (a,b,k),c in lookup.items() if (a,b)==(arm,i) and not int(c["dev"])}
        assert len(initial)==int(p["n_held"])
        if not actual:
            records = data(root/arm/f"{i}-0.jsonl.gz")
            inputs = {x["index"]:extract(x,initial[x["index"]],False)
                      for x in records if x["kind"]=="time" and x["index"] in initial}
            assert inputs.keys()==initial.keys()
        for policy in POLICIES:
            for r in range(3 if actual else 1):
                if actual:
                    items = data(path(root/"orders",arm,i,policy,r))
                    timed = [x for x in items if x["kind"] in ("time","failed")]
                    expected = [int(x["index"]) for x in prefix(arm,i,policy,r)]
                    assert [x["index"] for x in timed]==expected
                    if not all(x.get("valid") for x in timed):
                        # The original orders table retains every failure.
                        continue
                    inputs = {x["index"]:extract(x,initial[x["index"]],True) for x in timed[1:]}
                    orders = [expected[1:]]
                elif policy=="uniform":
                    orders = list(permutations(sorted(inputs),min(2,len(inputs))))
                else:
                    orders = [sorted(inputs,key=lambda k:int(initial[k][policy]))[:2]]
                for result in score(orders,inputs,truth,actual):
                    yield dict(study=arm,id=i,pr=p["pr"],trial=r,policy=policy,harm=truth,**result)


def summary(rows,actual):
    keys = ("study","policy","rule","cap")
    for k,group in grouped(rows,*keys).items():
        prs = grouped(group,"id")
        repeats = 3 if actual else 1
        valid = [g for g in prs.values() if len(g)==repeats]
        assert all({p["trial"] for p in g}==set(range(repeats)) for g in valid)
        positives = sum(g[0]["harm"] for g in valid)
        result = dict(zip(keys,k))
        result.update(prs=len(valid),positive=positives,
                      two_available=sum(g[0]["n_inputs"]==2 for g in valid) if k[-1]==2 else None)
        metrics = ("hit","miss","false","located","alert","unsupported","located_any","checks",
                   "invoked_pairs","checked_before_stop","invoked_to_stop","event_us","stop_event_us")
        if actual:
            metrics += ("elapsed","stop_elapsed")
        for m in metrics:
            means = [mean(x[m] for x in g) for g in valid]
            result[m] = sum(means)
            if m in ("elapsed","stop_elapsed"):
                result[m+"_median"] = median(means)
                result[m+"_max"] = max(means)
            if m in ("hit","located","false") and actual:
                all_trials = [sum(x[m] for g in valid for x in g if x["trial"]==r)
                              for r in range(repeats)]
                result[m+"_min"],result[m+"_max"] = min(all_trials),max(all_trials)
        assert abs(result["hit"]+result["miss"]-positives)<1e-8
        assert result["invoked_pairs"]==34*len(valid)
        yield result


def main(actual=False):
    group = list(replay(RESULTS,DEFAULT,actual))
    result = list(summary(group,actual))
    tag = "observed" if actual else "screen"
    assert len(result)==4*len(POLICIES)*2*2
    write_csv(DEFAULT/f"repetitions_{tag}_prs.csv",group)
    write_csv(DEFAULT/f"repetitions_{tag}.csv",result)
    for x in result:
        if x["study"] in ("cohort","history") and x["rule"]=="alarm":
            print(x["study"],x["policy"],x["cap"],*(round(x[k],3) for k in
                  ("hit","located","false","alert","located_any")))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actual",action="store_true")
    main(parser.parse_args().actual)
