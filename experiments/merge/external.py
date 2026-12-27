"""Read external IBM records for exactly the local A100 inference grid."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from statistics import median

from experiments.pilot.assets import REV,ENTRIES
from .build import HERE,RESULTS
from .design import ACTIVE,NEW,read
from .public_panels import measure
from .stats import write_csv

FILE=HERE/"external_timings.csv"


def verify(s,reported):
    v=s["times"]
    assert len(v)==s["num_iters"]==100 and min(v)>0
    assert s["median"]==reported==sorted(v)[50]
    return dict(upper=reported,middle=median(v),first=median(v[:50]),last=median(v[50:]))


def extract():
    planned={(int(r["id"]),r["name"]):int(r["index"]) for r in read(HERE/"workloads.csv")}
    tasks={int(r["id"]):r["entry"] for r in read(HERE/"frame.csv")}
    for i in sorted(ACTIVE):
        task=tasks[i]
        file=ENTRIES/task/"results/target.json"
        raw=json.loads(file.read_bytes())
        assert raw["entry"]==task and raw["impl"]=="target"
        r,=raw["runs"]
        info=r["metadata"]
        assert r["status"]=="success" and info["entry"]==task and info["mode"]=="full"
        assert info["gpu"]=="NVIDIA H100 80GB HBM3"
        for w in r["workloads"]:
            assert w["source_outcome"]==w["target_outcome"]=="ran"
            assert w["passed"] and not w["inputs_oom"] and w["n_correctness_trials"]==10
            name=w["workload"]
            key,=w["source_baseline_ms"]
            a=verify(w["source_baseline_stats"][key],w["source_baseline_ms"][key])
            b=verify(w["target_stats"],w["target_ms"])
            row=dict(id=i,index=planned[i,name],name=name,task=task,source=key,start=r["timestamp"],
                     file_sha=sha256(file.read_bytes()).hexdigest(),infra=r["infra_fingerprint"],
                     url=f"https://github.com/IBM/swe-kernel-bench/blob/{REV}/src/swe_kernel_bench/entries/{task}/results/target.json")
            yield dict(**row,source_ms=a["upper"],target_ms=b["upper"],**{k:b[k]/a[k] for k in a})


def restore():
    source=read(FILE)
    table={(int(z["id"]),int(z["index"])):z for z in source}
    assert len(table)==len(source)==642
    assert Counter(x["source"] for x in source)=={"direct":522,"compile_default":120}
    for r in source:
        assert float(r["target_ms"])/float(r["source_ms"])==float(r["upper"])
        assert REV in r["url"]
    return table


def joined(dest):
    prior=restore()
    pairs={(int(r["id"]),int(r["index"])):r for r in read(dest/"pairs.csv") if r["study"]=="cohort"}
    assert set(prior)==set(pairs)
    for k,local in pairs.items():
        i,j=k
        earlier=prior[k]
        assert earlier["name"]==local["name"]
        primary=float(earlier["upper"])
        flagged=int(primary>1.2)
        change=dict(id=i,index=j,name=local["name"],pr=int(local["pr"]),series=local["series"],
                    method=earlier["source"],dev=int(local["dev"]),external=primary,flag=flagged,
                    avg_center_flag=int(float(earlier["middle"])>1.2),
                    both_flag=int(min(float(earlier[k]) for k in ("first","last"))>1.2),
                    local0=float(local["ratio0"]),local1=float(local["ratio1"]),local2=float(local["ratio2"]),
                    confirmed=int(local["harmed"]))
        yield change


def reduce_changes(rows,dest):
    prs={int(r["id"]):r for r in read(dest/"prs.csv") if r["study"]=="cohort"}
    assert set(prs)==set(ACTIVE)
    for i in sorted(prs):
        v=prs[i]
        a=[r for r in rows if r["id"]==i]
        dev,=[r for r in a if r["dev"]]
        q=[r for r in a if not r["dev"]]
        assert len(a)==int(v["n"]) and q and len({r["method"] for r in a})==1
        external_admit=int(dev["external"]<=1/1.1)
        full=measure([r["external"] for r in a])
        local=int(v["primary"])
        confirmed=int(any(z["confirmed"] for z in q))
        assert confirmed==int(v["harm"])
        row=dict(id=i,pr=v["pr"],series=v["series"],method=dev["method"],url=v["url"],n=len(a),
                 dev_speedup=1/dev["external"],pass_dev=external_admit,full_speedup=full["gain"],
                 worst=full["worst"],pass_full=full["admit"],held_flags=sum(z["flag"] for z in q),
                 center_disagreements=sum(z["flag"]!=z["avg_center_flag"] for z in a),
                 admit_here=local,confirmed_here=confirmed,flag_and_confirm=sum(z["flag"]*z["confirmed"] for z in q),
                 flags_elsewhere=sum(z["flag"]*(1-z["confirmed"]) for z in q),
                 n_confirmed=sum(z["confirmed"] for z in q))
        row["any_consistent"]=int(any(z["flag"] and z["both_flag"] for z in q))
        for field in ("flag","avg_center_flag","both_flag"):
            row["any_"+field]=int(any(z[field] for z in q))
            row["same_"+field]=int(any(z[field] and z["confirmed"] for z in q))
        yield row


def comparisons(records):
    for frame,select in (("released",ACTIVE),("new",NEW)):
        for method in ("all","direct","compile_default"):
            a=[r for r in records if r["id"] in select and method in ("all",r["method"])]
            ext=[r for r in a if r["pass_dev"]]
            active=[r for r in a if r["admit_here"]]
            h=[r for r in active if r["confirmed_here"]]
            both=[r for r in active if r["pass_dev"]]
            row=dict(frame=frame,source=method,changes=len(a),inputs=sum(r["n"] for r in a),
                     published_admit=len(ext),published_flag=sum(r["any_flag"] for r in ext),
                     split_flag=sum(r["any_consistent"] for r in ext),
                     published_pass_all=sum(x["pass_full"] for x in a),
                     local_admit=len(active),local_harm=len(h),
                     flag_here=sum(x["any_flag"] for x in active),flag_harm=sum(x["any_flag"] for x in h),
                     same_input=sum(x["same_flag"] for x in h),held_pos=sum(x["n_confirmed"] for x in h),
                     same_rows=sum(x["flag_and_confirm"] for x in h),
                     average_center_change=sum(x["center_disagreements"] for x in a),
                     admitted_both=len(both),both_confirmed=sum(x["confirmed_here"] for x in both),
                     both_same=sum(x["same_flag"] for x in both),joint_full=sum(x["pass_full"] for x in active),
                     joint_full_harm=sum(x["pass_full"] for x in h))
            yield row


def main(dest=RESULTS/"tables"):
    rows=list(joined(dest))
    prs=list(reduce_changes(rows,dest))
    table=list(comparisons(prs))
    assert len(prs)==60 and len(rows)==642 and len(table)==6
    write_csv(dest/"external.csv",rows)
    write_csv(dest/"external_prs.csv",prs)
    write_csv(dest/"external_summary.csv",table)
    print(len(rows),"external rows")


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--source",action="store_true")
    a.add_argument("--record",action="store_true")
    opts=a.parse_args()
    assert not opts.record or opts.source
    if opts.source:
        snapshot=list(extract())
        if opts.record:
            write_csv(FILE,snapshot)
        else:
            for x,y in zip(snapshot,read(FILE),strict=True):
                assert {k:str(v) for k,v in x.items()}==y
    main()
