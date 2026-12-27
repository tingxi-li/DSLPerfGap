"""Replay the numerical audit of archived M2b, M2c and U preflights on CPU.

No latency reader or timer enters this module. A replica without this
archive keeps its own measurements separate.
"""
from collections import Counter
import json

from .audit import sha, source
from .backend_check import parse as backend, verify_plans
from .backend_design import FULL, MODELS, grid
from .backend_integrity import PARTIAL, failure
from .build import HERE
from .design import read
from .graph_report import ROOT, by
from .mix_check import parse as mixed, validity
from . import mix_design, mix_decode_design
from .mix_decode_report import check, inspect
from .stats import data, flatten_hw, write_csv
from .tuning_check import parse as tuning

ATTEMPTS=HERE/"attempts"
PREFLIGHT=("smoke","smoke2","smoke3")


def compare_left_right(plans,idx=None):
    """Recover actual widths by graph, including the restore control."""
    def width(v):
        target,=[row for row in json.loads(v["launch"]) if row.startswith("paged/")]
        return int(target.split("/")[-2])
    sizes={v["arm"]:width(v) for v in plans if v["phase"]=="full"
           and v["arm"] in ("old","aa","new","restore") and (idx is None or v["index"]==idx)}
    assert sizes["aa"]==sizes["old"] and sizes["new"]==sizes["restore"]
    assert all(t in (128,256,512) for t in sizes.values())
    return sizes["old"],sizes["new"]


def files(folder):
    for part in ("backend","tuning","mix","mix_decode"):
        for path in sorted((folder/part).rglob("*.jsonl.gz")):
            partial=path.name=="qwen-0-partial.jsonl.gz"
            rows=data(path,complete=not partial)
            assert all(source(k,h) for k,h in rows[0]["digest"].items())
            assert all(u["other"]==0 for u in flatten_hw(rows))
            if partial:
                assert sha(path)==PARTIAL and rows[-1]["kind"]=="request"
            else:
                assert all(t["kind"]!="time" for t in rows)
            yield dict(phase=part,file=str(path.relative_to(folder)),file_sha=sha(path),
                       complete=int(not partial),used_for_timing=0,seed=rows[0]["seed"])


def interrupted(folder):
    """Audit where the log stopped. No saved output exists for this comparison."""
    z=data(folder/"qwen-0-partial.jsonl.gz",complete=False)
    q,=[t for t in grid("qwen") if t["index"]==16]
    x=z[-1]
    assert failure(x,"full") and x["phases"][0]=="full"
    assert (q["pr"],q["active"],q["n"],q["q"])==(3465,0,1024,1)
    arm,=[v for v in z if v["kind"]=="capture" and v["index"]==16]
    assert "torch.equal(x,direct" in (folder/"failure.txt").read_text()
    assert not any(v.get("index")==16 and v.get("request")==4 and "quality" in v for v in z)
    return x,compare_left_right(verify_plans(q,arm))


def probe(folder):
    z=data(folder/"probe.jsonl.gz")
    q=z[1]["params"]
    assert q["model"]=="qwen" and q["n"]==1024 and q["q"]==1 and q["index"]==16
    l,r=compare_left_right(verify_plans(q,z[2]))
    keys=by(z[3:-1],("request",))
    assert set(keys)=={(i,) for i in range(5)}
    for (req,),values in sorted(keys.items()):
        repeats,extra=values[:-1],values[-1]
        assert [t["rep"] for t in repeats]==list(range(4)) and extra["kind"]=="layers"
        observed=set()
        for t in repeats:
            assert t["kind"]=="diagnosis" and set(t["quality"])==set(FULL)
            for arm,row in t["quality"].items():
                if arm=="stock":
                    continue
                for metric in ("direct","replay","both"):
                    y=row[metric]
                    assert y["exact"] and y["different"]==0
                    observed.add(y["signature"])
        traces=Counter()
        assert set(extra["results"])==set(FULL)-{"stock"}
        for arm,records in extra["results"].items():
            assert len(records)==1+int(arm in ("old","new"))
            for steps,out in records:
                assert len(steps)==q["layers"]
                traces[tuple((i,o) for i,o,*_ in steps)]+=1
                observed.add(out)
        assert len(traces)==len(observed)==1
        yield dict(model=q["model"],request=req,old_threads=l,new_threads=r,n=q["n"],
                   repeats=len(repeats),traces=sum(traces.values()),layers=q["layers"],output=observed.pop())


def identity(folder):
    """Reproduce each preflight fingerprint by tuning one module alone."""
    for model in MODELS:
        path=model+"-0.jsonl.gz"
        _,obs,_,edges=tuning(folder/"tuning"/path,model,0,True)
        configs={(q["index"],q["arm"]):q for q in obs if q["phase"]=="full"}
        assert len(configs)==27
        for tag in PREFLIGHT:
            plans,checks,inputs,_=backend(folder/"backend"/tag/path,model,0,True)
            for q in grid(model):
                if q["pr"]!=3465 or q["active"]:
                    continue
                idx=q["index"]
                a,b=compare_left_right(plans,idx)
                req,=[s for s in inputs if s["index"]==idx]
                refs={s["arm"]:s for s in checks if s["index"]==idx and s["phase"]=="full"}
                assert set(refs)==set(FULL)
                aa,bb=(configs[idx,"old"+str(j//32)] for j in (a,b))
                assert aa["prefix"]==bb["prefix"]==req["token_digest"] and aa["inputs"]==bb["inputs"]==req["inputs"]
                assert aa["request"]==bb["request"]==req["request"] and aa["doc"]==bb["doc"]==req["doc"]
                assert aa["reference"]==bb["reference"]==refs["stock"]["output"]
                diffs={k:int(t["direct_required"] and not t["direct_match"]) for k,t in refs.items()}
                w=max(a,b)//32
                evidence=[s for s in edges if s["index"]==idx and s["start"]=="old4" and s["end"]=="old"+str(w)]
                if a!=b:
                    assert min(a,b)==128 and len(evidence)==1
                yield dict(model=model,pass_id=tag,index=idx,n=q["n"],request=req["request"],
                           old_threads=a,new_threads=b,old_output=refs["old"]["output"],new_output=refs["new"]["output"],
                           old_reproduced=int(aa["output"]==refs["old"]["output"]),
                           new_reproduced_by_old=int(bb["output"]==refs["new"]["output"]),
                           crossed_valid=int(aa["valid"] and bb["valid"]),
                           old_equals_new=int(refs["old"]["output"]==refs["new"]["output"]),
                           mismatches=sum(diffs.values()),failed_arms=" ".join(sorted(k for k,v in diffs.items() if v)),
                           relative=refs["new"]["old_relative"],top=refs["new"]["old_top"],
                           first_output=evidence[0]["first_output"] if evidence and a!=b else None,
                           first_input=evidence[0]["first_input"] if evidence and a!=b else None)


def history(folder,checks,original):
    stopped,(a,b)=interrupted(folder)
    table=list(probe(folder))
    for row in table:
        def select(label):
            arm,=[u for u in checks if u["model"]=="qwen" and u["run"]=="0" and u["n"]=="1024"
                  and u["phase"]=="full" and u["request"]==str(row["request"]) and u["arm"]==label]
            return arm
        old=select("old"+str(a//32))
        alt=select("old"+str(b//32))
        actual=select("new"+str(b//32))
        flagged=row["request"]==stopped["request"]
        if flagged:
            assert (old["prefix"],old["doc"],old["inputs"])==(stopped["prefix"],stopped["doc"],stopped["inputs"])
        affected=[v for v in original if v["model"]=="qwen" and v["run"]=="0" and v["index"]=="16"
                  and v["phase"]=="full" and v["request"]==str(row["request"]) and v["arm"]!="stock"]
        assert len(affected)==6 and all(int(t["prior_failure"])==int(flagged) for t in affected)
        assert not flagged or all(t["valid"]=="0" for t in affected)
        row.update(interrupted=int(flagged),partial_old=a,partial_new=b,
                   inherited=sum(int(t["prior_failure"]) for t in affected),
                   retry_exact=sum(int(t["direct_match"]) for t in affected),
                   probe_match=int(row["output"]==select("old"+str(row["old_threads"]//32))["output"]),
                   same_module_changed=int(old["output"]!=alt["output"]),
                   matched_modules_changed=int(alt["output"]!=actual["output"]),same_module_rel=alt["rel4"],
                   same_module_top=alt["top4"])
        yield row


def resident(folder,model):
    out={}
    for record in data(folder/f"{model}-0.jsonl.gz"):
        if record["kind"]!="resident":
            continue
        for entry in record["data"]:
            k=record["group"],entry["slot"],entry["endpoint"]
            assert k not in out
            out[k]=(record["inputs"][entry["slot"]],entry["sha"])
    assert len(out)==64
    return out


def mixed_checks(folder,dest):
    # Only non-timing check fields are joined. Different histories on later
    # runs do not add retries of the first inputs.
    for name,policy,valid in (("mix",mix_design,validity),("mix_decode",mix_decode_design,check)):
        if name=="mix_decode":
            inspect(folder/name,0)
        key=("model","group","slot","endpoint","arm","stage")
        raw=[v for v in read(dest/(name+"_checks.csv")) if v["run"]=="0"]
        match={tuple(t[c] for c in key):t for t in raw}
        assert len(match)==len(raw)==len(policy.MODELS)*576
        for model in policy.MODELS:
            checks,_,_=mixed(folder/name,model,0,True,policy,valid)
            prior=resident(folder/name,model)
            actual=resident(dest.parent/name,model)
            assert prior.keys()==actual.keys()
            for t in checks:
                trial=match.pop(tuple(str(t[c]) for c in key))
                refs=(t["group"],t["slot"],t["endpoint"])
                same=prior[refs][0]==actual[refs][0]
                assert same
                yield dict(**t,matched_inputs=int(same),matched_graph_inputs=int(prior[refs]==actual[refs]),
                           timed_valid=trial["valid"],timed_ref_support_xor=trial["ref_support_xor"],
                           timed_ref_max_abs=trial["ref_max_abs"])
        assert not match


def main(folder=ATTEMPTS,dest=ROOT):
    if not (folder/"backend").exists():
        print("No archived interruption to audit on this device")
        return
    archive=list(files(folder))
    assert len(archive)==14
    controls=list(identity(folder))
    assert len(controls)==18
    cases=list(history(folder/"backend",read(dest/"tuning_checks.csv"),read(dest/"backend_checks.csv")))
    for k,z in (("files",archive),("preflight",controls),("probe",cases),("mixtures",list(mixed_checks(folder,dest)))):
        write_csv(dest/f"control_{k}.csv",z)
        print(k,len(z))


if __name__=="__main__":
    main()
