"""Launch independent LightLLM greedy model integrations serially under the same device lock."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import subprocess
import sys

from .build import RESULTS,HERE
from .greedy_plan import ARMS,PHASES,SECTIONS,KEYS,documents,seed,plan,PR
from .framework_check import signature
from .light_frame import MANIFEST,read
from .stats import data,flatten_hw
from .warper_design import verify

ROOT=RESULTS/"greedy"
DRY=HERE/"attempts/greedy_preflight"


def check(path,key,r):
    raw=data(path/f"{key}-{r}.jsonl.gz")
    hdr=raw[1]
    assert raw[0]["seed"]==seed(key,r)
    assert (hdr["model"],hdr["run"],hdr["smoke"])==(key,r,r==3)
    assert hdr["upstream"]==[x for x in read(MANIFEST) if int(x["pr"])==PR]
    refs,pinned=verify()
    assert pinned==hdr["source"]
    assert [t for t in refs if t["model"]==key]==[{k:str(v) for k,v in x.items()} for x in hdr["weights"]]
    assert all(x["other"]==0 for x in flatten_hw(raw))
    assert hdr["cases"]==plan(key,r)
    assert raw[-2]["kind"]=="complete"
    failed=[]
    for pos,c in enumerate(hdr["cases"]):
        part=[x for x in raw[2:-2] if x["pos"]==pos]
        assert all((x["model"],x["batch"],x["context"],x["run"])==(key,c["batch"],c["context"],r) for x in part)
        case=part[0]
        end=part[-1]
        assert case["kind"]=="case" and case["c"]==c and case["documents"]==documents(key,r,c["batch"])
        assert end["kind"]=="finish" and end["seconds"]>0
        validations=[x for x in part if x["kind"]=="check"]
        times=[x for x in part if x["kind"]=="time"]
        assert (case["initial"] and all(x["valid"] for x in validations))==end["valid"]
        if r==3:
            assert not times
        if not end["valid"]:
            failed.append(pos)
            continue
        assert all(x["ids"] and x["valid"] for x in case["checks"].values())
        info,=[x for x in part if x["kind"]=="setup"]
        assert info["producer_nodes"]>100 and len(info["producer"])==64
        for a in ARMS:
            trace=info["arms"][a]
            assert trace["rest"]==info["producer"]
            assert trace["model_nodes"]==info["producer_nodes"]+len(trace["kernels"])
            assert all(not n.get("status") for n in trace["kernels"])
        assert signature(info["arms"]["old"]["kernels"],True)==signature(info["arms"]["aa"]["kernels"],True)
        seq=info["sections"]
        assert sorted(seq)==sorted(SECTIONS)
        assert [(x["phase"],x["stage"]) for x in validations]==[
            (s,z) for s in seq for z in (["before"] if r==3 else ["before","after"])]
        for v in validations:
            assert v["intact"] and set(v["tests"])==set(ARMS) and all(z["ids"] and z["valid"] for z in v["tests"].values())
        if r<3:
            order=[z for s in seq for z in (["producer","tail","split"] if s=="split" else [s])]
            assert [x["phase"] for x in times]==order and sorted(order)==sorted(PHASES)
            for t in times:
                assert len(t["order"])==31 and all(sorted(g)==sorted(ARMS) for g in t["order"])
                assert t["inner"]==1 and t["wall_s"]>0 and set(t["samples"])==set(ARMS)
                assert all(len(y)==31 and min(y)>0 for y in t["samples"].values())
                assert t["prep"]==dict(synthetic="evict",cold="evict",repeat="repeat",full=None).get(t["phase"],"segmented")
            a,b,u=[t for t in times if t["phase"] in ("producer","tail","split")]
            assert a["order"]==b["order"]==u["order"]
            for arm in ARMS:
                assert all(abs(x+y-z)<max(.2,z*1e-6) for x,y,z in zip(a["samples"][arm],b["samples"][arm],u["samples"][arm],strict=True))
    assert failed==raw[-2]["failures"]
    return failed


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--model",nargs="+",choices=KEYS,default=KEYS)
    cli.add_argument("--run",nargs="+",choices=range(3),type=int,default=(0,1,2))
    cli.add_argument("--preflight",type=Path,default=DRY)
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    assert a.out.resolve()!=a.preflight.resolve()
    path=a.preflight if a.smoke else a.out
    if not a.smoke:
        for key in KEYS:
            assert not check(a.preflight,key,3)
    failed=[]
    for r in (3,) if a.smoke else a.run:
        selection=list(a.model)
        Random(283717+1003*r).shuffle(selection)
        for key in selection:
            print("BEGIN",key,r,now(),flush=True)
            try:
                file=path/f"{key}-{r}.jsonl.gz"
                if not file.exists():
                    subprocess.run([sys.executable,"-u","-m","experiments.merge.greedy_model",
                                    "--model",key,"--run",str(r),"--out",str(path)],check=True)
                invalid=check(path,key,r)
                if invalid and a.smoke:
                    failed.append((key,r,invalid))
                print("END",key,r,now(),"invalid",invalid,flush=True)
            except Exception as exc:
                print("ERROR",key,r,repr(exc),flush=True)
                failed.append((key,r,repr(exc)))
    if failed:
        raise RuntimeError(failed)


if __name__=="__main__":
    main()
