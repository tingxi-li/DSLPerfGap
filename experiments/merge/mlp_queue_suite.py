"""Run and verify the independent module experiment after the historical model tests."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
import subprocess
import sys

from .build import RESULTS
from .clock_checks import check_block,health,match
from .clock_design import ARMS,COUNT,ROUNDS,SETTINGS,SHAPES,TASK,path,work
from .clock_inputs import cells
from .clock_suite import now
from .graph_report import by
from .mlp_queue_design import DELAY,FOLDER,PRE,names,plan,seed
from .stats import data


def read(folder,p,m,r,root=RESULTS):
    rows=data(path(folder,p,m,r))
    assert all(row["hw"]["other"]==0 for row in rows if "hw" in row)
    assert rows[0]["seed"]==seed(p,m,r)
    assert all([t[k] for k in ("pr","model","run")]==[p,m,r] for t in rows[1:])
    cfg=rows[1]
    assert cfg["kind"]=="configuration" and cfg["smoke"]==(r==3) and cfg["ids"]==cells(r)
    assert cfg["task"]==TASK and cfg["cycles"]==DELAY
    assert rows[2]["kind"]=="packed" and rows[2]["equal"] and rows[2]["n"]==COUNT[m]
    prior=data(root/"bnb_scope"/f"{p}-{m}-0.jsonl.gz")
    match(rows[0],cfg,prior)
    trace={max(t["batch"],t["size"]):t for t in prior if t["kind"]=="trace"}
    parts=by(rows[3:-1],("shape",))
    assert [h for h, in parts]==work(p,m,r)
    out={}
    for h in SHAPES:
        records=parts[h,]
        q=records[0]
        assert q["kind"]=="trace" and q["order"]==trace[h]["order"]
        assert q["signatures"]==trace[h]["signatures"]
        assert q["layer"]==COUNT[m]//14 and q["mlp"]==names(q["layer"])
        assert set(q["mlp"]).issubset(q["order"])
        assert q["shape_in"][:2]==([1,h] if h==128 else [h,1]) and q["strides"][-1]==1
        assert sorted(t["arm"] for t in records[1:4])==sorted(ARMS)
        assert all(t["kind"]=="setup" and t["phase"]=="middle" for t in records[1:4])
        assert records[-1]["kind"]=="complete" and records[-1]["peak_bytes"]>0
        groups=by(records[4:-1],("request",))
        schedule=plan(p,m,r,h)
        assert [j for j, in groups]==list(range(len(schedule)))
        for j,wanted in enumerate(schedule):
            first,*blocks=groups[j,]
            assert first["kind"]=="validation" and first["dynamic"]["exact"]
            assert [v["site"] for v in first["local"]]==q["mlp"]
            for k,(row,order) in enumerate(zip(blocks,wanted,strict=True)):
                assert row["kind"]=="block" and row["block"]==k
                check_block(row,order)
            out[h,j]=(first,blocks)
    return out


def many(args):
    dest=args.preflight if args.smoke else args.out
    assert args.preflight.resolve()!=args.out.resolve()
    if not args.smoke:
        for p,m in SETTINGS:
            assert health(p,read(args.preflight,p,m,3))[:2]==(0,0)
    bad=[]
    for r in ((3,) if args.smoke else args.run):
        chosen=list(SETTINGS)
        Random(514331536+r).shuffle(chosen)
        for p,m in chosen:
            print("BEGIN",p,m,r,now(),flush=True)
            if not path(dest,p,m,r).exists():
                cmd=[sys.executable,"-u","-m","experiments.merge.mlp_queue","--model",m,
                     "--pr",str(p),"--run",str(r),"--out",str(dest)]
                subprocess.run(cmd,check=True)
            a,b,c,d=health(p,read(dest,p,m,r))
            print("END",p,m,r,now(),"invalid",a,"mismatch",b,"pending",c,d,flush=True)
            if a or b:
                bad.append((p,m,r,a,b))
    if args.smoke and bad:
        raise ValueError(bad)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--preflight",type=Path,default=PRE)
    cli.add_argument("--out",type=Path,default=FOLDER)
    cli.add_argument("--run",nargs="+",type=int,choices=ROUNDS,default=ROUNDS)
    cli.add_argument("--smoke",action="store_true")
    many(cli.parse_args())
