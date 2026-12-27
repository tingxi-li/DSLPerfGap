"""Run one process on the frozen LightLLM input menu, including graph and host times."""
from argparse import ArgumentParser
from pathlib import Path
import json

import torch
from experiments.pilot.common import session, sync_time, telemetry
from .build import RESULTS
from .driver_graph import launches
from .light_frame import bindings, HERE, FRAME
from .light_design import input_seed, launch_seed, schedule, check as inputs, PACK, DIRECTIONS
from .light_cases import make, bind, reference, exact, check

ROOT=RESULTS/"light"
FILES=("LIGHT.md","light_changes.csv","light_sources.csv","light_frame.csv","light_origins.csv",
       "light_edits.csv","light_grid.csv","light_order.csv","light_frame.py","light_design.py",
       "light_cases.py","light.py","light_suite.py","light_decisions.py","driver_graph.py",
       "neighbors_budget_design.py","neighbors_budget.py","stats.py","locked.sh")


def capture(run,calls,n):
    replays,outputs,nodes={},{},{}
    for arm in run.order(calls):
        call=calls[arm]
        graph=torch.cuda.CUDAGraph(keep_graph=True)
        graph.capture_begin()
        for _ in range(n):
            y=call()
        graph.capture_end()
        graph.instantiate()
        outputs[arm]=y
        replays[arm]=graph.replay
        nodes[arm]=launches(graph)
    def group(v):
        return sorted(json.dumps(node,sort_keys=True) for node in v)
    assert group(nodes["old"])==group(nodes["aa"])
    return replays,outputs,nodes


def wall(run,calls):
    order=[run.order(calls) for _ in range(31)]
    raw={a:[] for a in calls}
    for _ in range(5):
        for arm in run.order(calls):
            calls[arm]()
    start=sync_time()
    for test in order:
        for arm in test:
            fn=calls[arm]
            t0=sync_time()
            y=fn()
            stop=sync_time()
            raw[arm].append(round((stop-t0)*1e6,6))
            del y
    run.write("time",phase="eager",samples=raw,order=order,wall_s=sync_time()-start,
              inner=1,prep="sync",hw=telemetry())


def published(run,p,replays):
    # Two interleaved rounds of seven for 1675/6. Eleven for 1853/4.
    # No hypothetical estimator for the two descriptions without sample counts.
    assert p in (1675,1676,1853,1854)
    n=14 if p<=1676 else 11
    order=[["old","new"] if i%2==0 else ["new","old"] for i in range(n)]
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(2*n)]
    for a,b in events:
        a.record()
        b.record()
    for _ in range(5):
        for a in order[0]:
            replays[a]()
    t0=sync_time()
    torch.cuda._sleep(10000000)
    for i,pair in enumerate(order):
        for j,arm in enumerate(pair):
            fn=replays[arm]
            a,b=events[2*i+j]
            a.record()
            for _ in range(50):
                fn()
            b.record()
    elapsed=sync_time()-t0
    values=dict(old=[],new=[])
    for i,pair in enumerate(order):
        for j,arm in enumerate(pair):
            a,b=events[2*i+j]
            values[arm].append(round(a.elapsed_time(b)*1000/(50*PACK[p]),6))
    run.write("published",samples=values,order=order,pack=PACK[p],replays=50,
              wall_s=elapsed,hw=telemetry())


def evaluate(run,ops,t,r,seed):
    p=t["pr"]
    q=json.loads(t["params"])
    smoke=r==3
    arg=make(p,q)
    copies=tuple(v.clone() for v in arg)
    calls=bind(p,q,arg,ops)
    run.write("case",shapes=[list(x.shape) for x in arg],strides=[list(x.stride()) for x in arg],
              dtype=[str(x.dtype) for x in arg],alignment=[x.data_ptr()%128 for x in arg])
    ref=reference(p,q,arg)

    def validate(stage,record=None):
        if record is None:
            observed={arm:calls[arm]() for arm in run.order(calls)}
        else:
            funcs,observed,_=record
            for a in run.order(funcs):
                funcs[a]()
        tests=check(p,q,arg,observed,ref)
        intact=all(exact(x,z) for x,z in zip(arg,copies,strict=True))
        ok=intact and all(t["valid"] for t in tests.values())
        run.write("check",stage=stage,intact=intact,tests=tests,valid=ok)
        return ok

    if not validate("initial"):
        return False
    for _ in range(4):
        for arm in run.order(calls):
            calls[arm]()
    sync_time()
    graphs={key:capture(run,calls,n) for key,n in (("graph",1),("packed",PACK[p]))}
    # Only keep full launch shapes for the single call.
    mode=run.order(DIRECTIONS)
    run.write("setup",nodes=graphs["graph"][2],packed={a:len(v) for a,v in graphs["packed"][2].items()},
              pack=PACK[p],order=mode)
    for a in calls:
        assert len(graphs["packed"][2][a])==PACK[p]*len(graphs["graph"][2][a])
    for key in graphs:
        if not validate("before_"+key,graphs[key]):
            return False
    if smoke:
        # Test graph re-use with freshly drawn inputs at the same addresses.
        torch.manual_seed(seed+1)
        copies=make(p,q)
        for x,z in zip(arg,copies,strict=True):
            x.copy_(z)
        ref=reference(p,q,arg)
    else:
        if r==0 and t["source"]=="public" and p in (1675,1676,1853,1854):
            published(run,p,graphs["packed"][0])
    for phase in mode:
        if not smoke:
            if phase=="eager":
                wall(run,calls)
            else:
                packed=phase=="packed"
                run.bench(graphs[phase][0],phase,blocks=31,inner=1,
                          prep="repeat" if packed else "evict",pack=PACK[p] if packed else 1)
        if not validate("after_"+phase,graphs.get(phase)):
            return False
    return True


def main(a):
    p=a.pr
    r=a.run
    assert r in (0,1,2,3) and (r!=3 or a.out.resolve()!=ROOT.resolve())
    inputs()
    tasks=schedule(p,r)
    path=a.out/f"{p}-{r}.jsonl.gz"
    with torch.inference_mode(),session(path,launch_seed(p,r),[str(HERE/n) for n in FILES]) as run:
        ops,manifest=bindings(p)
        seed=input_seed(p,r)
        run.write("configuration",pr=p,run=r,smoke=r==3,n=len(tasks),input_seed=seed,
                  indices=[t["index"] for t in tasks],sources=manifest)
        failures=[]
        for pos,t in enumerate(tasks):
            i=t["index"]
            run.tags=dict(pr=p,run=r,index=i,pos=pos)
            torch.cuda.empty_cache()
            print("start",p,r,pos+1,len(tasks),i,flush=True)
            start=sync_time()
            torch.manual_seed(seed)
            run.write("open_input",q=t)
            ok=evaluate(run,ops,t,r,seed)
            run.write("close_input",ok=ok,cost=sync_time()-start,hw=telemetry())
            if not ok:
                print("invalid",p,r,i,flush=True)
                failures.append(i)
        run.tags={}
        run.write("complete",count=len(tasks),failures=failures,hw=telemetry())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--pr",required=True,type=int,choices=FRAME)
    parser.add_argument("--run",required=True,type=int,choices=range(4))
    parser.add_argument("--out",type=Path,default=ROOT)
    main(parser.parse_args())
