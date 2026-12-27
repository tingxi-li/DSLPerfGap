"""Run the merged scalar correctness grid and cross Git dispatch with the extraction."""
import argparse
import ast
import gc
import hashlib
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from .air_build import Air, MERGE, VERSIONS, git
from .build import HERE, RESULTS, ENTRIES, setup, entries
from .stats import data

TEST = "tests/utils/test_sampling.py"
K = 41
TARGET = (99,32000,.5)
FILES = ("AIR_TESTS.md","air_tests.py","AIR.md","air.py","air_build.py","build.py",
         "fi_build.py","cohort.py","frame.csv","locked.sh")


def unit():
    body = git("show",MERGE+":"+TEST)
    fn, = [f for f in ast.parse(body).body if isinstance(f,ast.FunctionDef)
           and f.name=="test_top_p_renorm_probs"]
    names = [ast.literal_eval(d.args[0]) for d in fn.decorator_list]
    assert names == ["batch_size","vocab_size","p"]
    samples = [ast.literal_eval(d.args[1]) for d in fn.decorator_list]
    grid = list(itertools.product(*samples))
    assert len(grid)==36 and TARGET in grid
    fn.decorator_list = []
    return ast.Module([fn],[]),grid,hashlib.sha256(body.encode()).hexdigest()


def run_test(tree,fn,args):
    import torch
    saved = {}
    def adapter(x,p):
        assert (x.size(0),x.size(1),p)==args
        y = fn(x,p)
        saved.update(x=x,y=y)
        return y
    ns = dict(torch=torch,flashinfer=NS(sampling=NS(top_p_renorm_probs=adapter)))
    exec(compile(tree,TEST,"exec"),ns)
    rejected = None
    try:
        ns["test_top_p_renorm_probs"](*args)
    except AssertionError as exc:
        # Only a completed kernel can have a numerical assertion.
        if "y" not in saved:
            raise
        rejected = str(exc)[:450]
    return saved["x"],saved["y"],rejected


def test_case(run,air,tree,case):
    import torch
    from .air import fidelity
    from experiments.pilot.common import telemetry
    results = {}
    x = None
    for arm in run.order(("old","new")):
        xi,y,error = run_test(tree,lambda t,p:air.apply(arm,t,p),case)
        if x is not None:
            assert torch.equal(x,xi)
        x = xi
        run.write("assertion",arm=arm,passed=not error,error=error)
        results[arm] = y
    def invoke(arm):
        return lambda:air.apply(arm, x, case[2])
    graphs = run.capture({k:invoke(k) for k in ("old","aa","new")},"unit")
    for arm,(fn,out) in graphs.items():
        fn()
        run.write("check",arm=arm,phase="unit",same=fidelity(out,results.get(arm,results["old"])),
                  pair=fidelity(out,results["old"]))
    run.bench({k:v[0] for k,v in graphs.items()},"unit",blocks=31,prep="evict")
    run.write("complete",hw=telemetry())


def shared(run,air,funcs,distribution,fixed,seed,smoke):
    import torch
    from .air import probabilities, fidelity, oracle
    from experiments.pilot.common import telemetry, sync_time

    b,v,p = TARGET
    inp = probabilities(b,v,distribution,seed)
    names = ("old","aa","new","release_old","release_new")
    def make(side):
        if side.startswith("release_"):
            return lambda:funcs[side[8:]](probs=inp,top_p=p)
        return lambda:air.apply(side,inp,p)
    direct = {k:make(k) for k in names}
    graphs = run.capture(direct,"share")
    count = 5 if smoke else 31
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    for mode in run.order(("direct","graph")):
        samples = {k:[] for k in names}
        order = []
        start = sync_time()
        for j in range(-3,count):
            key = 42 if fixed else seed+j
            inp.copy_(probabilities(b,v,distribution,key))
            out = {}
            seq = run.order(names)
            for arm in seq:
                torch.cuda._sleep(1_000_000)
                run.scratch.fill_((j+4)%251)
                events[0].record()
                if mode=="direct":
                    out[arm]=direct[arm]()
                else:
                    graphs[arm][0]()
                    out[arm]=graphs[arm][1]
                events[1].record()
                events[1].synchronize()
                if j>=0:
                    dt=events[0].elapsed_time(events[1])*1000
                    assert dt>0
                    samples[arm].append(round(dt,6))
            if j>=0:
                order.append(seq)
            if 0<=j<10:
                gold=oracle(inp,p)
                run.write("input",phase=mode,block=j,seed=key,hash=hashlib.sha256(
                          inp.cpu().numpy().tobytes()).hexdigest())
                for name,y in out.items():
                    run.write("check",phase=mode,block=j,arm=name,pair=fidelity(y,out["old"]),
                              same=fidelity(y,gold))
        run.write("time",phase=mode,samples=samples,order=order,wall_s=sync_time()-start,hw=telemetry())


def measure(args):
    import torch
    import tvm_ffi
    from experiments.pilot.assets import REV, digest
    from experiments.pilot.common import session
    from .cohort import load_case
    setup(K)
    seed = 1004109000+100_000_000*args.run
    original = RESULTS/"cohort"/f"{K}-{args.run}.jsonl.gz"
    case, = [r for r in data(original) if r["kind"]=="time" and r["index"]==9]
    assert case["seed"]==seed and case["workload"]=="bs99_vocab32000_p0.5"
    tree,grid,sha = unit()
    with session(args.out/f"grid-{args.run}.jsonl.gz", 3157014+args.run,
                 [str(HERE/f) for f in FILES]) as run, torch.inference_mode(), tvm_ffi.use_torch_stream():
        air = Air()
        _,_,funcs,_ = load_case(K)
        loc = ENTRIES/entries()[K]
        run.tags = dict(run=args.run)
        run.write("config",git=VERSIONS,test=sha,path=TEST,versions=air.hashes,
                  smoke=args.smoke,base_seed=seed,revision=REV,
                  extraction={p.name:digest(p) for p in loc.glob("*.py")})
        cases = [TARGET,(1,111,1.),(989,128256,.5)] if args.smoke else grid
        for b,v,p in run.order(cases):
            run.tags.update(b=b,v=v,p=p)
            print("unit",b,v,p,flush=True)
            test_case(run,air,tree,(b,v,p))
            gc.collect()
            torch.cuda.empty_cache()
        for dist,fixed in run.order(itertools.product(("uniform","normal"),(True,False))):
            run.tags.update(b=99,v=32000,p=.5,distribution=dist,fixed=fixed)
            print("matched",dist,fixed,flush=True)
            shared(run,air,funcs,dist,fixed,seed,args.smoke)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"air_tests")
    p.add_argument("--smoke",action="store_true")
    measure(p.parse_args())
