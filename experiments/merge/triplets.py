"""Reuse each PR's operator, numerical checks and timer on the matched triplets."""
from argparse import ArgumentParser
from contextlib import ExitStack,nullcontext
from functools import partial
import importlib
from pathlib import Path
import torch

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from . import neighbors
from .triplets_design import PANEL,GRID,base,construct,launch_seed,schedule,input_seed

OUTPUT=RESULTS/"triplets"
CODE=("TRIPLETS.md","triplets_design.py","triplets_grid.csv","triplets_frame.csv",
      "triplets_candidates.csv","triplets_origins.csv","triplets.py","triplets_suite.py",
      "light_design.py","neighbors_budget_design.py","neighbors_design.py","neighbors.py")


def main(p,r,out):
    smoke=r==3
    assert not smoke or out.resolve()!=OUTPUT.resolve()
    frame=base.FRAME.get(p,"light")
    runner=importlib.import_module("."+neighbors.MODULES.get(frame,"light"),__package__)
    specs=[{k:str(v) for k,v in row.items()} for row in construct(p)[3]]
    assert [q for q in base.read(GRID) if int(q["pr"])==p]==specs
    tests=schedule(p,r)
    assert len(tests)==len(specs)>0
    src=tuple(dict.fromkeys(CODE+tuple(runner.FILES)))
    if frame=="light":
        runner.inputs()
    context=torch.inference_mode if frame in ("FW","J","light") else torch.no_grad if frame=="L" else nullcontext
    with context(),session(out/f"{p}-{r}.jsonl.gz",launch_seed(p,r),[str(HERE/n) for n in src]) as run,ExitStack() as stack:
        if frame=="light":
            ops,sources=runner.bindings(p)
            records=dict(sources=sources)
        else:
            records,env=neighbors.load(runner,stack,p)
            if smoke and frame=="I":
                run.bench=partial(neighbors.check_only,run)
        seed=input_seed(p,r)
        run.write("configuration",pr=p,run=r,panel=PANEL[p],frame=frame,smoke=smoke,input_seed=seed,n=len(tests),
                  indices=[t["index"] for t in tests],phase="direct" if frame=="I" else "graph",**records)
        failed=[]
        for pos,q in enumerate(tests):
            torch.cuda.empty_cache()
            j=q["index"]
            print("start",p,r,pos+1,len(tests),j,flush=True)
            run.tags=dict(pr=p,run=r,index=j,pos=pos)
            start=sync_time()
            torch.manual_seed(seed)
            if frame in ("K","L"):
                assert runner.draw(q,r)==seed
            run.write("open_input",q=base.encode(q))
            if frame=="light":
                valid=runner.evaluate(run,ops,q,r,seed)
            else:
                valid=neighbors.evaluate(run,runner,q,r,env,smoke)
            run.write("close_input",ok=bool(valid),cost=sync_time()-start,hw=telemetry())
            if not valid:
                failed.append(j)
                print("invalid",p,r,j,flush=True)
        run.tags={}
        run.write("complete",count=len(tests),failures=failed,hw=telemetry())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--pr",required=True,type=int,choices=PANEL)
    cli.add_argument("--run",required=True,type=int,choices=range(4))
    cli.add_argument("--out",type=Path,default=OUTPUT)
    a=cli.parse_args()
    main(a.pr,a.run,a.out)
