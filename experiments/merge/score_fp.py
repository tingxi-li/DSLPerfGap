"""K3c. Independent process schedule using the frozen K3b runner and controls."""
from argparse import ArgumentParser
import gc
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.assets import CORPUS,HASHES
from experiments.pilot.common import session
from .build import HERE,RESULTS
from .score_fp_design import order,seed
from .score_path import FILES,setting
from .score_path_assets import MODELS,definition,requests
from .score_path_call import metadata,model
from .score_path_design import LIMITS,TEXT
from .soft import load
from .score_memory import destinations

EXTRA=("score_fp.py","score_fp_design.py","SCORE_FP.md","SCORE_MEMORY.md","score_memory.py")


@torch.no_grad()
def main(args):
    k,r=args.model,args.run
    sources,ops={},{}
    for p in TEXT.values():
        sources[str(p)],ops[p]=load(p)
    with session(args.out/f"{k}-{r}.jsonl.gz",seed(k,r),[HERE/f for f in FILES+EXTRA]) as run:
        cases=order(k,r)
        docs=requests(k,r)
        net=model(k,"fp32")
        run.write("configuration",model=k,run=r,smoke=args.smoke,builds=sources,definition=definition(k),
                  corpus=CORPUS,archive=HASHES["data.zip"],packages={n:version(n) for n in
                  ("transformers","tokenizers","safetensors")},metadata=metadata(net),limits=LIMITS)
        failures=0
        for i,q in enumerate(cases):
            assert q["dtype"]=="fp32"
            gc.collect()
            torch.cuda.empty_cache()
            with destinations(q):
                bad=setting(run,net,q,ops,docs,r,i,args.smoke)
            print(k,r,i,q["n"],q["q"],q["dtype"],"outside tolerance",bad,flush=True)
            failures+=bad
        run.write("complete",cases=len(cases),failures=failures)
        print("Complete",k,r,len(cases),"outside tolerance",failures)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--model",required=True,choices=MODELS)
    parser.add_argument("--run",required=True,type=int,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"score_fp")
    main(parser.parse_args())
