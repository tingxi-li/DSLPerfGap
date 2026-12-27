"""Two score steps or one threshold step, without moving any NMS coordinates."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch
import torchvision

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .nms_build import libraries
from .nms_design import SENTINEL, REPEATS, implementation
from .nms_parts import library
from .nms_rank_design import ARMS, CELLS, PHASES, arms, bits, digest, frame, grid, record, seed, tag
from .nms_runtime import index_result, table, stock, wall

PROTOCOL = ("NMS_RANK.md","NMS.md","nms_revisions.csv","nms_source.py","nms_build.py","nms_parts.py",
            "nms_runtime.py","nms_design.py","nms_rank_design.py","nms_rank.py")


class Group:
    def __init__(self, n, size, r, functions, parts):
        boxes, variants = frame(n,size,r)
        self.source = boxes,variants
        self.boxes = torch.from_numpy(boxes).cuda()
        self.score = torch.empty(n,device="cuda",dtype=torch.float32)
        self.mask = torch.empty((n,(n+63)//64),device="cuda",dtype=torch.int64)
        self.order = torch.empty(n,device="cuda",dtype=torch.int64)
        self.info = {}
        self.resident = {}
        self.actions = {phase:{} for phase in PHASES}
        for v in CELLS:
            x,threshold,sort,oracle,_ = variants[v]
            score = torch.from_numpy(x).cuda()
            order = score.sort(stable=True,descending=True).indices.contiguous()
            assert torch.equal(order,torch.from_numpy(sort).cuda())
            gold = bits(n,size,v)
            mask = torch.full_like(self.mask,SENTINEL)
            parts.common(self.boxes.index_select(0,order),mask,threshold)
            assert torch.equal(mask, torch.from_numpy(gold).cuda())
            facts = record(n,size,v,boxes,variants[v],gold)
            self.info[v] = facts
            self.resident[v] = score,order,mask
            for arm in ARMS:
                self.actions["one"][tag(v,arm)] = partial(functions[arm],self.boxes,self.score,threshold)
                self.actions["suffix"][tag(v,arm)] = partial(
                    getattr(parts,implementation(arm)),self.boxes,self.order,self.mask)
        assert all(list(self.actions[p])==arms() for p in PHASES)

    def prepare(self, phase, key):
        v = key.partition("/")[0]
        score,order,mask = self.resident[v]
        if phase=="one":
            self.score.copy_(score)
        else:
            assert phase=="suffix"
            self.order.copy_(order)
            self.mask.copy_(mask)

    def compare(self, run, phase, when):
        boxes,per = self.source
        assert digest(self.boxes.cpu().numpy())==digest(boxes)
        values,refs = {},{}
        for v in CELLS:
            scores,order,mask = self.resident[v]
            x,t,idx,keep,_ = per[v]
            assert digest(scores.cpu().numpy())==digest(x)
            assert digest(order.cpu().numpy())==digest(idx)
            assert digest(mask.cpu().numpy())==self.info[v]["bits"]
            refs[v] = index_result(stock((self.boxes,scores,t)),keep)
        for k in run.order(arms()):
            v=k.partition("/")[0]
            self.prepare(phase,k)
            scores,order,mask = self.resident[v]
            values[k]=index_result(self.actions[phase][k](),per[v][3])
            if phase=="one":
                assert torch.equal(self.score,scores)
            else:
                assert torch.equal(self.order,order) and torch.equal(self.mask,mask)
        run.write("check",phase=phase,when=when,reference=refs,actual=values,
                  valid=all(x["exact"] for x in (*values.values(),*refs.values())),hw=telemetry())

    def measure(self, run, smoke):
        modes = run.order(PHASES)
        run.write("input",variants=self.info,phases=modes,hw=telemetry())
        for p in modes:
            self.compare(run,p,"before")
            wall(run,self.actions[p],p,3 if smoke else REPEATS,1 if smoke else 3,
                 prepare=partial(self.prepare,p))
            self.compare(run,p,"after")
        run.write("end_input",hw=telemetry())


@torch.inference_mode()
def main(args):
    r=args.run
    folder=args.out
    assert not args.smoke or (r==0 and folder.resolve()!=(RESULTS/"nms_rank").resolve())
    num = 3 if args.smoke else r
    wrappers, builds = libraries()
    fn = table(wrappers,ARMS)
    parts,fragments = library()
    with session(folder/f"cases-{r}.jsonl.gz",seed(num),[HERE/h for h in PROTOCOL]) as run:
        settings = dict(smoke=args.smoke,run=r,pr=8766)
        run.tags = settings
        run.write("libs",builds=builds,fragments=fragments,torchvision=torchvision.__version__)
        panel=run.order(grid(args.smoke))
        for j,(n,size) in enumerate(panel):
            run.tags = dict(**settings,n=n,size=size)
            Group(n,size,num,fn,parts).measure(run,args.smoke)
            print("Measured",n,size,j+1,"of",len(panel),flush=True)
        run.tags = settings


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"nms_rank")
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
