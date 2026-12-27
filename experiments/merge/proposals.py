"""Replay detector proposal selection with the historical TopK launch change."""
from argparse import ArgumentParser
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection import rpn
from experiments.pilot.common import session,sync_time,telemetry
from .bounds_build import validate
from .bounds_call import assess,reference
from .bounds_nodes import machine
from .build import HERE,RESULTS
from .design import read
from .driver_graph import launches
from .lm_inputs import signature
from .nms_assets import initialize,tensor,sha,verify
from .nms_runtime import wall
from .proposal_call import Guarded,Observation,Switch,agreement,describe_out
from .proposal_design import (ALL,CASES,DEFAULT,LOCAL,PREP,SOURCE,VERSION,limit,requests,
                              schedule,seed,verify_graph)

ROOT=RESULTS/"proposals"
FILES=("PROPOSALS.md","proposal_design.py","proposal_call.py","proposals.py",
       "bounds_protocol.sha256","bounds_build.py","bounds_call.py","bounds_design.py","bounds_nodes.py",
       "nms_assets.py","nms_assets.csv","nms_images.csv","nms_runtime.py","driver_graph.py",
       "locked.sh","lm_inputs.py")


def capture(fn):
    for _ in range(2):
        fn()
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    result=fn()
    g.capture_end()
    g.instantiate()
    return g.replay,launches(g),result


def measure(run,fns,scope,smoke,check):
    check("before",True)
    if not smoke:
        for prep in run.order(PREP):
            run.bench(fns,prep,blocks=31,prep=PREP[prep],scope=scope)
            check(prep,False)


def isolated(run,obs,i,smoke,lookup):
    c=obs.levels[i]
    x,native,ids=obs.views[i]
    k=c["k"]
    oldref,ties,repeat=reference(x,dict(k=k))
    assert torch.equal(native,oldref)
    arms={t:Guarded(x,k,t) for t in run.order(LOCAL)}
    for v in arms.values():
        v()
        assert assess(x,v,oldref,True)["ok"]
    answers={t:op.a.clone() for t,op in arms.items()}
    answers["native"]=ids
    assert torch.equal(answers["old"],answers["aa"])
    nodes,launch={},{}
    for key in run.order(LOCAL):
        launch[key],nodes[key],_=capture(arms[key])
        verify_graph(nodes[key],lookup,[c],key,local=True)
    equal={key:torch.equal(answers["old"],z) for key,z in answers.items()}
    run.write("level",level=i,params=c,nodes=nodes,ties=ties,repeated=repeat,
              equal=equal,keys={k:signature([item]) for k,item in answers.items()},values=signature([oldref]))

    def check(stage,refresh):
        details={}
        for tag,op in arms.items():
            if refresh:
                op.poison()
                launch[tag]()
            d=assess(x,op,oldref,True)
            details[tag]=d["ok"] and torch.equal(op.a,answers[tag])
        run.write("isolated",level=i,stage=stage,correct=details)
        assert all(details.values())

    measure(run,launch,"level"+str(i),smoke,check)
    return answers


def joined(obs,answers,arm):
    plan=schedule(arm,len(obs.levels))
    out=[]
    offset=0
    for level,parts,tag in zip(obs.levels,answers,plan,strict=True):
        out.append(parts[tag]+offset)
        offset+=level["n"]
    return torch.cat(out,dim=1)


def selector(run,obs,answers,lookup,smoke):
    switch=Switch(obs)
    expected={a:joined(obs,answers,a) for a in ALL}
    assert torch.equal(expected["native"],obs.indices)
    hashes={a:signature([t]) for a,t in expected.items()}
    equal={a:torch.equal(expected["old"],t) for a,t in expected.items()}
    assert equal["aa"]
    nodes,launch,targets={},{},{}
    with switch.active():
        for arm in run.order(ALL):
            def fn():
                switch.set(arm)
                result=obs.select()
                switch.done()
                return result
            assert torch.equal(fn(),expected[arm])
            launch[arm],nodes[arm],targets[arm]=capture(fn)
            verify_graph(nodes[arm],lookup,obs.levels,arm)
    assert switch.total==len(ALL)*len(obs.levels)*4
    run.write("selector",hashes=hashes,equal=equal,nodes=nodes,calls=switch.total)

    def check(stage,refresh):
        valid={}
        for arm in ALL:
            if refresh:
                targets[arm].fill_(-1)
                launch[arm]()
            valid[arm]=torch.equal(targets[arm],expected[arm])
        run.write("selected",stage=stage,valid=valid)
        assert all(valid.values())

    measure(run,launch,"selector",smoke,check)
    return equal


def full_checks(run,fn,switch,answers,stage):
    saved={}
    switch.record=True
    obs=switch.obs
    for tag in ["old",*run.order(t for t in ALL if t!="old")]:
        switch.set(tag)
        result=fn()
        switch.done()
        if tag=="old":
            parent=result
        checks={}
        for j,(op,key) in enumerate(zip(switch.out,switch.rules[tag],strict=True)):
            _,ref,_=obs.views[j]
            checks[j]=torch.equal(op[0],ref) and torch.equal(op[1],answers[j][key])
        scores=result[0]["scores"]
        saved[tag]=dict(count=len(scores),native=agreement(obs.output,result),
                        same=agreement(parent,result),indices=all(checks.values()))
    run.write("predictions",stage=stage,parent=describe_out(parent),checks=saved)
    assert saved["old"]["same"] and saved["aa"]["same"] and saved["native"]["native"]
    assert all(z["indices"] for z in saved.values())
    switch.record=False


def full(run,fn,obs,answers,smoke):
    switch=Switch(obs)
    with switch.active():
        full_checks(run,fn,switch,answers,"before")
        blocks,warm=(2,1) if smoke else (11,2)
        wall(run,dict.fromkeys(ALL,fn),"detector",blocks,warm,prepare=switch.set)
        switch.done()
        full_checks(run,fn,switch,answers,"after")
    total=switch.total
    assert total==len(obs.levels)*len(ALL)*(blocks+warm+2)
    run.write("bindings",total=total)


def forward(run,model,fn,net,x,cap,smoke,lut):
    start=sync_time()
    initial=signature([x])
    obs=Observation(model,net,fn,cap)
    run.write("inventory",image=initial,scores=obs.scores_hash,indices=obs.index_hash,
              native=describe_out(obs.output),levels=obs.levels)
    answers=[isolated(run,obs,i,smoke,lut) for i in range(len(obs.levels))]
    selector(run,obs,answers,lut,smoke)
    full(run,fn,obs,answers,smoke)
    obs.check()
    final=signature([x])
    assert initial==final
    run.write("final",image=final,scores=obs.scores_hash,elapsed=sync_time()-start,
              allocated=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(group,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
    assert torchvision.__version__==VERSION and sha(Path(rpn.__file__))==SOURCE
    model,precision=CASES[group]
    net,transform=initialize(model)
    assert net.rpn.pre_nms_top_n()==DEFAULT[model]
    weights,=[v for v in verify()[0] if v["source"]==model]
    builds=validate(local=True)
    codes=read(RESULTS/"bounds_machine.csv")
    lut=machine(codes)
    jobs=requests(group,r,smoke)
    with session(folder/f"{group}-{r}.jsonl.gz",seed(group,r,smoke),[str(HERE/v) for v in FILES]) as run:
        run.write("panel",group=group,model=model,mode=precision,torchvision=VERSION,source=SOURCE,
                  run=r,smoke=smoke,weights=weights,builds=builds,codes=codes)
        net=net.cuda().eval()
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=precision=="amp"):
            for pos,(row,setting) in enumerate(jobs):
                cap=limit(model,setting)
                net.rpn._pre_nms_top_n["testing"]=cap
                assert net.rpn.pre_nms_top_n()==cap
                run.tags=dict(run=r,pos=pos,group=group,slot=int(row["slot"]),setting=setting)
                run.write("request",asset=row,cap=cap)
                print(group,r,pos,row["image_id"],setting,flush=True)
                x=tensor(row,transform).cuda()
                fn=lambda:net([x])
                if not pos:
                    fn()
                    sync_time()
                forward(run,model,fn,net,x,cap,smoke,lut)
        run.tags={}
        run.write("complete",count=len(jobs),hw=telemetry())
        print("complete",group,r,len(jobs),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--group",choices=CASES,required=True)
    cli.add_argument("--run",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=ROOT)
    a=cli.parse_args()
    main(a.group,a.run,a.smoke,a.out)
