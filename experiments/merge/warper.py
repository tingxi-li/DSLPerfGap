"""Change one ranked selection inside real next-token filtering and full inference."""
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path
import gc

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .driver_graph import launches
from .framework import FILES,dnn,manifest
from .site_assets import language_model
from .warper_assets import archive,examples,sources
from .warper_call import Inputs,Op,reference,verify_output
from .warper_design import (BLOCKS,KEYS,PRS,STAGES,doc_order,documents,
                            names,order,seed,verify)
from .warper_nodes import check,split

ROOT=RESULTS/"warper"
CODE=FILES+("warper.py","warper_design.py","warper_call.py","warper_assets.py","warper_nodes.py",
            "warper_assets.csv","warper_sources.csv","warper_documents.csv","WARPER.md",
            "framework_check.py","site_assets.py","models.py","resources.csv",
            "score_path_call.py","lm_inputs.py","driver_graph.py")


def capture(op,phase):
    sync_time()
    g=torch.cuda.CUDAGraph(keep_graph=True)
    g.capture_begin()
    result=op(phase)
    g.capture_end()
    g.instantiate()
    return g.replay,result,launches(g)


def activate(graph,value):
    _,v,i,y=value
    v.fill_(torch.nan)
    i.fill_(-1)
    if y is not None:
        y.fill_(torch.nan)
    graph()


def valid(results):
    return all(t["valid"] for t in results.values())


def setting(run,c,r,x,pos,handle,smoke):
    start=sync_time()
    seq=doc_order(c,r) if not smoke else [0]
    assign=names(c["k"])
    run.tags=dict(**c,run=r,pos=pos)
    run.write("case",order=seq,arms=list(assign))
    want,_=reference(c,x,x.assign(seq[0]))
    info={}
    ops={}
    graphs={s:{} for s in STAGES}
    ys={s:{} for s in STAGES}
    initial=True
    # Hold all externally allocated outputs and workspaces until the last replay.
    for a in run.order(assign):
        nodes={}
        direct={}
        for s in run.order(STAGES):
            op=ops[s,a]=Op(c,a,x,handle)
            direct[s]=verify_output(op(s),want,a,s=="op")
            graphs[s][a],ys[s][a],nodes[s]=capture(op,s)
        init=split(nodes)
        info[a]=init
        initial=valid(direct) and initial
        run.write("capture",arm=a,checks=direct,nodes=init)
    paths=check(c,info)
    assert x.intact(seq[0]) and all(v.safe() for v in ops.values())
    run.write("setup",paths=paths,valid=initial,seconds=sync_time()-start)
    tested=0
    passed=initial
    for j in seq:
        run.tags.update(doc=j)
        y=x.assign(j)
        want,values=reference(c,x,y)
        run.write("input",**values)
        ok=initial
        for s in run.order(STAGES):
            for a in run.order(assign):
                activate(graphs[s][a],ys[s][a])
            before={a:verify_output(ys[s][a],want,a,s=="op") for a in assign}
            clear=x.intact(j) and all(ops[s,a].safe() for a in assign)
            run.write("check",stage="before",phase=s,arms=before,clear=clear)
            assert clear
            phase_ok=valid(before)
            if not smoke and initial and phase_ok:
                run.bench(graphs[s],s,blocks=BLOCKS,prep=None if s=="model" else "evict")
                tested+=1
                after={a:verify_output(ys[s][a],want,a,s=="op") for a in assign}
                clear=x.intact(j) and all(ops[s,a].safe() for a in assign)
                run.write("check",stage="after",phase=s,arms=after,clear=clear)
                assert clear
                phase_ok=valid(after)
            ok=ok and phase_ok
        passed=passed and ok
    del run.tags["doc"]
    run.write("finish",valid=passed,times=tested,seconds=sync_time()-start,hw=telemetry())
    return passed


@torch.inference_mode()
def main(key,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    assets,pinned=verify()
    assert pinned==list(sources())
    weights=archive(key)
    assert [t for t in assets if t["model"]==key]==[{k:str(v) for k,v in q.items()} for q in weights]
    models=[x for x in manifest() if int(x["pr"]) in PRS]
    batches=examples(key,r)
    inputs=dict(enumerate(batches[:1] if smoke else batches))
    plan=order(key,r)
    with session(folder/f"{key}-{r}.jsonl.gz",seed(key,r),[str(HERE/f) for f in CODE]) as run:
        net=language_model(key,torch.float16).cuda()
        assert net.config._attn_implementation=="sdpa"
        stream=torch.cuda.current_stream().cuda_stream
        failed=[]
        count=0
        with dnn(stream) as (handle,version):
            run.write("model",model=key,run=r,smoke=smoke,weights=weights,baseline=models,source=pinned,cudnn=version,
                      implementation=net.__class__.__module__,layers=net.config.num_hidden_layers)
            for kind,bag in groupby(plan,key=lambda z:z["context"]):
                configs=list(bag)
                c=configs[0]
                x=Inputs(net,c,inputs)
                hashes=x.digests()
                docs=documents(c,r)
                run.tags={}
                run.write("series",context=kind,docs=[docs[j] for j in inputs],hashes=hashes)
                for item in configs:
                    print("case",key,r,count,kind,item["k"],flush=True)
                    ok=setting(run,item,r,x,count,handle,smoke)
                    if not ok:
                        failed.append([kind,item["k"]])
                    count+=1
                assert x.digests()==hashes
                run.tags={}
                run.write("intact",context=kind,hashes=hashes)
                del x
                gc.collect()
                torch.cuda.empty_cache()
        run.write("complete",count=count,failures=failed,hw=telemetry())
    print("complete",key,r,count,"failed",failed,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--model",choices=KEYS,required=True)
    parser.add_argument("--run",type=int,required=True,choices=range(3))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    a=parser.parse_args()
    main(a.model,a.run,a.smoke,a.out)
