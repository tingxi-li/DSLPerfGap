"""J3a. Runtime placement of every model in the validated census with a target."""
from argparse import ArgumentParser
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from experiments.pilot.common import session,telemetry
from .build import HERE,RESULTS
from .zoo_assets import ZOO,verify,runtime
from .zoo_design import schedule
from .zoo_inputs import identity
from .zoo_graph import verified,open_model,inputs,observe,cast_depth,check_numpy,target_nodes,SETTINGS

FILES=("zoo_assets.py","zoo_inputs.py","zoo_graph.py","zoo_design.py","zoo_profile.py","zoo_index.csv","zoo_census.csv",
       "zoo_requests.csv","zoo-requirements.txt","ZOO.md","locked.sh")


def one(i,batch,size,mode,tmp):
    folder=Path(tmp)
    encoder=open_model(verified(11)) if i==10 else None
    xs,hashes=inputs(i,0,0,batch,size,encoder)
    path=verified(i)
    if mode=="depth":
        path=folder/"cast.onnx"
        cast_depth(i,path)
    sess=open_model(path,trace=folder/"trace",opt=mode!="unfold")
    trace,out=observe(sess,xs)
    return dict(nodes=target_nodes(i),hashes=hashes,**trace),out


def main(args):
    verify()
    seed=297650
    with session(args.out/"profile.jsonl.gz",seed,[HERE/name for name in FILES]) as run:
        run.write("configuration",pins=runtime(),settings=SETTINGS,smoke=args.smoke)
        base={}
        failed=[]
        for n,(i,b,s,mode) in enumerate(schedule()):
            print(i,b,s,mode,flush=True)
            run.tags=dict(index=n,entry=i,batch=b,size=s,mode=mode)
            try:
                with TemporaryDirectory(dir=ZOO) as tmp:
                    rec,out=one(i,b,s,mode,tmp)
                if mode=="stock" and i in (1,2,157,159) and b==1:
                    base[i]=out
                checks=[] if mode=="stock" else check_numpy(out,base.pop(i))
                print("calls",len(rec["targets"]),[(x["op"],x["ep"],x["outputs"])
                                                  for x in rec["targets"]][:3],flush=True)
                run.write("check",**rec,ids=identity(i,0,0,b),checks=checks,
                          valid=all(z["close"] for z in checks),hw=telemetry())
                del out
            except Exception as e:
                traceback.print_exc()
                reason=str(e).splitlines()[0][:240] if str(e) else type(e).__name__
                run.write("failed",error=reason,hw=telemetry())
                failed.append(n)
            gc.collect()
        run.tags={}
        run.write("complete",failures=failed)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULTS/"zoo_profile")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
