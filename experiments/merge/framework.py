"""Run standalone forward operators on device. One process per group and repetition."""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache,partial
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sysconfig

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .design import read
from .framework_build import ARCH,DIRECTORY,digest
from .framework_data import guard,result,tensors,stride_failure
from .framework_design import BASE,DT,GROUPS,PHASES,frame,inp_seed,order,seed,verify
from .driver_graph import launches
from .graph_nodes import runtime

ROOT=RESULTS/"framework"
MANIFEST="framework_builds.csv"
FILES=("framework_frame.py","framework_frame.csv","framework_records.csv","FRAMEWORKS.md",
       "framework_base.cuh","framework_build.py","framework_flow.py","framework_paddle.py",
       "framework_pd_norm.py","framework_public.py","framework_design.py","framework_grid.csv",
       "framework_sources.csv","framework_images.csv","framework_data.py","framework.py",
       "FRAMEWORK_EXEC.md","design.py","driver_graph.py","graph_nodes.py","locked.sh")


class FW(ct.Structure):
    _fields_=([(x,ct.c_void_p) for x in "stream handle x scale bias ids y a b workspace".split()]+
              [(x,ct.c_int) for x in "m n inner groups k type flags mode".split()]+
              [("workspace_bytes",ct.c_int64)])


@contextmanager
def dnn(stream):
    path=Path(sysconfig.get_path("purelib"))/"nvidia/cudnn/lib/libcudnn.so.9"
    lib=ct.CDLL(str(path))
    ref=ct.c_void_p()
    lib.cudnnGetVersion.restype=ct.c_size_t
    lib.cudnnCreate.argtypes=[ct.POINTER(ct.c_void_p)]
    lib.cudnnSetStream.argtypes=[ct.c_void_p,ct.c_void_p]
    lib.cudnnDestroy.argtypes=[ct.c_void_p]
    if lib.cudnnCreate(ct.byref(ref)):
        raise RuntimeError("cuDNN handle creation failed")
    try:
        assert lib.cudnnSetStream(ref,stream)==0
        yield ref.value,lib.cudnnGetVersion()
    except BaseException:
        lib.cudnnDestroy(ref)
        raise
    else:
        assert lib.cudnnDestroy(ref)==0


def artifact(pr,side):
    return DIRECTORY/f"{pr}-{side}"


def manifest():
    assert "".join(map(str,torch.cuda.get_device_capability()))==ARCH
    entries=read(RESULTS/MANIFEST)
    expected=frame()
    assert {(int(e["pr"]),e["side"]) for e in entries}=={(p,s) for p in expected for s in ("old","new")}
    assert len(entries)==2*len(expected)
    types={}
    for row in entries:
        pr,side=int(row["pr"]),row["side"]
        folder=artifact(pr,side)
        assert row["arch"]==ARCH and expected[pr][side]==row["revision"]
        assert digest((folder/"operator.so").read_bytes())==row["library"]
        assert digest((folder/"operator.cu").read_bytes())==row["source"]
        assert row=={k:str(v) for k,v in json.loads((folder/"manifest.json").read_text()).items()}
        assert types.setdefault(pr,row["types"])==row["types"]
    for c in verify():
        assert DT[c["t"]] in types[c["pr"]].split("|")
    return entries


@lru_cache(maxsize=None)
def binary(pr,side):
    dll=ct.CDLL(str(artifact(pr,side)/"operator.so"),mode=ct.RTLD_LOCAL)
    dll.fw_launch.argtypes=[ct.POINTER(FW)]
    dll.fw_launch.restype=ct.c_int
    return dll.fw_launch


def capacity(c):
    nelem=c["m"]*c["n"]*c["inner"]
    pr=c["pr"]
    if pr in (10009,21087,30403):
        return (64<<20)+64*nelem
    if c["op"]=="topk":
        return (32<<20)+16*nelem
    if pr in (6842,3987,31630,32396):
        return (8<<20)+8*nelem
    return 8<<20


class LaunchError(RuntimeError):
    def __init__(self,code):
        super().__init__(f"operator error {code}")
        self.code=code


def submit(fn,params):
    code=fn(ct.byref(params))
    if code:
        raise LaunchError(code)


def bind(c,inputs,gold,guards,stream,handle):
    outputs,temps,direct={},{},{}
    for name in BASE:
        side="new" if name=="new" else "old"
        out=outputs[name]={}
        for key,ref in gold.items():
            # Early Eigen TopK versions pass a larger dimension to the index
            # view. Reserve the whole backing rectangle and guard its tail.
            over=c["m"]*(c["n"]-c["k"]) if key=="a" and c["pr"] in (21087,30403) else 0
            out[key]=guard(ref,guards,over)
        if "workspace" in out:
            work=out["workspace"]
        else:
            work=guard(torch.empty(capacity(c),device="cuda",dtype=torch.uint8),guards).zero_()
        temps[name]=work
        buf={**inputs,**out,"workspace":work}
        params=FW(stream=stream,handle=handle,**{k:v.data_ptr() for k,v in buf.items()},
                  **{k:c[k] for k in ("m","n","inner","groups","k","flags","mode")},
                  type=list(DT).index(c["t"]),workspace_bytes=work.numel()*work.element_size())
        direct[name]=partial(submit,binary(c["pr"],side),params)
    return outputs,temps,direct


def stamp(inputs):
    h=sha256()
    for key in sorted(inputs):
        t=inputs[key]
        h.update(key.encode())
        h.update(t.flatten()[:2048].view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate(run,c,stream,handle,smoke):
    start=sync_time()
    original,gold,aux=tensors(c)
    assert prod(gold["y" if "y" in gold else "a"].shape)==c["size"]
    guards=[]
    inputs={key:guard(v,guards).copy_(v) for key,v in original.items()}
    outputs,temps,direct=bind(c,inputs,gold,guards,stream,handle)
    fingerprint=stamp(inputs)
    prepared=sync_time()

    def poison():
        for tensors_ in outputs.values():
            for t in tensors_.values():
                t.fill_(float("nan") if t.is_floating_point() else -128)

    def check(label):
        quality={name:result(c,ys,gold,aux) for name,ys in outputs.items()}
        intact=all(torch.equal(v,original[key]) for key,v in inputs.items())
        valid_guards=all(bool((torch.cat([z for z in guards if z.dtype==dtype])==25).all())
                         for dtype in sorted({z.dtype for z in guards},key=str))
        valid=intact and valid_guards and all(v["valid"] for v in quality.values())
        same={k:torch.equal(v,outputs["aa"][k]) for k,v in outputs["old"].items()}
        run.write("check",stage=label,quality=quality,guards=valid_guards,intact=intact,valid=valid,
                  duplicate_equal=same)
        if not valid:
            print("invalid",c["pr"],c["index"],label,valid_guards,intact,
                  {a:{k:r for k,r in q["checks"].items() if not r["ok"]}
                   for a,q in quality.items() if not q["valid"]},flush=True)
        return valid

    poison()
    if stride_failure(c):
        # The common operator domain is the intersection of both revisions.
        # Check the parent separately and keep this case outside timing.
        for name in ("old","aa"):
            direct[name]()
        parents={a:result(c,outputs[a],gold,aux) for a in ("old","aa")}
        stride=inputs["x"].stride(0)*inputs["x"].element_size()
        assert inputs["x"].data_ptr()%16==0 and stride%16!=0
        run.write("invalid",reason="vector_alignment",attempts=parents,row_bytes=stride,
                  input_prefix=fingerprint,elapsed=sync_time()-start)
        print("invalid",c["pr"],c["index"],"alignment",stride,flush=True)
        return False
    initial={}
    for name in run.order(BASE):
        try:
            direct[name]()
            initial[name]=dict(code=0,last=0)
        except LaunchError as exc:
            # A launch with an unsupported dynamic shared memory request
            # can fail before enqueue. Never time that case or retry a
            # different launch. A failing context still terminates the job.
            if exc.code not in (1,9,701):
                raise
            last=runtime().cudaGetLastError()
            if last not in (0,exc.code):
                raise
            torch.cuda.synchronize()
            initial[name]=dict(code=exc.code,last=last)
    if any(v["code"] for v in initial.values()):
        run.write("invalid",reason="launch",attempts=initial,input_prefix=fingerprint,elapsed=sync_time()-start)
        print("invalid",c["pr"],c["index"],"launch",initial,flush=True)
        return False
    if not check("initial"):
        run.write("invalid",reason="initial",input_prefix=fingerprint,elapsed=sync_time()-start)
        return False
    poison()
    cap=sync_time()
    graphs,nodes={},{}
    for name in run.order(BASE):
        g=torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin()
        direct[name]()
        g.capture_end()
        g.instantiate()
        nodes[name]=launches(g)
        graphs[name]=g.replay
        g.replay()
    captured=sync_time()
    if not check("captured"):
        run.write("invalid",reason="captured",nodes=nodes,input_prefix=fingerprint,elapsed=sync_time()-start)
        return False
    run.write("setup",nodes=nodes,input_prefix=fingerprint,prepare_s=prepared-start,capture_s=captured-cap,
              elapsed=sync_time()-start)
    ok=True
    if not smoke:
        for phase in run.order(PHASES):
            poison()
            run.bench(graphs if phase=="graph" else direct,phase,blocks=31,prep="evict")
            ok=check(phase) and ok
    run.write("finish",valid=ok,elapsed=sync_time()-start)
    return ok


@torch.inference_mode()
def main(a):
    if a.smoke:
        assert a.out.resolve()!=ROOT.resolve()
    else:
        assert not a.pr and not a.indices
    builds=manifest()
    r=3 if a.smoke else a.run
    schedule=order(a.group,r)
    path=a.out/f"{a.group}-{r}.jsonl.gz"
    with session(path,seed(a.group,r),[str(HERE/f) for f in FILES]) as run:
        stream=torch.cuda.current_stream().cuda_stream
        failures=[]
        count=0
        with dnn(stream) as (handle,version):
            run.write("change",group=a.group,run=r,smoke=a.smoke,builds=builds,cudnn=version,
                      build_sha256=digest((RESULTS/MANIFEST).read_bytes()))
            for i,c in enumerate(schedule):
                pr,j=c["pr"],c["index"]
                if a.pr and pr not in a.pr or a.indices and j not in a.indices:
                    continue
                init=inp_seed(c,r)
                torch.manual_seed(init)
                run.tags=dict(run=r,pr=pr,index=j,pos=i)
                run.write("case",params=c,input_seed=init)
                print("begin",r,i,pr,j,c["op"],c["size"],flush=True)
                if not evaluate(run,c,stream,handle,a.smoke):
                    failures.append((pr,j))
                count+=1
        run.tags={}
        run.write("complete",count=count,failures=failures,hw=telemetry())
        print("completed",a.group,r,count,"failures",failures,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--group",choices=GROUPS,required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pr",nargs="+",type=int)
    p.add_argument("--indices",nargs="+",type=int)
    main(p.parse_args())
