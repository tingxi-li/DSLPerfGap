"""ONNX graph execution shared by the reachability and replacement experiments."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from .zoo_assets import model,runtime,digest,index,OPS
from .zoo_inputs import feed,h,fingerprint
from .zoo_design import SETTINGS,CUSTOM


@lru_cache(maxsize=None)
def verified(i):
    path=model(i)
    assert digest(path)==index()[i]["digest"]
    return path


@lru_cache(maxsize=1)
def lib():
    pins=runtime()
    import onnxruntime as ort
    ort.preload_dlls()
    assert ort.__version__==pins["onnxruntime-gpu"]
    assert 'CUDAExecutionProvider' in ort.get_available_providers()
    return ort


def open_model(path,*,trace=None,custom=None,opt=True):
    ort=lib()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    opts.log_severity_level=3
    opts.graph_optimization_level=(ort.GraphOptimizationLevel.ORT_ENABLE_ALL if opt
                                  else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if trace:
        opts.enable_profiling=True
        opts.profile_file_prefix=str(trace)
    if custom:
        opts.register_custom_ops_library(str(custom))
    stream=str(torch.cuda.current_stream().cuda_stream)
    flags=dict(**SETTINGS,user_compute_stream=stream)
    session=ort.InferenceSession(str(path),sess_options=opts,
                                providers=[("CUDAExecutionProvider",flags),"CPUExecutionProvider"])
    session.disable_fallback()
    assert session.get_providers()==["CUDAExecutionProvider","CPUExecutionProvider"]
    actual=session.get_provider_options()["CUDAExecutionProvider"]
    assert actual["device_id"]=="0" and actual["user_compute_stream"]==stream
    assert actual["use_tf32"]=="0" and actual["cudnn_conv_algo_search"]=="HEURISTIC"
    return session


def cast_depth(i,path):
    """Intervention on a single scalar type. The rest of the serialized graph is unchanged."""
    assert i in (1,2)
    runtime()
    import onnx
    m=onnx.load(verified(i),load_external_data=False)
    n,=[n for n in m.graph.node if n.op_type=="OneHot"]
    original=n.input[1]
    fresh=original+"_study_depth64"
    cast=onnx.helper.make_node("Cast",[original],[fresh],name="study_cast64",to=onnx.TensorProto.INT64)
    n.input[1]=fresh
    k=next(k for k,v in enumerate(m.graph.node) if v.op_type=="OneHot")
    m.graph.node.insert(k,cast)
    onnx.save(m,path)


def npdtype(t):
    return {"tensor(float)":np.float32,"tensor(int64)":np.int64,"tensor(int32)":np.int32}[t]


class Call:
    """Own all bound values, including CPU inputs, beyond the final synchronize."""
    def __init__(self,sess,feed):
        self.sess=sess
        self.feed=feed
        self.io=sess.io_binding()
        assert set(feed)=={n.name for n in sess.get_inputs()}
        for key,x in feed.items():
            if isinstance(x,np.ndarray):
                assert x.flags.c_contiguous
                self.io.bind_cpu_input(key,x)
            else:
                assert x.is_cuda and x.is_contiguous() and x.dtype==torch.float32
                self.io.bind_input(key,"cuda",0,np.float32,list(x.shape),x.data_ptr())
        self.outputs=sess.get_outputs()
        self.buffers=None

    def allocate(self,shapes=None,reuse=None):
        if shapes is None:
            for n in self.outputs:
                self.io.bind_output(n.name,"cuda",0)
            self.run()
            shapes=[v.shape() for v in self.io.get_outputs()]
            self.io.clear_binding_outputs()
        self.buffers=[]
        for i,(n,s) in enumerate(zip(self.outputs,shapes,strict=True)):
            dtype=npdtype(n.type)
            tensor_type=torch.from_numpy(np.empty((),dtype=dtype)).dtype
            if reuse is not None:
                t=reuse[i]
                assert list(t.shape)==list(s) and t.dtype==tensor_type
            else:
                t=torch.empty(tuple(s),device="cuda",dtype=tensor_type)
            # A zero-result NMS detection has a valid, empty output.
            if t.numel():
                self.io.bind_output(n.name,"cuda",0,dtype,list(s),t.data_ptr())
            else:
                self.io.bind_output(n.name,"cuda",0)
            self.buffers.append(t)
        return self

    def run(self):
        self.sess.run_with_iobinding(self.io)
        torch.cuda.synchronize()

    def validate(self):
        assert self.buffers is not None
        for o,x in zip(self.io.get_outputs(),self.buffers,strict=True):
            assert tuple(o.shape())==tuple(x.shape)
            assert not x.numel() or (o.data_ptr()==x.data_ptr() and o.device_name().lower()=="cuda")
        return self.buffers


def inputs(i,r,j,b,s,encoder=None):
    xs=feed(i,r,j,b,s)
    hashes={k:fingerprint(v) for k,v in xs.items()}
    if i==10:
        assert encoder is not None
        aux=Call(encoder,{"input_ids":xs.pop("encoder_ids")}).allocate([(b,s,768)])
        aux.run()
        hidden,=aux.validate()
        assert hidden.isfinite().all()
        xs["encoder_hidden_states"]=hidden
        hashes["encoded"]=fingerprint(hidden.cpu().numpy())
    return xs,hashes


def target_nodes(i):
    runtime()
    import onnx
    g=onnx.load(verified(i),load_external_data=False).graph
    return [(j,n.name,n.op_type) for j,n in enumerate(g.node) if n.op_type in OPS]


def trace_summary(traces):
    nodes=[(n["name"].removesuffix("_kernel_time"),n["args"])
           for n in traces if n.get("cat")=="Node" and n["args"].get("provider")]
    counts=Counter((n["provider"],n["op_name"]) for _,n in nodes)
    targets=[]
    for name,n in nodes:
        if n["op_name"] in (*OPS,*CUSTOM.values()):
            targets.append(dict(name=name,op=n["op_name"],ep=n["provider"][:3],
                                inputs=n["input_type_shape"],outputs=n["output_type_shape"]))
    # No latencies from the profiler are used in the comparison.
    ops=sorted((ep[:3],name,count) for (ep,name),count in counts.items())
    other=sorted((name,n["op_name"],n["provider"]) for name,n in nodes
                 if n["op_name"] not in (*OPS,*CUSTOM.values()))
    return dict(plan=h(json.dumps(other,separators=(",",":")).encode()),
                events=len(nodes),gpu=sum(n["provider"].startswith("CUDA") for _,n in nodes),
                operators=ops,targets=targets)


def observe(sess,xs):
    call=Call(sess,xs)
    for n in call.outputs:
        call.io.bind_output(n.name,"cuda",0)
    call.run()
    p=Path(sess.end_profiling())
    trace=trace_summary(json.loads(p.read_bytes()))
    values=call.io.get_outputs()
    out=[np.asarray(v.numpy()) for v in values]
    assert all(np.isfinite(v).all() for v in out)
    trace.update(outputs=[dict(shape=list(v.shape),dtype=str(v.dtype),digest=fingerprint(v)) for v in out])
    return trace,out


def check_numpy(a,b):
    report=[]
    for x,y in zip(a,b,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype
        err=float(np.max(np.abs(x-y),initial=0))
        close=bool(np.allclose(x,y,rtol=1e-4,atol=1e-4)) if x.dtype==np.float32 else err==0
        report.append(dict(max_abs=err,exact=bool(np.array_equal(x,y)),close=close))
    return report
