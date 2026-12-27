"""Replace only observed CUDA Tile nodes, tracking each dynamic launch."""
import ctypes as ct
from functools import lru_cache,partial

import torch

from .build import RESULTS
from .design import read
from .ort import PARAMS,guarded,launch
from .ort_build import digest
from .rollback_build import MANIFEST as PREVIOUS
from .zoo_assets import runtime
from .zoo_build import binary,NAMES,SHARED,MANIFEST
from .zoo_graph import verified,CUSTOM
from .zoo_design import choices,encode,position

DTYPES={"int32":torch.int32,"int64":torch.int64,"float":torch.float32}
P=ct.c_void_p
I=ct.c_int
Z=ct.c_size_t
H=ct.c_int64


def typed(fn,restype,*args):
    fn.restype=restype
    fn.argtypes=list(args)
    return fn


def path_id(width,arm):
    assert width in (4,8)
    return binary(width,arm)


@lru_cache(maxsize=None)
def implementation(width,arm):
    p=path_id(width,arm)
    b=ct.CDLL(str(p),mode=ct.RTLD_LOCAL)
    typed(b.ort_setup,P,ct.POINTER(P),ct.POINTER(PARAMS))
    typed(b.ort_launch,I,P,P)
    typed(b.ort_destroy,None,P)
    return b


def builds():
    records=read(RESULTS/MANIFEST)
    assert len(records)==4
    info={x["arm"]:x for x in records}
    before={x["arm"]:x for x in read(RESULTS/PREVIOUS)}
    assert digest(SHARED.read_bytes())==info["bridge"]["compiled"]
    for k in NAMES:
        assert info[k]["original"]==before[k]["source"] and info[k]["revision"]==before[k]["sha"]
        assert info[k]["arch"]=="".join(map(str,torch.cuda.get_device_capability()))
        for width,t in ((4,before[k]),(8,info[k])):
            assert digest(path_id(width,k).read_bytes())==t["compiled"]
    return records


def edit_model(i,trace,path):
    runtime()
    import onnx
    original=onnx.load(verified(i),load_external_data=False)
    selected=[]
    for z in trace["targets"]:
        assert z["ep"]=="CUD" and z["op"]=="Tile"
        t,=z["inputs"][0]
        assert list(z["outputs"][0])==[t]
        selected.append((z["name"],t))
    assert 1<=len(selected)<=12 and len(set(selected))==len(selected)
    if i in (3,10,159):
        assert len(selected)==1
    new={}
    for j,n in enumerate(original.graph.node):
        if n.op_type!="Tile":
            continue
        if n.name not in {name for name,_ in selected}:
            continue
        assert not n.attribute and n.domain in ("","ai.onnx")
        slot=next(k for k,(name,t) in enumerate(selected) if name==n.name)
        name,dtype=selected[slot]
        assert name not in new
        n.op_type=CUSTOM[dtype]
        n.domain="org.dslperfgap.tile"
        n.attribute.append(onnx.helper.make_attribute("site",slot))
        new[name]=dict(name=name,site=slot,dtype=dtype,node=j,replacement=n.op_type)
    assert len(new)==len(selected)
    original.opset_import.append(onnx.helper.make_opsetid("org.dslperfgap.tile",1))
    onnx.save(original,path)
    return sorted(new.values(),key=lambda x:x["site"])


class Bridge:
    def __init__(self):
        self.builds=builds()
        shared=ct.CDLL(str(SHARED),mode=ct.RTLD_LOCAL)
        self.shared=shared
        self.reset=typed(shared.study_reset,None)
        self.select=typed(shared.study_select,I,ct.c_uint64)
        self._read=typed(shared.study_read,I,I,P,Z)
        self._capture=typed(shared.study_capture,I,I,P,P,Z,Z)
        configure=typed(shared.study_endpoint,I,I,I,P,P,P)
        for width in (4,8):
            for key,arm in enumerate(NAMES):
                op=implementation(width,arm)
                assert not configure(width,key,op.ort_setup,op.ort_launch,op.ort_destroy)
        self.reset()

    def use(self,arm,total):
        assert not self.select(encode(choices(arm,total)))

    def trace(self,total):
        values=[]
        for j in range(total):
            buf=(H*27)()
            assert not self._read(j,buf,ct.sizeof(buf))
            values.append(position(list(buf)))
        return values

    def copy(self,call,sites,armed):
        self.reset()
        self.use(armed,len(sites))
        call.run()
        metadata=self.trace(len(sites))
        handles=[]
        for j,(site,meta) in enumerate(zip(sites,metadata,strict=True)):
            assert meta["calls"]==1
            dtype=DTYPES[site["dtype"]]
            assert torch.empty((),dtype=dtype).element_size()==meta["width"]
            x=torch.empty(meta["shape"],device="cuda",dtype=dtype)
            y=torch.empty(meta["out"],device="cuda",dtype=dtype)
            handles.append((x,y))
            assert not self._capture(j,x.data_ptr(),y.data_ptr(),x.nbytes,y.nbytes)
        try:
            call.run()
        finally:
            for j in range(len(sites)):
                assert not self._capture(j,None,None,0,0)
        post=self.trace(len(sites))
        for j,((x,y),meta) in enumerate(zip(handles,post,strict=True)):
            assert meta["calls"]==2 and meta["last"]==choices(armed,len(sites))[j]
            assert meta["hist"][meta["last"]]==2
            assert torch.equal(x.repeat(meta["repeats"]),y)
        return post,handles


def isolated(stack,x,meta,arm,guards,keep):
    shapes=((),meta["shape"],meta["out"],meta["repeats"])
    assert tuple(x.shape)==tuple(shapes[1])
    assert meta["xmod"]==meta["ymod"]==0
    y=guarded(shapes[2],x.dtype,x.device,guards)
    keep.append(y)
    if x.numel()==y.numel():
        # prepare the same D2D copy path for identity-only calls
        return partial(y.copy_,x),y
    fields=PARAMS()
    for k,s in enumerate(shapes):
        fields[k][0]=len(s)
        for j,v in enumerate(s):
            fields[k][j+1]=v
    ptr=(P*2)(x.data_ptr(),y.data_ptr())
    b=implementation(x.element_size(),"old" if arm=="aa" else arm)
    handle=b.ort_setup(ptr,ct.byref(fields))
    assert handle
    stack.callback(b.ort_destroy,handle)
    return partial(launch,b,handle,torch.cuda.current_stream().cuda_stream),y
