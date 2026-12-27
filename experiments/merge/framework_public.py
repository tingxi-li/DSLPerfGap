"""Upstream examples and one anchor per change, before local measurement."""
from dataclasses import dataclass
from .framework_frame import ATTEMPT

F,H,B="f32","f16","bf16"


@dataclass(order=True, frozen=True)
class S:
    m:int
    n:int
    t:str=H
    inner:int=1
    k:int=1
    groups:int=1
    mode:int=0
    dist:str="iid"
    flags:int=0


def gn(m,n,h,w,g,t=F,layout=0):
    return S(m,n,t,h*w,w,g,layout)


def top(m,n,k,sorted=True):
    return S(m,n,F,k=k,mode=int(sorted))


def prelu(m,n,spatial,mode=1,t=F):
    return S(m,n,t,spatial,mode=mode)


def select(m,n,inner,k,t=H,dist="iid"):
    return S(m,n,t,inner,k,dist=dist)


def dims():
    """Selected operator examples collapsed to their logical CUDA axes."""
    wide=[S(1,128,F,32768),S(512,896,F,48)]
    nh=[(256,38,26),(256,152,104),(256,76,52),(256,25,33),(256,100,132),(256,50,66),
        (256,10,11),(256,13,13),(256,144,128),(256,74,68),(128,25,42),(128,70,76),
        (256,280,304),(256,304,232),(128,35,38),(256,272,312),(256,320,312),
        (256,280,200),(128,140,152),(128,136,156)]
    rms=[(8,81920),(8,102400),(1,102400),(4,102400),(16,102400),(4,81920),
         (16,81920),(1,81920),(16,40960),(8,40960),(32,102400),(8,30720),
         (1,40960),(4,40960),(32,81920),(4,30720),(32,40960),(1,30720),
         (4,20480),(1,20480),(8,20480),(16,30720),(1,15360),(4,15360)]
    return {
        4058:[S(49152,n) for n in (32,64,128,256,512,1024,2048,4096,8192)],
        9195:[S(49152,n) for n in (1020,1022,1023,1024,508,510,511,512,764,766,767,768)],
        30217:[S(m,n) for m,n in ((71680,4),(71680,9),(71680,20),(150*16*30,30),
                (150*16*33,33),*((16,k) for k in (42,70,127,150,200,256,300)))],
        32396:wide,
        38602:[S(x.m,x.n,t,x.inner) for x in wide for t in (F,H)],
        38992:[S(x.m,x.n,t,x.inner) for x in (S(16,1000),S(32*12*128,128),S(15*16*33,33),*wide) for t in (F,H)],
        39167:[S(28672//(2**i),1024) for i in range(10)],
        39596:[gn(2,c,h,w,32) for c,h,w in nh],
        40941:[top(1,n,5000) for n in (136480,104903,133725)],
        45312:[top(m,n,k) for m in (1,10) for k in (1,10) for n in (30000,300000)],
        46535:[S(m,300000,t) for t in (F,H) for m in (1,64)],
        50362:[S(m,n,t) for m,n in ((65536,64),(65536,128),(32768,256),(262144,64)) for t in (F,H)],
        51131:[prelu(8,1024,3072,mode,t) for t in (F,H) for mode in (0,1)],
        72225:([S(1,128,H,1048576+d,128,mode=1) for d in (0,2,1)]+
               [select(m,n,1,n) for m,n in ((262144,256),(16384,4096),(4096,16384))]+
               [select(128,1024,1024+d,1024) for d in (0,2,1)]),
        72623:[select(128,1024,w,k,F) for k,w in ((131072,1024),(131072,1026),(131072,1025),(65536,1024))],
        77098:[S(m*32,n,B) for m,n in rms],
        78321:[S(m,n,t) for m,n in ((6996,1152),(9052,1152),(8192,4096),(8192,5120),
                 (8192,8192),(512,768),(8192,768),(4096,4096),(16384,1024)) for t in (F,H,B)],
        78409:[top(m,n,k) for m,n,k in ((16384,512,64),(8192,1024,128),
                 (16384,2048,128),(512,8192,64),(512,8192,128))]+
              [top(1,369303,k) for k in (8,16,32,64,128)],
    }


# Text and screenshot inspection yielded these proxy choices. Neither the
# benchmark numbers nor the text are needed to build the synthetic inputs.
PROXY={
    3853:(S(4096,1024),"block size and arithmetic, no example"),
    3987:(prelu(32,64,112*112),"ResNet throughput only, early feature map proxy"),
    4977:(S(65536,16),"small width below one warp"),
    6842:(S(4096,1024),"Welford and piecewise dispatch, shared affine subset"),
    6869:(prelu(4,64,112*122),"shape from fp16 example, common precision fp32"),
    7351:(select(8,4096,128,2048),"no body, embedding-like retrieval"),
    7381:(select(8,4096,128,1024,F),"no body, four updates per bin on average"),
    9373:(gn(8,320,32,32,32,H,1),"NHWC stated, U-Net-like size"),
    9518:(S(4096,4096),"half shared memory, above warp range"),
    10009:(top(1,65536,256),"one row stated, k above both heap thresholds"),
    21087:(top(1,200000,256),"200000 values, k and dtype assumed"),
    28458:(select(1,4096,128,1024,F),"profile, no shape in prose, V2 axis path"),
    29404:(S(4096,128),"short sequence, eligible width and multiple of four"),
    30403:(top(242991,20,1),"reported [20,242991] axis 0, k and dtype assumed"),
    31630:(S(4096,1024,F),"final axis at stated limit, fp32 shared by both"),
    31821:(S(8192,256),"vector load, short last axis"),
    40612:(S(1,128,F,32768),"config IDs without shapes, use earlier non-final case"),
    43118:(S(4096,768),"first fp16 column in screenshot, no row count"),
    43226:(S(4096,3072),"reported width 3072, assumed rows and dtype"),
    65711:(S(4096,4096),"quantized output with residual and bias, first named operator"),
    76890:(S(4096,768),"first registered width, inside new lookup gate"),
    77337:(S(4096,1536),"first remaining registered width in restricted lookup"),
}
# 'pair' needs a new/old comparison on the stated dimensions AND dtype.
# Sorting, data distribution and other unstated flags are still assumptions.
EVIDENCE={
    4058:("variant","body","half forward variants versus cuDNN, shared fused path through 8192"),
    9195:("shape","body","forward padding table, dtype inferred from byte counts"),
    30217:("pair","image0","all 12 displayed fp16 rows"),
    32396:("pair","body","both fp32 benchmarks"),
    38602:("pair","body","both axis configurations and both dtypes"),
    38992:("pair","body","all five axis configurations and both dtypes"),
    39167:("shape","body","standalone table, hidden width 1024, fp16 assumed"),
    39596:("shape","body","20 NCHW examples, fp32 assumed"),
    40941:("pair","body","three vectors, largest and sorted assumed"),
    45312:("pair","image0","eight matrices, largest and sorted assumed"),
    46535:("pair","image0","four A100 examples"),
    50362:("flag","body","eight shapes measured with default first and opt-in separately"),
    51131:("pair","body","both shared and channel weights, channel first assumed"),
    72225:("pair","body","all nine fp16 examples, int32 iid indices, including GPUGather on axis zero"),
    72623:("shape","body","depth-two index rows only, index leading dims folded, types assumed"),
    77098:("pair","image0","24 displayed forward rows, sequence folded into batch"),
    78321:("flag","image1+image0","target width 1152 first, unique flattened shapes, default only"),
    78409:("pair","image1","displayed A100 fp32 rows with 1 < k < n/4, sorted assumed"),
}


def anchors():
    public=dims()
    assert set(public)==set(EVIDENCE) and not set(public).intersection(PROXY)
    result={**{pr:v[0] for pr,v in PROXY.items()}, **{pr:items[0] for pr,items in public.items()}}
    assert set(result)==set(ATTEMPT)
    return result
