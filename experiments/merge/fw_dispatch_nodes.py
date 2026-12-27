"""Mechanism check based on the actual captured nodes, without a hardware counter."""
from .framework_check import signature,validate
from .framework_check import BASE
from .fw_dispatch_design import ARMS,knob


def kernels(ns):
    ks=[t for t in ns if t["kind"]==0]
    assert ks and all(t["kernel"] and t["status"]==0 and min(t["grid"]+t["block"])>0 and
                      len(t["grid"])==len(t["block"])==3 and t["shared"]>=0 for t in ks)
    return ks


def path(c,a,ns):
    pr=c["pr"]
    ks=kernels(ns)
    names=" ".join(x["kernel"] for x in ks)
    if pr==78321:
        for part,name in (("fast_ln_v2","v2"),("fast_ln_v1","v1"),
                          ("vectorized_layer_norm","vector"),("LayerNormRowwiseMomentsCUDA","moments"),
                          ("LayerNormForwardI","legacy")):
            if part in names:
                return name
        raise AssertionError((pr,a,names))
    if pr==78409:
        if "KeMatrixTopK" in names:
            return "matrix"
        assert ("mbtopk" in names)!=("sbtopk" in names)
        return "multi" if "mbtopk" in names else "single"
    assert pr==38602
    if a in ("old","aa"):
        assert "NormalSoftmaxForward" not in names
        return "cudnn"
    x,=ks
    assert "NormalSoftmaxForward" in names
    v=0 if a=="new" else knob(c,a)
    dx,dy=(v%1024,v//1024) if v else (32,32)
    assert x["block"]==[dx,dy,1]
    return f"{dx}x{dy}"


def inspect(c,traces,sms,threads):
    p=c["pr"]
    assert set(traces)==set(ARMS[p])
    validate(c,{a:traces[a] for a in BASE})
    full={a:signature(ns,True) for a,ns in traces.items()}
    assert full["old"]==full["aa"] and full["twin"]==full["new"]
    routes={a:path(c,a,v) for a,v in traces.items()}
    rows={}
    for a,v in traces.items():
        ks=kernels(v)
        x=max(ks,key=lambda z:tuple(z["block"]+z["grid"]+[z["kernel"]]))
        grid=block=1
        for n in x["grid"]:
            grid*=n
        for n in x["block"]:
            block*=n
        rows[a]=dict(route=routes[a],grid=grid if len(ks)==1 else -1,block=block if len(ks)==1 else -1,
                     kernels=len(ks),nodes=len(v),descriptor=full[a])
    if p==78321:
        assert routes["legacy"]=="legacy"
        assert routes["compat"] in ("vector","moments")
        assert full["generic"]==full["compat" if c["width_rule"] else "legacy"]
        specialist=routes["new"] in ("v1","v2")
        assert full["old"]==full["bypass"]
        assert full["bypass"]==full["twin" if specialist else "legacy"]
        if not specialist:
            assert full["new"]==full["generic"]
    elif p==78409:
        assert routes["old"]=="matrix" and routes["single"]=="single" and routes["multi"]=="multi"
        assert full["new"]==full["multi" if c["multiblock"] else "single"]
        def sorts(a):
            return [x for x in kernels(traces[a]) if "topk_detail" in x["kernel"] and "ort" in x["kernel"]]
        assert sorts("single") and signature(sorts("single"),True)==signature(sorts("multi"),True)
    else:
        for a in ARMS[p][2:]:
            kernel,=kernels(traces[a])
            assert kernel["kernel"]==kernels(traces["new"])[0]["kernel"]
            dx,dy,_=kernel["block"]
            capacity=sms*threads//(dx*dy)
            nx=min(c["inner"]//dx,capacity)
            assert kernel["grid"]==[nx,min((capacity+nx-1)//nx,c["m"]),1]
    return rows
