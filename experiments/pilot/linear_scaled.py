"""Follow-up with fan-in scaling and exact CUDA Graph kernel inventories."""
import argparse
import ctypes as c
from collections import Counter
from pathlib import Path

import torch

from .common import RESULTS, compare, session, suite, sync_time
from .linear import (TL_CONFIG, TR_CONFIG, accuracy, fp32_projection_buffers,
                     paired, prepacked, projections)


class KernelParams(c.Structure):
    # CUDA_KERNEL_NODE_PARAMS_v1 for the unversioned driver entry point.
    _fields_ = [("func", c.c_void_p), ("grid", c.c_uint * 3), ("block", c.c_uint * 3),
                ("shared", c.c_uint), ("params", c.c_void_p), ("extra", c.c_void_p)]


def inventory(fn):
    """Inspect an extra capture off the timing path. Count kernel nodes only."""
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    graph.instantiate()
    graph.replay()
    torch.cuda.synchronize()
    lib = c.CDLL("libcuda.so.1")

    def call(name, *args):
        code = getattr(lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with CUDA error {code}")

    handle = c.c_void_p(graph.raw_cuda_graph())
    n = c.c_size_t()
    call("cuGraphGetNodes", handle, None, c.byref(n))
    nodes = (c.c_void_p * n.value)()
    call("cuGraphGetNodes", handle, nodes, c.byref(n))
    kernels, other = Counter(), Counter()
    for raw in nodes:
        node, kind = c.c_void_p(raw), c.c_int()
        call("cuGraphNodeGetType", node, c.byref(kind))
        if kind.value != 0:
            other[kind.value] += 1
            continue
        params, name = KernelParams(), c.c_char_p()
        call("cuGraphKernelNodeGetParams", node, c.byref(params))
        call("cuFuncGetName", c.byref(name), c.c_void_p(params.func))
        kernels[name.value.decode()] += 1
    assert output is not None and kernels
    return dict(events=kernels, other=other, count=sum(kernels.values()), source="cuGraphGetNodes")


@torch.inference_mode()
def measure(run, m, k, n):
    run.tags = dict(m=m, k=k, n=n, op="linear_activation")
    x, w, u, r = [torch.randn(s, device="cuda", dtype=torch.float16)
                  for s in ((1, m, k), (n, k), (n, k), (k,))]
    w, u = w / k**.5, u / k**.5
    base = suite("linear_activation", "pytorch")
    tr = suite("linear_activation", "triton", TR_CONFIG)
    tile = suite("linear_activation", "tilelang", TL_CONFIG)
    tile32 = fp32_projection_buffers(run)
    compiled = torch.compile(projections, fullgraph=True, dynamic=False,
                             options={"triton.cudagraphs": False})
    wt, ut = w.T.contiguous(), u.T.contiguous()
    run.write("config", triton=TR_CONFIG, tile=TL_CONFIG, extra_pack_bytes=2*w.numel()*2,
              weight_scale=k**-.5)
    fns = dict(paper_ref=lambda: base.kernel_ff(x, w, u, r),
               paper_tr=lambda: tr.kernel_ff(x, w, u, r),
               paper_tile=lambda: tile.kernel_ff(x, w, u, r),
               prepaid_tile=lambda: prepacked(tile, x, wt, ut, r),
               tile32=lambda: tile32.kernel_ff(x, w, u, r),
               prepaid32=lambda: prepacked(tile32, x, wt, ut, r),
               eager16=lambda: projections(x, w, u, r, True),
               eager32=lambda: projections(x, w, u, r),
               compile16=lambda: compiled(x, w, u, r, True),
               compile32=lambda: compiled(x, w, u, r),
               split32=lambda: paired(x, w, u, r, False),
               fused32=lambda: paired(x, w, u, r, True))
    ref = fns["paper_ref"]()
    for name, fn in fns.items():
        t0 = sync_time()
        y = fn()
        elapsed = sync_time() - t0
        err = accuracy(y, ref)
        run.write("check", arm=name, setup_s=elapsed, **err)
        print(m, name, err, flush=True)
    for a, b in [("split32", "fused32"), ("paper_tile", "prepaid_tile"), ("tile32", "prepaid32")]:
        run.write("pair_check", a=a, b=b, **compare(fns[a](), fns[b]()))
    fns["pack_only"] = lambda: (w.T.contiguous(), u.T.contiguous())
    graphs = run.capture(fns, "graph")
    for key, (replay, out) in graphs.items():
        replay()
        actual = fns[key]()
        if key == "pack_only":
            assert all(torch.equal(a, b) for a, b in zip(out, actual))
        else:
            assert torch.equal(out, actual), key
    run.bench(fns, "direct", blocks=31)
    run.bench({name: pair[0] for name, pair in graphs.items()}, "graph", blocks=31)
    wall = {k: [] for k in fns}
    schedule = [run.order(fns) for _ in range(31)]
    for block in schedule:
        for name in block:
            t0 = sync_time()
            fns[name]()
            wall[name].append(round((sync_time()-t0)*1e6, 6))
    run.write("time", phase="host", samples=wall, order=schedule)
    for key, fn in fns.items():
        run.write("launches", arm=key, **inventory(fn))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    with session(args.out / f"scaled{args.run}.jsonl.gz", 190333+args.run,
                 ["linear.py", "linear_scaled.py"]) as r:
        for shape in ((256, 1024, 4096), (2048, 4096, 16384)):
            measure(r, *shape)
