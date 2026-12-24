"""Precision, prepacking and fusion controls at original linear_activation shapes."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .assets import DATA, digest
from .common import RESULTS, ROOT, compare, session, suite, sync_time, load_py

TR_CONFIG = dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32)
TL_CONFIG = dict(block_M=64, block_N=64, block_K=64, num_stages=2)


@triton.jit
def _pair(X, W, U, R, O, TMP, N: tl.constexpr, K: tl.constexpr,
          FUSED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # All measured dimensions are divisible by their tiles. The only switch
    # is whether normalized FP32 projections go through global memory.
    m = tl.program_id(0) // (N // BN) * BM + tl.arange(0, BM)
    n = tl.program_id(0) % (N // BN) * BN + tl.arange(0, BN)
    a = tl.full((BM, BN), 0, tl.float32)
    b = tl.full((BM, BN), 0, tl.float32)
    sq = tl.full((BM, BK), 0, tl.float32)
    for j in range(0, K // BK):
        k = j * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None]*K + k[None, :])
        sq += x.to(tl.float32) * x.to(tl.float32)
        scaled = (x * tl.load(R+k)[None, :]).to(tl.float16)
        p = n[None, :]*K + k[:, None]
        a += tl.dot(scaled, tl.load(W + p))
        b += tl.dot(scaled, tl.load(U + p))
    inv = tl.rsqrt(tl.sum(sq, 1) / K + 1e-6)
    a *= inv[:, None]
    b *= inv[:, None]
    offset = m[:, None]*N + n[None, :]
    if FUSED:
        tl.store(O + offset, (a * tl.sigmoid(a)) * b)
    else:
        tl.store(O + offset, a)
        tl.store(TMP + offset, b)


@triton.jit
def _activate(A, B, O, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    a, b = tl.load(A + offsets), tl.load(B + offsets)
    tl.store(O + offsets, (a * tl.sigmoid(a)) * b)


def paired(x, w, u, r, fused):
    m, k = x.shape[1:]
    n = w.size(0)
    assert m % 32 == n % 64 == k % 32 == 0
    size = (1, m, n)
    out = x.new_empty(size)
    a, b = (out, out) if fused else (x.new_empty(size, dtype=torch.float32),
                                     x.new_empty(size, dtype=torch.float32))
    _pair[(m//32 * (n//64),)](x, w, u, r, a, b, n, k, fused, 32, 64, 32,
                               num_warps=4, num_stages=2)
    if not fused:
        _activate[(m*n//1024,)](a, b, out, 1024)
    return out


def projections(x, w, u, r, round_hidden=False):
    z = x.view(-1, x.size(-1))
    inv = torch.rsqrt(z.float().square().sum(-1, keepdim=True)/z.shape[-1] + 1e-6)
    z = z*r
    if round_hidden:
        a = torch.bmm(z.unsqueeze(0), w.T.unsqueeze(0)).squeeze(0).float()
        b = torch.bmm(z.unsqueeze(0), u.T.unsqueeze(0)).squeeze(0).float()
    else:
        # Batch one. The torch 2.8 meta kernel for mm.dtype rejects
        # out_dtype, whereas bmm.dtype supports this under torch.compile.
        a = torch.bmm(z.unsqueeze(0), w.T.unsqueeze(0), out_dtype=torch.float32).squeeze(0)
        b = torch.bmm(z.unsqueeze(0), u.T.unsqueeze(0), out_dtype=torch.float32).squeeze(0)
    a, b = a*inv, b*inv
    return (a*a.sigmoid()*b).half().unsqueeze(0)


def fp32_projection_buffers(run):
    source = ROOT / "ViperBench/linear_activation/tilelang_impl.py"
    dst = DATA / "codegen" / "ff_tile32.py"
    dst.parent.mkdir(exist_ok=True, parents=True)
    text = source.read_text()
    lines = ['C_out: T.Tensor((m, n), "float16")',
             'c_pad = torch.zeros(M_pad, N_pad, device=A.device, dtype=torch.float16)']
    for line in lines:
        assert text.count(line) == 1
        text = text.replace(line, line.replace("float16", "float32"))
    dst.write_text(text)
    run.write("edit", parent=digest(source), new=digest(dst), promote=lines)
    with patch("tuning.cache.get_best_config", return_value=TL_CONFIG):
        module = load_py("ff_tile32", dst)
    assert module._TUNED == TL_CONFIG
    return module


def accuracy(y, ref):
    err = compare(y, ref)
    y, ref = y.float(), ref.float()
    failed = (~torch.isfinite(y)) | (~torch.isfinite(ref)) | ((y-ref).abs() > .002+.002*ref.abs())
    return dict(**err, loose=not bool(failed.any()), nonfinite=int((~torch.isfinite(y)).sum()),
                fail_fraction=failed.float().mean().item())


def prepacked(tile, x, wt, ut, r):
    z = x.view(-1, x.size(-1))
    m, k = z.shape
    n = wt.shape[1]
    inv = torch.rsqrt(z.float().square().sum(-1)/k + 1e-6).unsqueeze(1)
    z = z*r
    a = tile._tilelang_gemm(z, wt, m, n, k)
    b = tile._tilelang_gemm(z, ut, m, n, k)
    a, b = a.float()*inv, b.float()*inv
    return (a*a.sigmoid()*b).half().unsqueeze(0)


def launches(fn):
    # Profile separately so the profiler cannot affect measured timings.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return Counter(e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


@torch.inference_mode()
def measure(run, m, k, n):
    run.tags = dict(m=m, k=k, n=n, op="linear_activation")
    x, w, u, r = [torch.randn(s, device="cuda", dtype=torch.float16)
                  for s in ((1, m, k), (n, k), (n, k), (k,))]
    base = suite("linear_activation", "pytorch")
    tr = suite("linear_activation", "triton", TR_CONFIG)
    tile = suite("linear_activation", "tilelang", TL_CONFIG)
    tile32 = fp32_projection_buffers(run)
    compiled = torch.compile(projections, fullgraph=True, dynamic=False,
                             options={"triton.cudagraphs": False})
    wt, ut = w.T.contiguous(), u.T.contiguous()
    run.write("config", triton=TR_CONFIG, tile=TL_CONFIG, extra_pack_bytes=2*w.numel()*2)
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
    # Numeric stress at standard fan-in scaling, separate from all timing.
    ws, us = (w / k**.5), (u / k**.5)
    scaled = base.kernel_ff(x, ws, us, r)
    for name, fn in dict(paper_ref=base.kernel_ff, paper_tile=tile.kernel_ff, paper_tr=tr.kernel_ff,
                         tile32=tile32.kernel_ff, eager32=projections, compile32=compiled,
                         fused32=lambda *args: paired(*args, True),
                         split32=lambda *args: paired(*args, False)).items():
        run.write("scaled", arm=name, **accuracy(fn(x, ws, us, r), scaled))
    fns["pack_only"] = lambda: (w.T.contiguous(), u.T.contiguous())
    graphs = run.capture(fns, "graph")
    for key, (replay, out) in graphs.items():
        replay()
        actual = fns[key]()
        if key == "pack_only":
            assert all(torch.equal(a, b) for a, b in zip(out, actual))
        else:
            assert torch.allclose(out, actual, rtol=0, atol=0, equal_nan=True), key
    run.bench(fns, "direct", blocks=31)
    run.bench({k: pair[0] for k, pair in graphs.items()}, "graph", blocks=31)
    # Single-call completion time includes Python and synchronization.
    wall = {k: [] for k in fns}
    schedule = [run.order(fns) for _ in range(31)]
    for block in schedule:
        for k in block:
            t0 = sync_time()
            fns[k]()
            wall[k].append(round((sync_time()-t0)*1e6, 6))
    run.write("time", phase="host", samples=wall, order=schedule)
    for key, fn in fns.items():
        trace = launches(fn)
        run.write("launches", arm=key, events=trace, count=sum(trace.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    with session(args.out / f"linear{args.run}.jsonl.gz", 190333+args.run, ["linear.py"]) as r:
        for shape in ((256, 1024, 4096), (2048, 4096, 16384)):
            measure(r, *shape)
