"""Withhold scalar divisibility information at the exact same GroupNorm input."""
import argparse
from functools import lru_cache
import gc
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import FunctionType

import torch
import triton

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .group import load_api, check, OLD, NEW, EPS

COLS = dict(x="X_col_stride", y="Y_col_stride", w="hidden_size")
ROWS = ("X_row_stride", "Y_row_stride")
BASE, BATCH, GROUPS = 16384, 16, 12
FILE = ("DIVISIBILITY.md", "divisibility.py", "group.py", "locked.sh")


def cells(cpg):
    return [BASE//cpg+d for d in range(-32//cpg, 32//cpg+1)]


@lru_cache(maxsize=128)
def inspect_code(code, ir):
    with TemporaryDirectory() as td:
        path = Path(td)/"group.cubin"
        path.write_bytes(code)
        info = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
        dump = subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)
    reg, stack = re.search(r"REG:(\d+)\s+STACK:(\d+)", info).groups()
    instructions = re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)\s", dump)
    assert instructions
    sig, = [s for s in ir.splitlines() if "tt.func public @_group_norm_forward_kernel" in s]
    attrs = [int(i) for i in re.findall(r"%arg(\d+): i32 \{tt.divisibility = 16", sig)]
    out = dict(cubin=sha256(code).hexdigest(), sass=sha256(dump.encode()).hexdigest(),
               signature=sha256(sig.encode()).hexdigest(), aligned=attrs, reg=int(reg),
               stack=int(stack), instructions=len(instructions))
    for op in ("LDL","STL","LDG","STG"):
        items = [v for v in instructions if v.split(".")[0]==op]
        out[op.lower()] = len(items)
        if op in ("LDG","STG"):
            out[op.lower()+"128"] = sum(".128" in s for s in items)
    return out


class Adapt:
    def __init__(self, entry, force=None, omit="", warps=4):
        env = entry.__globals__.copy()
        key = "_group_norm_forward_kernel"
        jit = env[key]
        self.omit = [COLS[k] for k in omit]
        self.kernel = (triton.jit(jit.fn, do_not_specialize_on_alignment=self.omit)
                       if self.omit else jit)
        self.force = force
        self.warps = warps
        self.meta = None
        env[key] = self
        self.forward = FunctionType(entry.__code__, env)

    def __getitem__(self, grid):
        def invoke(*args, **kw):
            if self.force:
                kw["BLOCK_SIZE"] = self.force
            if self.warps != 4:
                kw["num_warps"] = self.warps
            jit = self.kernel[grid](*args, **kw)
            if self.meta is None:
                assert grid == (BATCH,GROUPS)
                info = inspect_code(jit.asm["cubin"], jit.asm["ttir"])
                assert info["reg"] == jit.n_regs
                assert self.warps == jit.metadata.num_warps
                # TTIR elides BLOCK_SIZE and the two value-1 strides.
                scalars = dict(zip(self.kernel.arg_names, args))
                constants = [k for k,v in scalars.items() if isinstance(v,int) and v==1]
                assert constants == ["Mean_col_stride","RSTD_col_stride"]
                names = [k for k in scalars if k not in constants]
                for name in (*COLS.values(), *ROWS):
                    expected = scalars[name] % 16 == 0 and name not in self.omit
                    assert (names.index(name) in info["aligned"]) == expected, (name, info, scalars[name])
                self.meta = dict(**info, spills=jit.n_spills, warps=self.warps, block=kw["BLOCK_SIZE"],
                                 omitted=self.omit, grid=list(grid), shared=jit.metadata.shared,
                                 fact="".join(k for k,v in COLS.items() if names.index(v) in info["aligned"]))
            return jit
        return invoke


def jobs(fns):
    old, new = fns["old"], fns["new"]
    return dict(old=Adapt(old), aa=Adapt(old), new=Adapt(new), fixed=Adapt(new, BASE),
                omit=Adapt(new, BASE, "xyw"), eight=Adapt(new, BASE, warps=8),
                eight_omit=Adapt(new, BASE, "xyw", 8),
                **{k:Adapt(new, BASE, k) for k in ("x","y","w","xy","xw","yw")})


def sweep(run, fns, seed, short):
    arms = jobs(fns)
    for cpg in run.order([4] if short else [2,4,8,16]):
        channels = GROUPS*cpg
        torch.manual_seed(seed+cpg)
        lengths = cells(cpg)
        x0 = torch.randn(BATCH, channels, max(lengths), device="cuda")
        weight, bias = [torch.randn(channels, device="cuda") for _ in range(2)]
        for h in run.order([4095,4096,4100] if short else lengths):
            w = h*cpg
            run.tags.update(cpg=cpg, length=h, width=w, offset=w-BASE)
            x = x0[:, :, :h].contiguous()
            original = x.clone()
            gold = torch.ops.aten.native_group_norm(x, weight, bias, BATCH, channels, h, GROUPS, EPS)
            selected = {k:v for k,v in arms.items() if w==BASE or k=="aa" or len(k)>2}
            for obj in selected.values():
                obj.meta = None

            def call(arm):
                y, _, mu, inv, _ = selected[arm].forward(x, channels, GROUPS, weight, bias, EPS)
                return y, mu, inv
            graphs = run.capture({k:lambda name=k: call(name) for k in selected}, "alignment")
            for name, (fn, out) in graphs.items():
                fn()
                check(run, name, out, graphs["old"][1], gold, selected[name])
            for prep in run.order(["evict", "repeat"]):
                run.bench({k:g[0] for k,g in graphs.items()}, "alignment", blocks=31, prep=prep)
            assert torch.equal(x, original)
            print("divisibility", cpg, h, *(selected[k].meta["fact"] for k in ("fixed","omit")), flush=True)
            del x, original, gold, graphs
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main(args):
    seed = 190643+args.run*100_000
    file = args.out/f"grid-{args.run}.jsonl.gz"
    with session(file, seed, [str(HERE/x) for x in FILE]) as run:
        fns, _, hashes = load_api()
        run.tags = dict(pr=1112, run=args.run)
        run.write("configuration", before=OLD, after=NEW, hashes=hashes, smoke=args.smoke, eps=EPS)
        sweep(run, fns, seed, args.smoke)
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS/"divisibility")
    main(parser.parse_args())
