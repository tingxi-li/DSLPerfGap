"""CPU-side ablation builds. Generate derived files in a private build cache only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys

from .build import ENTRIES, CACHE, RESULTS, entries, setup
from .fi_build import body, folder, path_for, FLAGS, records, digest
from .design import write

ROOT = CACHE/"intervene"
VECTORS = (1, 4, 8)
TAIL = ("old_trim", "cap", "cap_trim", "new_trim")
TASKS = [f"v{i}" for i in VECTORS] + ["release", "probe"] + list(TAIL)


def source(name):
    i = 116 if name.startswith("v") else 8
    text = (ENTRIES/entries()[i]/"target.py").read_text()
    if i == 116:
        width = int(name[1:])
        assert text.count("vectorize_read_with_alignment<16>") == 2
        text = text.replace("vectorize_read_with_alignment<16>",
                            f"vectorize_read_with_alignment<{width}>")
        text = text.replace('name="int8_quant_vectorized_read"', 'name="controlled_read_'+name+'"')
    else:
        assert name in ("release", "probe")
        if name == "release":
            text = text.replace('"-O3",', '"-O3", "-DNDEBUG",')
        pos = text.index('"""', text.index("return {topk_indices, topk_values};"))
        text = text[:pos]+"""
bool sync_enabled() {
    return tllm_common::doCheckError(c10::cuda::getCurrentCUDAStream());
}
"""+text[pos:]
        text = text.replace('#include <tuple>', '#include <tuple>\nbool sync_enabled();')
        text = text.replace('functions=["default_moe_routing_op"]',
                            'functions=["default_moe_routing_op", "sync_enabled"]')
        text = text.replace("custom_moe_routing_pr6818", "routing_control_"+name)
    return text


def activated(name):
    """Cap-only has the old kernel without launch_bounds. Trim drops the redundant
    epilogue, restricted to dimensions divisible by the full vector width."""
    assert name in TAIL
    ref = "after" if name.startswith("new") else "before"
    sha = records()[4733][ref]
    inc = folder(sha)
    text = (inc/"include/flashinfer/activation.cuh").read_text()
    cu = body(sha, 4733)
    if name.startswith("cap"):
        assert cu.count("d / vec_size, 1024U") == 1
        cu = cu.replace("d / vec_size, 1024U", "d / vec_size, 256U")
    if name.endswith("_trim"):
        start = text.index("  const int64_t remaining_offset")
        end = text.index("#if", start)
        assert "remaining_offset" in text[start:end]
        text = text[:start]+text[end:]
    # Use a local sibling for the changed header. Resolve its relative includes
    # against the original header tree, without modifying the checkout.
    assert cu.count("#include <flashinfer/activation.cuh>") == 1
    cu = cu.replace("#include <flashinfer/activation.cuh>", '#include "ablation.cuh"')
    return inc, text, cu


def compile_one(name):
    from experiments.pilot.common import load_py
    dest = ROOT/name
    dest.mkdir(parents=True, exist_ok=True)
    if name in TAIL:
        from tvm_ffi import cpp
        inc, text, cu = activated(name)
        (dest/"ablation.cuh").write_text(text)
        src = dest/"control.cu"
        src.write_text(cu)
        os.environ["TVM_FFI_CUDA_ARCH_LIST"] = os.environ["TORCH_CUDA_ARCH_LIST"]
        so = cpp.build("tail_"+name, sources=[str(src)], extra_include_paths=[
            str(inc/d) for d in ("include", "include/flashinfer", "csrc")],
            extra_cuda_cflags=FLAGS, build_directory=str(dest))
        (dest/"so.txt").write_text(str(so))
    else:
        setup(116 if name.startswith("v") else 8)
        src = dest/"target.py"
        src.write_text(source(name))
        mod = load_py("ctrl_"+name, src)
        fun = mod._module if name.startswith("v") else mod._get_module
        so = fun().__file__
        (dest/"so.txt").write_text(str(so))


def load_one(name):
    if name in TAIL:
        import tvm_ffi
        return tvm_ffi.load_module((ROOT/name/"so.txt").read_text().strip()).silu_and_mul
    from experiments.pilot.common import load_py
    setup(116 if name.startswith("v") else 8)
    p = ROOT/name/"target.py"
    assert p.read_text() == source(name)
    return load_py("ctrl_"+name, p)


def call(name):
    log = CACHE / "build-logs"
    log.mkdir(parents=True, exist_ok=True)
    with (log/f"control-{name}.log").open("w") as f:
        ret = subprocess.run([sys.executable, "-m", "experiments.merge.control_build", "--one", name],
                             env=dict(os.environ, MAX_JOBS="2", CUDA_VISIBLE_DEVICES=""),
                             stdout=f, stderr=subprocess.STDOUT)
    print(name, ret.returncode, flush=True)
    return ret.returncode


def inventory():
    rows = []
    for name in TASKS:
        d = ROOT/name
        so = Path((d/"so.txt").read_text().strip())
        for p in [so, *sorted(d.glob("*.cu")), *sorted(d.glob("*.cuh")), *sorted(d.glob("*.py"))]:
            rows.append(dict(variant=name, file=p.name, digest=digest(p)))
    write(RESULTS/"control_builds.csv", rows)
    # Static cubin metadata. This is not execution or an occupancy measurement.
    resources = []
    ext = CACHE/"ext/116/TORCH_EXTENSIONS_DIR"
    paths = {k: Path((ROOT/k/"so.txt").read_text().strip()) for k in TASKS if k.startswith("v")}
    paths.update(old=next((ext/"int8_quant_scalar_reduce").glob("*.so")),
                 new=next((ext/"int8_quant_vectorized_read").glob("*.so")))
    for name, path in paths.items():
        raw = subprocess.check_output(["cuobjdump", "-res-usage", path], text=True)
        for ident, regs, stack, shared, local in re.findall(
                r"Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", raw):
            if "dynamic_scaled_int8" not in ident:
                continue
            dtype = ("bf16" if "BFloat16" in ident else "fp16" if "Half" in ident else "fp32")
            resources.append(dict(variant=name, dtype=dtype, symmetric=int("_azp_" not in ident),
                                  registers=regs, static_shared=shared, stack=stack, local=local,
                                  symbol=ident))
    assert len(resources) == 6*len(paths)
    write(RESULTS/"int8_cubin.csv", resources)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--one", choices=TASKS)
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--only", nargs="+", choices=TASKS)
    args = p.parse_args()
    if args.one:
        compile_one(args.one)
    else:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            codes = list(pool.map(call, args.only or TASKS))
        assert not any(codes)
        inventory()
