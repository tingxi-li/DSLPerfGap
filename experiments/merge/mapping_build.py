"""Generate paired diagnostic binaries from the locally rebuilt historical paths.

Compilation never invokes a GPU kernel. Every transformation checks the input
hash against an existing build ledger. Only host variables are changed between
the timed controls. Tracing uses separately compiled kernels.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import subprocess

from . import aten_build, bags_build, lanes_build, ort_build, segments_build
from .bags_source import digest
from .build import CACHE, RESULTS
from .design import read
from .mapping_design import PRS, WORK
from .stats import write_csv

MANIFEST = "mapping_builds.csv"
TARGET = CACHE / "mapping"
PREFACE = r"""
#include <cuda_runtime.h>
static int map_groups;
static int map_active;
#if OBSERVE
static __device__ unsigned* map_out;
#define MAP_ENTER \
  const unsigned map_tid = threadIdx.x + blockDim.x * threadIdx.y; \
  const unsigned map_bin = (blockIdx.x + gridDim.x * blockIdx.y) * 257; \
  unsigned* const map_count = map_out + map_bin + 1 + map_tid; \
  if (map_tid == 0) { unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); map_out[map_bin] = sid; }
#define MAP_ONE ++*map_count
#else
#define MAP_ENTER
#define MAP_ONE
#endif
extern "C" int map_configure(int groups, int active, unsigned* counts) {
  map_groups = groups;
  map_active = active;
#if OBSERVE
  return cudaMemcpyToSymbol(map_out, &counts, sizeof(counts));
#else
  return counts ? 1 : 0;
#endif
}
"""


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def source_info(pr):
    if pr == 43354:
        path, ledger, kind, value = lanes_build.binary(pr, "new"), lanes_build.MANIFEST, "side", "new"
        code, flags, op = "adapted", aten_build.FLAGS, "symbol"
    elif pr == 6835:
        path = bags_build.folder(pr, "off") / "operator.so"
        ledger, kind, value = bags_build.BUILD, "arm", "off"
        code, flags, op = "bound", bags_build.FLAGS, "symbol"
    elif pr == 11053:
        path, ledger, kind, value = ort_build.library(pr, "new"), ort_build.MANIFEST, "side", "new"
        code, flags, op = "source", ort_build.FLAGS, None
    else:
        assert pr == 6998
        path = segments_build.folder("two") / "operator.so"
        ledger, kind, value = segments_build.MANIFEST, "arm", "two"
        code, flags, op = "source", bags_build.FLAGS, "name"
    entry, = (t for t in read(RESULTS / ledger) if int(t["pr"]) == pr and t[kind] == value)
    src = (path.parent / "operator.cu").read_text()
    assert digest(src) == entry[code] and digest(path.read_bytes()) == entry["compiled"]
    return src, entry["revision"], flags, entry[op] if op else None, path.parent


def adapt(pr, code):
    if pr == 43354:
        start = code.index("    int64_t idx = ")
        stop = code.index("    for (int64_t i = warp_id", start)
        code = code[:start] + """    MAP_ENTER;
    int64_t stride = blockDim.y * gridDim.x;
    int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    int tid_in_warp = threadIdx.x;
""" + code[stop:]
        code = replace(code, "j += C10_WARP_SIZE", "j += blockDim.x")
        code = replace(code, "result_ptr[j] = i;", "MAP_ONE; result_ptr[j] = i;")
        start = code.index("    int64_t block = 512;")
        stop = code.index("    compute_cuda_kernel<<<", start)
        return code[:start] + f"""    int grid = {WORK};
    dim3 block(map_groups, 256 / map_groups);
""" + code[stop:]
    if pr == 6835:
        code = code.replace("  int32_t T = rows_per_table.size(0);",
                            "  MAP_ENTER;\n  int32_t T = rows_per_table.size(0);", 1)
        key = "const auto idx = indices[indices_start + i];"
        code = code.replace(key, "MAP_ONE; " + key, 1)
        switch = "#define INVOKE_BOUNDS_CHECK_INDICES(MODE)"
        return replace(code, switch, f"""  thread_group_size = map_groups;
  num_threads = 256;
  grid_dim = {WORK};
{switch}""")
    if pr == 11053:
        key = "const CUDA_LONG N, const size_t repeats) {"
        code = replace(code, key, """const CUDA_LONG N, const size_t repeats, int active) {
  MAP_ENTER;
  if (blockIdx.y >= active) return;""")
        code = replace(code, """  for (size_t i = 0; i < repeats; ++i) {
    output_data[id] = input_val;
    id += N;
  }""", """  id += N * blockIdx.y;
  for (size_t i = blockIdx.y; i < repeats; i += active) {
    MAP_ONE;
    output_data[id] = input_val;
    id += N * active;
  }""")
        start = code.index("void TileMemcpyImpl(")
        end = code.index("// Input size is", start)
        host = code[start:end]
        assert host.count("_TileMemcpyKernel<<<blocksPerGrid,") == 3
        host = host.replace("_TileMemcpyKernel<<<blocksPerGrid,", "_TileMemcpyKernel<<<dim3(blocksPerGrid, map_groups),")
        assert host.count("N, repeats);") == 3
        return code[:start] + host.replace("N, repeats);", "N, repeats, map_active);") + code[end:]
    assert pr == 6998
    code = replace(code, "    values_t* output_data) {", """    values_t* output_data, int active) {
  MAP_ENTER;
  if (blockIdx.y >= active) return;""")
    code = replace(code, "static_cast<int64_t>(gridDim.y) * blockDim.x",
                   "static_cast<int64_t>(active) * blockDim.x")
    code = replace(code, "thread_sum += values_data[i];", "MAP_ONE; thread_sum += values_data[i];")
    code = replace(code, "blocks_per_segment = forced;", "blocks_per_segment = map_groups;")
    # One guarded destination for all four controls, including the sham.
    code = replace(code, "Tensor segment_sum_csr_cuda(", "Tensor map_csr_into(")
    code = replace(code, "&fbgemm_gpu::segment_sum_csr_cuda", "&fbgemm_gpu::map_csr_into")
    code = replace(code, "    const Tensor& values) {", "    const Tensor& values, Tensor output) {")
    code = replace(code, "Tensor values) -> Tensor", "Tensor values, Tensor(a!) out) -> Tensor(a!)")
    code = replace(code, """  auto output = blocks_per_segment > 1
      ? at::zeros(num_segments, values.options())
      : at::empty(num_segments, values.options());""", """  TORCH_CHECK(blocks_per_segment > 1);
  TORCH_CHECK(output.numel() == num_segments && values.scalar_type() == output.scalar_type());
  output.zero_();""")
    return replace(code, "output.mutable_data_ptr<values_t>());", "output.mutable_data_ptr<values_t>(), map_active);")


def folder(pr, trace):
    return TARGET / f"{pr}-{int(trace)}"


def material(pr, trace):
    src, ref, flags, ns, path = source_info(pr)
    name = f"rq_map_{pr}_{int(trace)}"
    code = adapt(pr, src)
    if ns:
        code = replace(code, f"TORCH_LIBRARY({ns},", f"TORCH_LIBRARY({name},")
    assert code.count("MAP_ENTER") == code.count("MAP_ONE") == 1
    code = f"#define OBSERVE {int(trace)}\n" + PREFACE + code
    exports = "ort_setup; ort_launch; ort_destroy;" if pr == 11053 else ""
    api = "{ global: map_configure; " + exports + " local: *; };\n"
    extras = []
    if pr in (6835, 6998):
        extras.append("-I" + str(path / bags_build.INC))
    if pr == 6998:
        extras.append("-I" + str(path))
    meta = dict(pr=pr, trace=int(trace), revision=ref, original=digest(src),
                adapted=digest(code), flags=digest("\n".join(flags)), export=digest(api), symbol=name)
    return code, flags, extras, api, meta


def build(key, torch_root, reuse):
    pr, trace = key
    code, flags, extras, api, meta = material(pr, trace)
    dest = folder(pr, trace)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "operator.so"
    signature = digest(code + api + meta["flags"])
    marker = dest / "complete.txt"
    if not (reuse and marker.exists() and marker.read_text() == signature and target.exists()):
        (dest / "operator.cu").write_text(code)
        (dest / "export.map").write_text(api)
        args = [s.format(torch=torch_root) for s in flags]
        print("Building", pr, "probe" if trace else "timer", flush=True)
        with (dest / "build.log").open("w") as out:
            subprocess.run(["nvcc", *extras, *args], cwd=dest, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        marker.write_text(signature)
    ct.CDLL(str(target)).map_configure
    return dict(**meta, compiled=digest(target.read_bytes()),
                compiler=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])


def check(pr):
    rows = [t for t in read(RESULTS / MANIFEST) if int(t["pr"]) == pr]
    assert [int(r["trace"]) for r in rows] == [0, 1]
    for trace, item in enumerate(rows):
        code, _, _, _, meta = material(pr, trace)
        assert all(item[k] == str(v) for k, v in meta.items())
        base = folder(pr, trace)
        assert (base / "operator.cu").read_text() == code
        assert digest((base / "operator.so").read_bytes()) == item["compiled"]
    return rows


def main():
    import torch
    assert torch.version.git_version == aten_build.TIP
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    opt = parser.parse_args()
    jobs = [(p, t) for p in PRS for t in (False, True)]
    for key in jobs:
        material(*key)
    with ThreadPoolExecutor(max_workers=opt.jobs) as pool:
        rows = list(pool.map(lambda k: build(k, Path(torch.__file__).parent, opt.reuse), jobs))
    write_csv(RESULTS / MANIFEST, rows)
    for pr in PRS:
        check(pr)


if __name__ == "__main__":
    main()
