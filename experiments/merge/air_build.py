"""Rebuild both native dispatch paths of FlashInfer #2752 at the Git edge."""
from pathlib import Path
import os
import re
import subprocess
import tarfile

from .fi_build import REPO, CACHE, FLAGS, git, digest
from .design import HERE, read, write

MERGE = next(r["merge_commit_sha"] for r in read(HERE/"merges.csv") if int(r["id"]) == 41)
PARENT = "4781b428d7fb2b50fed56cc9e0adfd6c99ded7b5"
VERSIONS = {"old": PARENT, "new": MERGE, "force": MERGE}
ROOT = CACHE/"air"
EXTRA = """
int64_t block_count(int64_t batch, int64_t n) {
  int sms;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  return flashinfer::sampling::air_top_p::CalcAirTopPBlockNum<false, float>(batch, n, sms);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(block_count, block_count);
"""
CONTROL = """
void set_blocks(int64_t count) { forced_blocks = count; }
TVM_FFI_DLL_EXPORT_TYPED_FUNC(set_blocks, set_blocks);
"""


def build(key):
    from tvm_ffi import cpp
    revision = VERSIONS[key]
    assert git("rev-parse", MERGE+"^1") == PARENT
    src = ROOT/key
    build = src/"build"
    build.mkdir(parents=True, exist_ok=True)
    files = ["include/flashinfer", "csrc/renorm.cu", "csrc/sampling_utils.h", "csrc/tvm_ffi_utils.h"]
    with subprocess.Popen(["git", "-C", REPO, "archive", revision, "--", *files],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as arc:
            arc.extractall(src, filter="data")
        if proc.wait():
            raise RuntimeError(revision)
    raw = (src/"csrc/renorm.cu").read_text()
    code = re.search(r"^#include .*?^void top_p_renorm_probs\(.*?^\}", raw, re.S | re.M)[0]
    code += "\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(renorm, top_p_renorm_probs);\n"
    if key != "old":
        code += EXTRA
    if key == "force":
        # The only behavioral edit is to the host launcher's block-count decision.
        h = src/"include/flashinfer/air_top_p.cuh"
        text = h.read_text()
        match = "uint32_t blockNum = CalcAirTopPBlockNum"
        assert text.count(match) == 1
        h.write_text(text.replace(match, "uint32_t blockNum = forced_blocks ? forced_blocks : CalcAirTopPBlockNum"))
        code = "static int forced_blocks = 0;\n" + code + CONTROL
    cu = build/"bench.cu"
    if not cu.exists() or cu.read_text() != code:
        cu.write_text(code)
    os.environ["TVM_FFI_CUDA_ARCH_LIST"] = os.environ["TORCH_CUDA_ARCH_LIST"]
    so = cpp.build("air_"+key, sources=[str(cu)], extra_include_paths=[
        str(src/"include"), str(src/"csrc")], extra_cuda_cflags=FLAGS, build_directory=str(build))
    (src/"so.txt").write_text(str(so))
    print(key, "OK", flush=True)
    return dict(arm=key, sha=revision, src=digest(cu), binary=digest(Path(so)))


class Air:
    def __init__(self):
        import tvm_ffi
        self.mods, self.hashes = {}, {}
        for k in VERSIONS:
            path = Path((ROOT/k/"so.txt").read_text().strip())
            self.mods[k] = tvm_ffi.load_module(path)
            self.hashes[k] = digest(path)

    @staticmethod
    def size(b, v):
        # Formula used in flashinfer/sampling.py for is_deterministic=False.
        def aligned(x):
            return ((x+255)//256)*256
        return aligned(384*b) + 2*aligned(4*b*2048) + 2*aligned(4*max(aligned(v//32), 256)*b)

    def blocks(self, b, v):
        return self.mods["new"].block_count(b, v)

    def apply(self, key, x, p, y=None, workspace=None):
        import torch
        if y is None:
            y = torch.empty_like(x)
        if key in ("old", "aa"):
            self.mods["old"].renorm(x, y, None, float(p))
        else:
            if key.startswith("force"):
                self.mods["force"].set_blocks(int(key[5:]))
                key = "force"
            if workspace is None:
                workspace = torch.empty(self.size(*x.shape), device=x.device, dtype=torch.uint8)
            self.mods[key].renorm(x, y, None, float(p), False, workspace)
        return y


if __name__ == "__main__":
    rows = [build(k) for k in VERSIONS]
    write(HERE/"results/air_builds.csv", rows)
