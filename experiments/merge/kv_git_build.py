"""Build the two cache launchers used by vLLM #16828 and two layout controls."""
from pathlib import Path
import re
import subprocess

from experiments.pilot.assets import digest
from .native_build import git, GIT, save, sha, OPTIONS
from .build import CACHE, RESULTS
from .stats import write_csv

BEFORE = "de906b95f9d0b9669da902785a9012ac96edd578"
AFTER = "2f925e5777cce9d574292bb6c91ff9f92de3fe62"
DIR = CACHE/"kv_git"
TAG = "vllm_cache_16828"
OPS = ("reshape_and_cache", "reshape_and_cache_flash", "only_key", "only_value")


def read(sha1, path):
    return git("vllm", "show", sha1+":"+path)


def cpp():
    src = read(BEFORE, "csrc/cache_kernels.cu")
    assert src == read(AFTER, "csrc/cache_kernels.cu")
    start = src.rindex("namespace vllm {", 0, src.index("void reshape_and_cache_kernel("))
    end = src.index("}  // namespace vllm", start)+len("}  // namespace vllm")
    device = src[start:end]
    end = src.index("\n}", src.index("void reshape_and_cache_flash("))+2
    host = src[src.index("#define CALL_RESHAPE_AND_CACHE("):end]
    text = src[:src.index("void swap_blocks(")]+device+"\n"+host+"\n"
    # Change just one address calculation in the old writer. Pass new arrays
    # viewed in the old shape for the launcher's block size and vector width.
    old = device[device.index("template"):device.rindex("template", 0,
                                                       device.index("void reshape_and_cache_flash_kernel"))]
    macro = host[:host.index("#define CALL_RESHAPE_AND_CACHE_FLASH(")]
    for field in ("key", "value"):
        changed, n = re.subn(r"const int64_t tgt_"+field+r"_idx =[^;]+;",
                             "const int64_t tgt_"+field+"_idx = slot_idx * n + i;", old)
        assert n == 1 and "tgt_"+("key" if field=="value" else "value")+"_idx" in changed
        both = "namespace vllm {\n"+changed+"}\n"+macro+"\n"
        text += (both.replace("reshape_and_cache", "only_"+field)
                 .replace("CALL_RESHAPE_AND_CACHE", "CALL_ONLY_"+field.upper()))
    return text


def main():
    from torch.utils.cpp_extension import load
    assert git("vllm", "rev-parse", AFTER+"^1").strip() == BEFORE
    DIR.mkdir(exist_ok=True, parents=True)
    tree = subprocess.check_output(["git", "-C", GIT/"vllm", "archive", BEFORE, "csrc"])
    subprocess.run(["tar", "xf", "-", "-C", DIR], input=tree, check=True)
    code = cpp()
    save(DIR/"pages.cu", code)
    args = "(T&,T&,T&,T&,T&,const std::string&,T&,T&)"
    bind = "#include <torch/extension.h>\nusing T=at::Tensor;\n"
    bind += "".join("void "+f+args+";\n" for f in OPS)
    bind += "PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n"
    bind += "".join(f'm.def("{f}", &{f});\n' for f in OPS)+"}\n"
    save(DIR/"bindings.cpp", bind)
    so = load(TAG, [str(DIR/f) for f in ("bindings.cpp", "pages.cu")],
              extra_include_paths=[str(DIR/"csrc")], extra_cuda_cflags=OPTIONS+["-DENABLE_FP8"],
              build_directory=str(DIR), verbose=True).__file__
    save(DIR/"so.txt", str(so))
    write_csv(RESULTS/"page_build.csv", [dict(pr=16828, before=BEFORE, after=AFTER,
                                              original=digest(DIR/"csrc/cache_kernels.cu"),
                                              unit=sha(code), bind=sha(bind), binary=digest(Path(so)))])


if __name__ == "__main__":
    main()
