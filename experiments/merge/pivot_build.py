"""Count completed iterations in a separate untimed copy of the old #2752 code."""
import os
from pathlib import Path

from .air_build import FLAGS,PARENT,ROOT,digest,git
from .build import RESULTS
from .stats import write_csv

DIR=ROOT/"rounds"
OLD=ROOT/"old"
HEADER="include/flashinfer/sampling.cuh"


def once(text,target,replacement):
    assert text.count(target)==1, target
    return text.replace(target,replacement)


def changed(header):
    start=header.index("__global__ void TopPRenormProbKernel(")
    end=header.index("\n}",header.index("cudaError_t TopPRenormProb(",start))
    region=header[start:end]
    region=once(region,"float top_p_val, uint32_t d)","float top_p_val, uint32_t d, int32_t* rounds)")
    region=once(region,"  do {\n    double pivot_0",
                "  int32_t iterations = 0;\n  do {\n    ++iterations;\n    double pivot_0")
    marker="  } while (min_gt_low != max_le_high);"
    region=once(region,marker,marker+"\n  if (tx == 0) rounds[row_idx] = iterations;")
    region=once(region,"uint32_t d,\n                           cudaStream_t stream",
                "uint32_t d, int32_t* rounds,\n                           cudaStream_t stream")
    region=once(region,"&top_p_val, &d};","&top_p_val, &d, &rounds};")
    return header[:start]+region+header[end:]


def build():
    from tvm_ffi import cpp
    header=OLD/HEADER
    assert git("show",PARENT+":"+HEADER)==header.read_text().strip()
    edited=DIR/HEADER
    edited.parent.mkdir(exist_ok=True,parents=True)
    edited.write_text(changed(header.read_text()))
    bridge=(OLD/"build/bench.cu").read_text()
    assert digest(OLD/"build/bench.cu")==(
        "c400aaab7588df9cb1d77f59afee2d9d60206a23c8b6cf1c5cfb64ae4fce3d10")
    bridge=once(bridge,"double top_p_val)","double top_p_val, TensorView rounds)")
    bridge=once(bridge,"top_p_val, vocab_size, stream);",
                "top_p_val, vocab_size, static_cast<int32_t*>(rounds.data_ptr()), stream);")
    bridge=once(bridge,"  CHECK_INPUT(probs);","""  CHECK_INPUT(probs);
  CHECK_INPUT(rounds);
  CHECK_DIM(1, rounds);
  TVM_FFI_ICHECK(rounds.size(0) == probs.size(0));
  TVM_FFI_ICHECK(rounds.dtype().code == kDLInt && rounds.dtype().bits == 32);
  TVM_FFI_ICHECK(top_p_val > 0.0 && top_p_val < 1.0);""")
    bridge=once(bridge,"#include <flashinfer/sampling.cuh>",'#include "include/flashinfer/sampling.cuh"')
    build=DIR/"build"
    build.mkdir(exist_ok=True)
    cu=DIR/"count.cu"
    cu.write_text(bridge)
    os.environ["TVM_FFI_CUDA_ARCH_LIST"]=os.environ["TORCH_CUDA_ARCH_LIST"]
    lib=cpp.build("parent_rounds",sources=[str(cu)],extra_include_paths=[
        str(OLD/"include"), str(OLD/"include/flashinfer"), str(OLD/"csrc")],
        extra_cuda_cflags=FLAGS,build_directory=str(build))
    (DIR/"so.txt").write_text(str(lib))
    return dict(base=PARENT,header=digest(header),edited=digest(edited),
                src=digest(cu),binary=digest(Path(lib)))


class Probe:
    def __init__(self):
        import tvm_ffi
        lib=Path((DIR/"so.txt").read_text())
        self.sha=digest(lib)
        self.dll=tvm_ffi.load_module(lib)

    def __call__(self,x,p):
        import torch
        assert x.is_contiguous() and x.dtype==torch.float32 and x.ndim==2
        assert 0<p<1 and x.is_cuda and x.size(1)%4==0
        y=torch.empty_like(x)
        rounds=torch.zeros(x.size(0),device=x.device,dtype=torch.int32)
        self.dll.renorm(x,y,None,float(p),rounds)
        assert rounds.min().item()>0
        return y,rounds.tolist()


if __name__=="__main__":
    write_csv(RESULTS/"pivot_build.csv",[build()])
