"""Isolated Torchvision NMS namespaces, with matching compile options for every history."""
import argparse
import ast
import os
from types import SimpleNamespace

from .build import CACHE, RESULTS
from .design import read
from .nms_source import bindings, digest, setup
from .stats import write_csv

STAGE = CACHE/"nms"
OPTIONS = ("-O3", "-std=c++17")
NATIVE = ("divide","skip_mul","early","host","device","skip","multiply")


def mutate(pair):
    """The PR #1704 hunks change the threshold test and the block triangle."""
    old = pair["divide"][0]
    new = pair["skip_mul"][0]
    assert pair["divide"][1] == pair["skip_mul"][1]
    text = "if (row_start > col_start) return;"
    assert old.count("// "+text)==1 and new.count(text)==1
    skip = old.replace("// "+text,text)
    multiply = new.replace(text,"// "+text)
    assert skip.replace(text,"// "+text)==old and multiply.replace("// "+text,text)==new
    assert skip.count("return interS /") == multiply.count("return interS >") == 1
    return dict(**pair, skip=(skip,pair["divide"][1]), multiply=(multiply,pair["divide"][1]))


def adapt(name, code):
    """Only change the dispatcher registration and adapt the legacy float API."""
    group = "merge_nms_"+name
    tail = ""
    if "TORCH_LIBRARY_IMPL(" in code:
        assert code.count("TORCH_LIBRARY_IMPL(")==1
        body = code[:code.index("TORCH_LIBRARY_IMPL(")]
        tail = "\n} // namespace ops\n} // namespace vision\n"
    else:
        assert name in ("divide","skip_mul","skip","multiply")
        # Anonymous namespace also prevents device symbols from interposing.
        marker = "int const threadsPerBlock ="
        assert code.count(marker)==1
        assert code.count("dets_sorted.type()")==1
        src = code.replace("dets_sorted.type()","dets_sorted.scalar_type()")
        body = "#include <torch/library.h>\n"+src.replace(marker,"namespace {\n"+marker)
        body += """
at::Tensor nms_entry(const at::Tensor& boxes, const at::Tensor& scores, double threshold) {
  return nms_cuda(boxes, scores, static_cast<float>(threshold));
}
} // namespace

"""
    fn = "nms_kernel" if tail else "nms_entry"
    return (body + 'TORCH_LIBRARY('+group+', m) {\n'
            '  m.def("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor");\n'
            '}\nTORCH_LIBRARY_IMPL('+group+', CUDA, m) {\n'
            '  m.impl("nms", TORCH_FN('+fn+'));\n}\n'+tail)


def compile_one(name, src, helper):
    from torch.utils.cpp_extension import load
    p = STAGE/name
    p.mkdir(exist_ok=True,parents=True)
    code = adapt(name,src)
    path = p/"nms.cu"
    path.write_text(code)
    (p/"cuda_helpers.h").write_text(helper)
    target = "nms_"+name
    load(name=target,sources=[str(path)],extra_cuda_cflags=list(OPTIONS),
         extra_cflags=list(OPTIONS),build_directory=str(p),is_python_module=False,verbose=True)
    lib = p/(target+".so")
    assert lib.is_file()
    return dict(arm=name, source=digest(src), helper=digest(helper), generated=digest(code),
                lib=digest(lib.read_bytes()), sm=os.environ["TORCH_CUDA_ARCH_LIST"],
                flags=" ".join(OPTIONS))


def build(only):
    setup()
    originals, wrappers = bindings()
    kernels = mutate(originals)
    assert tuple(kernels)==NATIVE
    rows = []
    for name,(src, helper) in kernels.items():
        if only and name not in only:
            continue
        print("Building",name,flush=True)
        rows.append(compile_one(name,src,helper))
    if not only:
        write_csv(RESULTS/"nms_builds.csv",rows)
    return rows


def namespace(tag):
    return "merge_nms_"+tag


def functions(wrapper, native, tables, observe=None):
    """Execute the pinned Python function bodies on the selected CUDA op, in eager mode."""
    import torch
    import torchvision
    from torchvision.extension import _assert_has_ops
    from torchvision.utils import _log_api_usage_once
    code = tables[wrapper]
    ns=dict(torch=torch, torchvision=torchvision, Tensor=torch.Tensor, __name__="torchvision.ops.boxes",
            _assert_has_ops=_assert_has_ops, _log_api_usage_once=_log_api_usage_once)
    for f,src in code.items():
        body=src.replace("torch.ops.torchvision.nms(", "torch.ops."+namespace(native)+".nms(")
        assert (body!=src) == (f=="nms")
        assert len(ast.parse(body).body)==1
        exec(compile(body,f"nms/{wrapper}/{native}/{f}", "exec"),ns)
    short={"one":"nms","batch":"batched_nms","loop":"_batched_nms_vanilla","offset":"_batched_nms_coordinate_trick"}
    if observe is not None:
        def record(callee, label):
            def callback(*args,**kwargs):
                observe.append((label,int(args[0].shape[0])))
                return callee(*args,**kwargs)
            return callback
        for label, name in short.items():
            if name in ns:
                ns[name]=record(ns[name],label)
    return SimpleNamespace(**{k:ns[v] for k,v in short.items() if v in code})


def libraries():
    import torch
    import torchvision
    assert torchvision.extension._has_ops()
    rec = read(RESULTS/"nms_builds.csv")
    assert tuple(t["arm"] for t in rec)==NATIVE
    original, wrappers = bindings()
    source=mutate(original)
    for row in rec:
        name = row["arm"]
        file = STAGE/name/("nms_"+name+".so")
        raw,helper=source[name]
        assert digest(raw)==row["source"] and digest(helper)==row["helper"]
        assert digest(adapt(name,raw))==row["generated"]
        assert digest(file.read_bytes())==row["lib"]
        torch.ops.load_library(str(file))
        assert hasattr(getattr(torch.ops,namespace(name)),"nms")
    return wrappers,rec


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",nargs="+",choices=NATIVE)
    arg=parser.parse_args()
    print(build(arg.only))
