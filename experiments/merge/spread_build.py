"""J3d. Change a vector guard or partition the original copy loop over CUDA grid Y."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

from .build import RESULTS
from .design import read
from .ort_build import FLAGS,EXPORT,digest
from .rollback_build import revision
from .spread_design import CANDIDATES,PARTITIONS
from .stats import write_csv
from .zoo_build import binary as origin,MANIFEST as PREVIOUS,widen,DIR

MANIFEST="spread_builds.csv"


def binary(arm):
    if arm in ("merged","aa"):
        return origin(8,"new")
    assert arm in CANDIDATES
    return DIR/("spread-"+arm)/"operator.so"


def intervene(code,arm):
    assert arm in CANDIDATES
    if arm in ("scalar","cap2"):
        for width in ((4,2) if arm=="scalar" else (4,)):
            guard=f"if (num_input_elements % {width} == 0"
            assert code.count(guard)==1
            code=code.replace(guard,guard.replace("if (","if (false && "))
        return code
    p=int(arm[5:])
    assert p in PARTITIONS
    launch="_TileMemcpyKernel<<<blocksPerGrid,"
    loop="  for (size_t i = 0; i < repeats; ++i) {\n    output_data[id] = input_val;"
    # Same load, same innermost store, same total stores. Split only
    # the interval of repeat indices copied by each thread.
    assert code.count(launch)==3 and code.count(loop)==1
    assert "CUDA_LONG id = blockDim.x * blockIdx.x + threadIdx.x;" in code
    return code.replace(launch,f"_TileMemcpyKernel<<<dim3(blocksPerGrid, {p}, 1),").replace(
        loop,f"""  const size_t begin = repeats * blockIdx.y / {p};
  const size_t end = repeats * (blockIdx.y + 1) / {p};
  id += begin * N;
  for (size_t i = begin; i < end; ++i) {{
    output_data[id] = input_val;""")


def compile_arm(text,base,arm):
    code=intervene(text,arm)
    dest=binary(arm)
    dest.parent.mkdir(exist_ok=True,parents=True)
    (dest.parent/"export.map").write_text(EXPORT)
    (dest.parent/"operator.cu").write_text(code)
    with (dest.parent/"compile.log").open("w") as log:
        subprocess.run(["nvcc",*FLAGS],cwd=dest.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    return {**base,"arm":arm,"original":base["source"],"source":digest(code),
            "compiled":digest(dest.read_bytes())}


def main():
    base=next(x for x in read(RESULTS/PREVIOUS) if x["arm"]=="new")
    code,raw=revision("new")
    text=widen(code)
    assert base["source"]==digest(text) and base["original"]==digest(code)
    assert base["revision"]==raw["sha"] and base["flags"]==digest("\n".join(FLAGS))
    assert base["compiled"]==digest(binary("merged").read_bytes())
    with ThreadPoolExecutor(max_workers=4) as threads:
        rows=list(threads.map(lambda a:compile_arm(text,base,a),CANDIDATES))
    write_csv(RESULTS/MANIFEST,rows)
    print("Copy interventions",len(rows))


if __name__=="__main__":
    main()
