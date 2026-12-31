"""Prepare ViperBench's current fixtures for the archived Triton correctness cases.

The checked-in test.py files all invoke TileLang. Keep their inputs, comparator
and seeds, use the matching Triton binding, and run the original test driver
in a separate directory with a pre-sweep cache. This script never runs CUDA.
"""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "ViperBench"


def fixture(path):
    source = path.read_text()
    imports = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)]
    binding, = [n.names[0] for n in imports if n.module == "tilelang_impl"]
    triton = ast.parse(path.with_name("triton_impl.py").read_text())
    assert binding.name in {n.name for n in triton.body if isinstance(n, ast.FunctionDef)}
    # Keep the local wrapper intact, including allocating output buffers.
    source = source.replace("from tilelang_impl import ", "from triton_impl import ")
    source = source.replace(binding.asname, "candidate_impl")
    if path.parent.name == "cross_entropy":
        assert 'kernel_name + "_tilelang"' in source and "{kernel_name}_tilelang.json" in source
        source = source.replace('kernel_name + "_tilelang"', "kernel_name")
        source = source.replace("{kernel_name}_tilelang.json", "{kernel_name}.json")
        source = source.replace("TileLang", "Triton")
    else:
        assert source.count("run_tilelang_test(") == 1
        source = source.replace("import run_test, run_tilelang_test", "import run_test")
        source = source.replace("run_tilelang_test", "run_test")
        if "def triton_fn(" in source:
            source = source.replace(", tilelang_fn)", ", triton_fn)")
            source = source.replace(", tilelang_fn,", ", triton_fn,")
    assert not any(s in source for s in ("from tilelang_impl", "run_tilelang_test(", "_tilelang.json"))
    compile(source, str(path), "exec")
    return source.encode()


def prepare(run):
    dest = run / "viper-triton"
    base = run / "legacy/ViperBench"
    fixtures = sorted(base.glob("*/test.py"))
    assert len(fixtures) == 22
    files = {Path(k): (base / k).read_bytes() for k in ("test_utils.py", "run_all.py", "tuning/cache.py")}
    files[Path("tuning/__init__.py")] = b""
    cache = Path("results/tuning_cache.json")
    files[cache] = (ROOT / cache).read_bytes()
    assert not any(k.endswith("/H100_PCIe") for k in json.loads(files[cache]))
    count = 0
    for path in fixtures:
        kernel = path.parent.name
        def labels(suffix):
            data = json.loads((ROOT / f"results/{kernel}{suffix}.json").read_text())
            return [case["name"] for case in data["test_cases"]]
        assert labels("") == labels("_tilelang")
        count += len(labels(""))
        files[path.relative_to(base)] = fixture(path)
        for name in ("pytorch_impl.py", "triton_impl.py"):
            p = path.with_name(name)
            files[p.relative_to(base)] = p.read_bytes()
    assert count == 118
    records = [f"{sha256(data).hexdigest()}  {p}\n" for p, data in sorted(files.items())]
    files[Path("SOURCE_SHA256SUMS")] = "".join(records).encode()
    for name, data in files.items():
        p = dest / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(data)
        assert p.read_bytes() == data, name
    print(f"Verified {len(fixtures)} Triton fixtures for {count} archived cases")


if __name__ == "__main__":
    prepare(Path(os.environ["STUDY_RUN"]).resolve())
