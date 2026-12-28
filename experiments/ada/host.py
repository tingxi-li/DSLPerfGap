"""Capture host, compiler and board properties without creating a CUDA context."""
from argparse import ArgumentParser
from csv import reader
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess

from .runtime import NAME


def text(*args):
    return subprocess.check_output(args, text=True).strip()


def describe():
    fields = ["index", "name", "uuid", "pci.bus_id", "compute_cap", "memory.total", "power.limit", "driver_version"]
    data = text("nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader")
    boards = [dict(zip(fields, row, strict=True)) for row in reader(data.splitlines(), skipinitialspace=True)]
    assert len(boards) == len({b["uuid"] for b in boards}) == 4
    assert all(b["name"] == NAME and b["compute_cap"] == "8.9" for b in boards)
    cpu = Path("/sys/devices/system/cpu")
    for gpu in boards:
        i = int(gpu["index"])
        cpus = [2 * i + v for v in (0, 1, 16, 17)]
        gpu["launcher_cpus"] = cpus
        gpu["siblings"] = [(cpu / f"cpu{c}/topology/thread_siblings_list").read_text().strip() for c in cpus[:2]]
    proc = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(s.split(":", 1)[1].strip() for s in proc if s.startswith("model name"))
    tools = {k: text(k, "--version").splitlines()[0] for k in ("g++", "cmake", "ninja", "git")}
    for k in ("nvcc", "cuobjdump"):
        tools[k] = text(k, "--version").splitlines()
    lib = {name: metadata.version(name) for name in
           ("torch", "triton", "numpy", "transformers", "tilelang", "nvidia-ml-py", "torchvision")}
    return dict(system=platform.freedesktop_os_release()["PRETTY_NAME"], kernel=platform.release(),
                arch=platform.machine(), cpu=model, logical_cpus=os.cpu_count(), python=platform.python_version(),
                tools=tools, libraries=lib, head=text("git", "rev-parse", "HEAD"), boards=boards)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Record the host in the private measurement directory")
    options = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    encoded = json.dumps(describe(), indent=2) + "\n"
    if options.record:
        root = Path(os.environ["ADA_ROOT"]).resolve()
        assert Path.cwd().resolve() == root / "source"
        output = root / "host.json"
        if output.exists():
            assert output.read_text() == encoded
        else:
            with output.open("x") as f:
                f.write(encoded)
    print(encoded, end="")
