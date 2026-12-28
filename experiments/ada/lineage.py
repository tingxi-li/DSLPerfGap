"""Build the CPU-only review-vs-landing controls against the recorded SM89 binaries."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from .primary import read, write

HERE = Path(__file__).resolve().parent.parent / "merge"
FILES = {
    "framework": ("fw_lineage_objects.csv", "fw_lineage_sections.csv"),
    "text": ("later_lineage_objects.csv", "later_lineage_sections.csv", "later_lineage_padding.csv"),
    "ggml": ("later_lineage_ggml.csv", "later_lineage_cuda.csv"),
}
PROJECTS = {
    "paddlegpu": "PaddlePaddle/Paddle", "flowgpu": "Oneflow-Inc/oneflow",
    "llama.cpp": "ggml-org/llama.cpp", "pytorch": "pytorch/pytorch", "onnxruntime": "microsoft/onnxruntime",
}


def compare(name, left, right):
    """Match the second build in emission order, preserving symbol and host differences."""
    assert left and right and left[0].keys() == right[0].keys(), name
    device = "text" in left[0]
    optional = {"symbol", "host", "library"} if device else {
        "binary", "host", "host_size", "size", "library", "commands"}
    changes = {k: 0 for k in sorted(left[0].keys() & optional)}
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        for r in (a, b):
            assert r.keys() == left[0].keys()
            for k in r.keys() & {"binary", "host", "symbol", "text", "library", "commands"}:
                assert re.fullmatch("[a-f0-9]{64}", r[k]), (name, i, k)
            if device:
                assert r["arch"] == "89" and int(r["size"]) > 0 and not int(r["size"]) % 16
        for k in a.keys() - optional:
            assert a[k] == b[k], (name, i, k)
        for k in changes:
            changes[k] += a[k] != b[k]
    return dict(file=name, rows=len(left), device_sections=len(left) if device else "",
                **{k + "_differences": v for k, v in changes.items()})


def verify(root, out):
    """Optional second independent toolchain, in addition to within-build review checks."""
    folder = root / "review-build"
    if not folder.exists():
        return
    assert {p.name for p in folder.iterdir()} == {f for group in FILES.values() for f in group}
    rows = []
    for objects, sections, *extra in FILES.values():
        tables = {}
        for name in (objects, sections, *extra):
            tables[name] = read(root / "merge" / name)
            rows.append(compare(name, tables[name], read(folder / name)))
        assert sum(int(r["sections"]) for r in tables[objects]) == len(tables[sections])
    write(out / "review_build.csv", rows)
    print("Rechecked", sum(r["device_sections"] or 0 for r in rows), "review and landing sections")


def pins():
    """Only fetch objects pinned in the original review inventory."""
    objects = defaultdict(set)
    for r in read(HERE / "fw_lineage_sources.csv"):
        objects[{"pd": "paddlegpu", "of": "flowgpu"}[r["project"]]].add(r["revision"])
    for r in read(HERE / "later_lineage_sources.csv"):
        if r["frame"] == "I" and r["role"] in ("ancestor", "head"):
            objects["llama.cpp"].add(r["revision"])
        if r["pr"] in ("7592", "13641", "151917") and r["role"] in ("ancestor", "head", "old", "new"):
            project = {"L": "pytorch", "J": "onnxruntime"}[r["frame"]]
            objects[project].update(json.loads(r["files"]).values())
    assert objects.keys() == PROJECTS.keys()
    assert all(re.fullmatch(r"[a-f0-9]{40}", key) for group in objects.values() for key in group)
    return objects


def sources(home, fetch):
    """Additional objects stay in local clones, separate from the measured source trees."""
    data = Path(os.environ["MERGE_DATA"]).resolve()
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    if fetch:
        home.mkdir(parents=True, exist_ok=True)
    for project, keys in pins().items():
        root = home / project
        if fetch and not root.exists():
            subprocess.run(["git", "clone", "--shared", "--no-checkout", data / project, root],
                           env=env, check=True)
        git = ["git", "-C", root]
        kind = "blob" if project in ("onnxruntime", "pytorch") else "commit"

        def missing():
            query = subprocess.run([*git, "cat-file", "--batch-check=%(objectname) %(objecttype)"],
                                   input="".join(k + "\n" for k in sorted(keys)), text=True, env=env,
                                   check=True, stdout=subprocess.PIPE)
            observed = dict(s.split() for s in query.stdout.splitlines())
            assert observed.keys() == keys and set(observed.values()) <= {kind, "missing"}
            return [k for k in sorted(keys) if observed[k] == "missing"]

        todo = missing()
        if fetch and todo:
            assert not root.is_symlink() and root.resolve().is_relative_to(home.resolve())
            url = f"https://github.com/{PROJECTS[project]}.git"
            subprocess.run([*git, "-c", "gc.auto=0", "fetch", "--no-tags", "--no-write-fetch-head",
                            url, *todo], env=env, check=True)
            todo = missing()
        if todo:
            raise ValueError(f"Missing pinned {project} objects {todo}. Run the sources step.")
        print(project, len(keys), kind, flush=True)


def build(group, repos, folder):
    """Read the same source bindings and collect fresh code, host and device receipts."""
    from experiments.merge import framework_frame, fw_lineage, ggml_build, later_lineage_ggml, later_lineage_text
    from unittest.mock import patch
    folder.mkdir(parents=True, exist_ok=True)
    # Redirect only the Git object readers. Leave dependency paths, code caches,
    # include directories, commands and the measured libraries intact.
    if group == "framework":
        paths = {k: (u, repos / name, tip) for k, (u, name, tip) in framework_frame.REPOS.items()}
        with patch.object(framework_frame, "REPOS", paths):
            if not (folder / fw_lineage.ELF).exists():
                fw_lineage.collect(folder)
            assert (folder / fw_lineage.INPUT).read_bytes() == (HERE / fw_lineage.INPUT).read_bytes()
            cases, compiled = fw_lineage.compare(folder)
            assert len(cases) == 40 and len(compiled) == 3
    elif group == "text":
        mod = later_lineage_text
        if not (folder / mod.OBJECTS.name).exists():
            mod.collect(repos, folder)
        if not (folder / "later_lineage_padding.csv").exists():
            mod.padded(repos, folder)
        for f in (mod.PIN, mod.BINDINGS):
            name = folder / f.name
            if not name.exists():
                name.symlink_to(f)
            assert name.read_bytes() == f.read_bytes()
        assert len(mod.verify_objects(folder)) == 6
        assert len(mod.verify_pad(folder)) == 2
    elif group == "ggml":
        with patch.object(ggml_build, "SOURCE", repos / "llama.cpp"):
            if not (folder / later_lineage_ggml.RECORD.name).exists():
                later_lineage_ggml.collect(folder)
            assert len(later_lineage_ggml.verify_text(folder)) == 20
    else:
        raise ValueError(group)
    for name in FILES[group]:
        dest = HERE / "results" / name
        if not dest.exists():
            shutil.copyfile(folder / name, dest)
        assert dest.read_bytes() == (folder / name).read_bytes()
        print(name, "checked", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--groups", nargs="+", choices=FILES, default=list(FILES))
    args = cli.parse_args()
    base = Path(os.environ["ADA_ROOT"]).resolve()
    if not __debug__ or HERE != base / "source/experiments/merge" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        cli.error("Run in the private source tree under ADA_ROOT, with assertions and no GPU visible")
    repos = base / "lineage-repos"
    sources(repos, args.fetch)
    if args.build:
        for key in args.groups:
            build(key, repos, base / "check-review" / key)


if __name__ == "__main__":
    main()

