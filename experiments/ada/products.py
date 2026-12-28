"""Optional full-cache check in addition to the closed study's own rebuilds.

This inspects native files at the time of the audit. It does not describe
JIT code in a CUDA context. A path is a product, not a unique kernel.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .primary import BASE, read, write

RECEIPT = "native_products.csv"
SCALED = "independent-scaled"
FIELDS = ("cubin", "index", "arch", "symbol", "text", "size")
BUILDS = (("clean_sizes", "clean_code"), ("extended_sizes", "extended_code"),
          ("radix_control_sizes", "radix_control_code"), ("mapping_products", "mapping_sections"))
GGML = {"stock": "test-backend-ops", "cap": "test-1024", "executable": "test-submit"}


def runners(raw):
    """Link the graph-enabled CLI programs to the builds loaded in the trials."""
    binaries = {}
    for name in ("topk_builds", "topk_wide", "submit_builds"):
        for r in read(raw / (name + ".csv")):
            side = r.get("arm", r.get("side"))
            if side not in ("old", "new"):
                continue
            for key in (("executable",) if name == "submit_builds" else ("stock", "cap")):
                path = f"llama-graphs/{side}/build/bin/{GGML[key]}"
                assert binaries.setdefault(path, r[key]) == r[key]
    assert len(binaries) == 6
    return binaries


def fingerprint(records, *, symbols=True):
    # Use the full ordered list, including cubin and section indices. Historical
    # inventories come from CSV, while newly disassembled files use integer fields.
    keys = [k for k in FIELDS if symbols or k != "symbol"]
    fields = [[str(row[k]) for k in keys] for row in records]
    assert all(r[2] == "89" and int(r[-1]) > 0 and not int(r[-1]) % 16 for r in fields)
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def paths(cache):
    # Explicit executables exclude e.g. CMake's test programs and compiler probes.
    libraries = {f for f in cache.rglob("*.so") if f.is_file()}
    for link in (f for f in libraries if f.is_symlink()):
        # The two Python packages create runtime aliases to the compiled
        # libraries. Count each actual file once, including it in both roots.
        assert link.relative_to(cache).parts[0] == "bnb_alias"
        assert link.resolve() in libraries
    files = {f.relative_to(cache) for f in libraries if not f.is_symlink()}
    files.update(Path("cccl/unit") / f"{s}_{a}_{n}" for a in ("old", "new")
                 for s in ("cases", "million") for n in (8, 16))
    files.update(Path("host") / f"{t}{i}" for i in range(2) for t in ("git", "task"))
    files.update(Path("llama-graphs") / a / "build/bin" / binary
                 for a in ("old", "new") for binary in GGML.values())
    assert files and all((cache / f).is_file() and not (cache / f).is_symlink() for f in files)
    return files


def compare(first, second):
    from experiments.merge.clean_code import package
    assert first != second
    left, right = paths(first), paths(second)
    assert left == right, sorted(left ^ right)
    for path in sorted(left):
        assert not (first / path).samefile(second / path)
        row = {"path": str(path)}
        names = []
        for side, root in (("cache", first), ("clean", second)):
            empty = []
            meta, sections = package(root, path, empty)
            assert not empty or str(path).startswith("cccl/unit/")
            # Anonymous namespaces can include a compilation-specific identifier.
            # Check symbol digests separately, never strip or sort text sections.
            names.append([s["symbol"] for s in sections])
            info = dict(**meta, sections=len(sections), device=fingerprint(sections, symbols=False),
                        named=fingerprint(sections), empty52=len(empty))
            row.update({f"{side}_{k}": v for k, v in info.items()})
        row["symbol_changes"] = sum(x != y for x, y in zip(*names, strict=True))
        yield row


def from_archive(raw):
    """Check the measurements covered by the original, narrower rebuild scopes."""
    sizes, code = {}, defaultdict(list)
    for products, parts in BUILDS:
        for f, is_product in ((products, True), (parts, False)):
            for q in read(raw / (f + ".csv")):
                if q.get("arm", q.get("phase")) != "measured":
                    continue
                path = q["path"]
                if is_product:
                    assert path not in sizes
                    sizes[path] = q
                else:
                    code[path].append(q)
    assert code.keys() <= sizes.keys() and len(sizes) == 278
    for path, item in sizes.items():
        assert int(item["sections"]) == len(code[path])
        item["device"] = fingerprint(code[path], symbols=False)
        item["named"] = fingerprint(code[path])
    return sizes


def scaled_inputs(root):
    """Join two separate CUB builds without rewriting the manifests used at measurement time."""
    receipts = {q["path"]: q for q in read(root / RECEIPT)}
    expected = {f"cccl/unit/million_{revision}_{k}" for revision in ("old", "new") for k in (8, 16)}
    identities = {}
    builds, text = [], []
    for folder, prefix, arm in (("merge", "cache_", "measured"), (SCALED, "clean_", "rebuild")):
        sizes = read(root / folder / "scaled_builds.csv")
        assert len(sizes) == 4 and {t["path"] for t in sizes} == expected
        sections = defaultdict(list)
        for t in read(root / folder / "scaled_code.csv"):
            assert t["arm"] == "measured" and t["id"] == "scaled"
            sections[t["path"]].append(t)
        assert sections.keys() == expected
        for row in sizes:
            path = row["path"]
            receipt, code = receipts[path], sections[path]
            assert row["arm"] == "measured" and row["id"] == "scaled" and int(row["count"]) == 2**20
            key = tuple(row[k] for k in ("revision", "k", "commit", "input", "extracted", "helper"))
            assert path == f"cccl/unit/million_{key[0]}_{key[1]}"
            assert identities.setdefault(path, key) == key
            assert all((s["revision"], s["k"]) == key[:2] for s in code)
            assert len(code) == int(row["sections"]) > 0
            assert all(row[k] == receipt[prefix + k] for k in ("binary", "host", "size", "host_size", "sections"))
            for symbols, k in ((True, "named"), (False, "device")):
                assert fingerprint(code, symbols=symbols) == receipt[prefix + k]
            builds.append(dict(row, arm=arm))
            text.extend(dict(s, arm=arm) for s in code)
    return builds, text


def snapshots(root, out, final):
    """Compare optional snapshots of the cache before repeated JIT initialization."""
    history = []
    for path in sorted((root / "rebuild_history").glob("*.csv")):
        before = read(path)
        assert len(before) == len({q["path"] for q in before})
        assert before and {v["path"] for v in before} <= final.keys()
        for row in before:
            latest = final[row["path"]]
            different = {key for key in latest if latest[key] != row[key]}
            assert different <= {"cache_binary", "cache_size"}, (row["path"], different)
        history.append(dict(snapshot=path.name, products=len(before),
                            sections=sum(int(v["cache_sections"]) for v in before),
                            matching_host=len(before), matching_device=len(before),
                            changed_files=" ".join(v["path"] for v in before
                                                   if v["cache_binary"] != final[v["path"]]["cache_binary"])))
    if history:
        write(out / "native_history.csv", history)


def verify(root, out):
    """Link post-build files to the earlier receipts by host and device text."""
    receipt = root / RECEIPT
    if (root / SCALED).is_dir():
        scaled_inputs(root)
    if not receipt.exists():
        return
    early = from_archive(root / "merge")
    native = runners(root / "merge")
    rows = read(receipt)
    paths_seen = set()
    summary = []
    for row in rows:
        path = row["path"]
        assert path not in paths_seen and not Path(path).is_absolute() and ".." not in Path(path).parts
        paths_seen.add(path)
        for prefix in ("cache_", "clean_"):
            for field in ("binary", "host", "device", "named"):
                assert re.fullmatch("[a-f0-9]{64}", row[prefix + field])
            assert int(row[prefix + "size"]) >= int(row[prefix + "host_size"]) > 0
            assert int(row[prefix + "sections"]) >= 0
        previous = early.get(path)
        if path in native:
            assert row["cache_binary"] == native[path] and int(row["cache_sections"]) > 0
        for key in ("sections", "device"):
            assert row["cache_" + key] == row["clean_" + key], (path, key)
            if previous:
                assert previous[key] == row["cache_" + key], (path, key)
        if previous:
            assert previous["host"] == row["cache_host"], path
            assert previous["named"] == row["cache_named"], path
        assert 0 <= int(row["symbol_changes"]) <= int(row["cache_sections"])
        assert (row["symbol_changes"] == "0") == (row["cache_named"] == row["clean_named"])
        summary.append(dict(path=path, sections=row["cache_sections"],
                            same_device_text=1, symbol_changes=row["symbol_changes"],
                            same_host=int(row["cache_host"] == row["clean_host"]),
                            same_binary=int(row["cache_binary"] == row["clean_binary"]),
                            same_as_earlier_binary=int(previous["binary"] == row["cache_binary"]) if previous else ""))
    assert early.keys() | native.keys() <= paths_seen
    snapshots(root, out, {q["path"]: q for q in rows})
    write(out / "native_rebuild.csv", summary)
    print("Full build check", len(summary), "products,", sum(int(r["sections"]) for r in summary),
          "identical SM89 sections,", sum(r["same_host"] for r in summary), "matching host .text,",
          sum(r["same_binary"] for r in summary), "matching files")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("clean", type=Path)
    cli.add_argument("out", type=Path, help="Private ADA_ROOT of the original run")
    args = cli.parse_args()
    dest = args.out.resolve() / RECEIPT
    if not __debug__ or dest.exists() or dest.is_relative_to(BASE.resolve()):
        cli.error("Use a fresh receipt in a private Ada run directory")
    write(dest, list(compare(args.cache.resolve(), args.clean.resolve())))

