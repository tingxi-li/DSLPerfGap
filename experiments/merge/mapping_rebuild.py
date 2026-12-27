"""Record or reconcile a clean CPU-only rebuild of the 25 additional-study products.

A capture is external build evidence. Offline mode uses only the recorded digests
and recomputes every match. It never invokes nvcc, cuobjdump or a driver.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .build import CACHE, RESULTS
from .clean_code import package
from .design import read
from .stats import write_csv

META = "mapping_products.csv"
CODE = "mapping_sections.csv"
OVERVIEW = "mapping_rebuild.csv"


def sources(root):
    for group, field, pattern, prs in [
            ("lanes", "side", "lanes/{pr}/{arm}", {"43354"}),
            ("ort", "side", "ort/{pr}-{arm}", {"11053"}),
            ("bags", "arm", "fb-bags/merge_bags_{pr}_{arm}", {"6835", "7021"}),
            ("segments", "arm", "segment-sum/merge_csr_{pr}_{arm}", {"6998"}),
            ("mapping", "trace", "mapping/{pr}-{arm}", {"43354", "11053", "6835", "6998"})]:
        for t in read(root / (group + "_builds.csv")):
            p, a = t["pr"], t[field]
            if p in prs:
                desc = dict(group=group, pr=p, variant=a, path=pattern.format(pr=p, arm=a) + "/operator.so")
                yield desc, t


def capture(clean_cache, clean_results, dest):
    assert clean_cache.resolve() != CACHE.resolve() and clean_results.resolve() != RESULTS.resolve()
    bins, sections = [], []
    for phase, cache, builds in (("measured", CACHE, RESULTS), ("rebuilt", clean_cache, clean_results)):
        for keys, v in sources(builds):
            head, parts = package(cache, keys["path"])
            assert head["binary"] == v["compiled"] and parts
            src = sha256((cache / keys["path"]).with_name("operator.cu").read_bytes()).hexdigest()
            assert src == v[{"bags":"bound", "segments":"source", "ort":"source"}.get(keys["group"], "adapted")]
            bins.append(dict(**keys, phase=phase, revision=v["revision"], source=src, **head, sections=len(parts)))
            sections.extend(dict(**keys, phase=phase, **part) for part in parts)
    assert len(bins) == 50
    write_csv(dest / META, bins)
    write_csv(dest / CODE, sections)


def check(root=RESULTS, dest=None):
    dest = root if dest is None else dest
    rows, data = {}, defaultdict(list)
    for v in read(dest / META):
        k = v["path"], v["phase"]
        assert k not in rows
        rows[k] = v
    for x in read(dest / CODE):
        k = x["path"], x["phase"]
        assert all(rows[k][f] == x[f] for f in ("pr", "group", "variant"))
        assert x["arch"] == "80" and int(x["size"]) % 16 == 0
        data[k].append(tuple(x[f] for f in ("cubin", "index", "symbol", "text", "size")))
    results = []
    for keys, manifest in sources(root):
        a, b = [(keys["path"], label) for label in ("measured", "rebuilt")]
        first, other = rows.pop(a), rows.pop(b)
        for record in (first, other):
            assert all(record[f] == v for f, v in keys.items())
            assert record["revision"] == manifest["revision"]
            assert int(record["sections"]) > 0
            assert len(data[keys["path"], record["phase"]]) == int(record["sections"])
        assert first["binary"] == manifest["compiled"]
        assert first["source"] == manifest[{"bags":"bound", "segments":"source", "ort":"source"}.get(keys["group"], "adapted")]
        code, copy = data.pop(a), data.pop(b)
        results.append(dict(**keys, source=int(first["source"] == other["source"]),
                            binary=int(first["binary"] == other["binary"]),
                            host=int(first["host"] == other["host"]), sections=len(code),
                            same_names=int([t[2] for t in code] == [t[2] for t in copy]),
                            same_code=int([t[3:] for t in code] == [t[3:] for t in copy]),
                            device_bytes=sum(int(z[4]) for z in code)))
    assert not rows and not data and len(results) == 25
    print(len(results), "products", sum(z["sections"] for z in results), "SM80 text sections")
    print({k:sum(v[k] for v in results) for k in ("source", "binary", "host", "same_names", "same_code")})
    return results


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--clean-cache", type=Path)
    cli.add_argument("--clean-results", type=Path)
    cli.add_argument("--dest", type=Path)
    options = cli.parse_args()
    if options.clean_cache or options.clean_results:
        assert options.clean_cache and options.clean_results and options.dest
        options.dest.mkdir(exist_ok=True, parents=True)
        assert not any((options.dest / name).exists() for name in (META, CODE))
        capture(options.clean_cache, options.clean_results, options.dest)
        check(dest=options.dest)
    else:
        assert options.dest is None
        write_csv(RESULTS / "tables" / OVERVIEW, check())
