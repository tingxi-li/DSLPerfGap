"""Audit benchmark callback arguments independently of CUDA.

A --body file must be the PR response from GitHub or a raw Markdown body.
Only one reviewed, hash-locked function is eligible for the stand-in trace.
The cross-PR scan reads syntax trees without executing code.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS
import warnings

from .build import HERE, RESULTS
from .design import read
from .stats import write_csv

FOCUS = "https://github.com/sgl-project/sglang/pull/17305"
HASH = "56a2a2f0c3dda75a91fea90638b029e0b5b515399c1fd7ffb9e0b10fc26690d0"
N = tuple(1 << i for i in range(10, 19))
D = (32, 64, 128)
FNS = ("fi", "new", "torch")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def inspect_body(url, body):
    text = (body or "").replace("\r", "")
    fence = chr(96)*3
    sections = re.findall("^"+fence+r"([^\n]*)\n([\s\S]*?)^"+fence+r"[ \t]*$", text, re.M)
    parsed = python = captures = driver = 0
    for language, block in sections:
        language = language.strip().lower()
        if language not in ("python", "python3", "py", ""):
            continue
        python += int(bool(language))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                node = ast.parse(block)
        except (SyntaxError, ValueError):
            continue
        if not node.body:
            continue
        parsed += 1
        driver += int(any(isinstance(t, ast.Call) for t in ast.walk(node)))
        for loop in ast.walk(node):
            if not isinstance(loop, ast.For):
                continue
            assigned = {x.id for x in ast.walk(loop.target) if isinstance(x, ast.Name)}
            for fn in ast.walk(loop):
                if not isinstance(fn, ast.Lambda):
                    continue
                used = {x.id for x in ast.walk(fn.body) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
                args = fn.args
                local = {x.arg for x in args.posonlyargs + args.args + args.kwonlyargs}
                local.update(arg.arg for arg in (args.vararg, args.kwarg) if arg)
                captures += int(bool((assigned & used)-local))
    return dict(url=url, chars=len(text), body_sha=digest(text), fences=len(sections),
                labeled=python, parsed=parsed, calls=driver, loop_lambda_pairs=captures)


def callbacks(candidates, f, freeze):
    # With no argument, the closure reads the final loop variable.
    jobs = {}
    for sample in candidates:
        if freeze:
            def call(sample=sample):
                return f(sample)
        else:
            def call():
                return f(sample)
        jobs[tuple(sample.shape)] = call
    return jobs


def observed(driver):
    """Execute only an exact, manually reviewed, pure benchmark driver."""
    fragment = "\n".join(driver.splitlines()[113:151])
    if digest(fragment) != HASH:
        raise ValueError("Public script drifted. Do not execute changed text.")
    for bind in (0, 1):
        tree = ast.parse(fragment)
        if bind:
            for node in ast.walk(tree):
                if isinstance(node, ast.Lambda):
                    node.args.args = [ast.arg(arg="input")]
                    node.args.defaults = [ast.Name(id="input", ctx=ast.Load())]
            ast.fix_missing_locations(tree)
        logged = []

        def stub(tag):
            return lambda x, *args, **kw: (tag, *x.shape)

        def timer(fn, **kw):
            logged.append(fn())
            return (0., 0., 0.)

        sandbox = {"__builtins__": dict(range=range, tuple=tuple, enumerate=enumerate, print=lambda *x: None)}
        sandbox.update(torch=NS(bfloat16=None, device=str, randn=lambda *s, **kw: NS(shape=s)),
                       flashinfer=NS(norm=NS(rmsnorm=stub("fi"))), rms_norm_kernel=stub("new"),
                       F=NS(rms_norm=stub("torch")), triton=NS(testing=NS(do_bench_cudagraph=timer)))
        exec(compile(tree, "<checked-benchmark-driver>", "exec"), sandbox)
        sandbox["main"]()
        labels = ((h, n, arm) for h in D for n in N for arm in FNS)
        for (width, n, name), (op, actual, heads, d) in zip(labels, logged, strict=True):
            assert heads == 40 and d == width and name == op
            yield dict(bound=bind, width=width, heads=heads, label=n, arm=name, actual=actual)


def public_ranges(text):
    regex = r"\((\d+), 40, (\d+)\): fn\[(\d)\] ([\d.]+) ms"
    raw = re.findall(regex, text)
    assert len(raw) == len(N)*len(D)*len(FNS)
    for d in D:
        for j, arm in enumerate(FNS):
            samples = {int(n): float(t) for n, w, i, t in raw if int(w) == d and int(i) == j}
            assert tuple(samples) == N
            yield dict(width=d, arm=arm, entries=len(N), size_ratio=max(N)/min(N),
                       published_max_over_min=max(samples.values())/min(samples.values()))


def replay():
    for bind in (0, 1):
        for d in D:
            items = [NS(shape=(n, 40, d)) for n in N]
            results = {k: callbacks(items, lambda a: a.shape, bind) for k in FNS}
            for item in items:
                for arm in FNS:
                    n, h, width = results[arm][item.shape]()
                    yield dict(bound=bind, width=width, heads=h, label=item.shape[0], arm=arm, actual=n)


def check(rows):
    replicas = list(replay())
    assert [[str(v) for v in row.values()] for row in rows] == [
        [str(v) for v in item.values()] for item in replicas]
    for b in (0, 1):
        subset = [r for r in replicas if r["bound"] == b]
        assert len(subset) == 81
        print("binding", b, "calls", len(subset),
              "distinct shapes", len({(r["actual"], r["width"]) for r in subset}))


def report(dest=RESULTS/"tables"):
    check(read(HERE/"binding_callbacks.csv"))
    scan = read(HERE/"binding_scan.csv")
    assert len(scan) == len(set(r["url"] for r in scan)) == 122
    assert [x["url"] for x in scan if int(x["loop_lambda_pairs"])] == [FOCUS]
    keys = ("fences", "labeled", "parsed", "calls", "loop_lambda_pairs")
    rows = [dict(item=k, urls=sum(int(x[k]) > 0 for x in scan),
                 units=sum(int(x[k]) for x in scan)) for k in keys]
    write_csv(dest/"binding_counts.csv", rows)
    print(*rows, sep="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--body", type=Path)
    cli.add_argument("--scan", type=Path, help="Local dictionary keyed by canonical PR URL")
    cli.add_argument("--out", type=Path)
    opts = cli.parse_args()
    if opts.scan:
        values = json.loads(opts.scan.read_text())
        urls = {x["url"] for x in read(HERE/"ci_heads.csv")}
        urls.update(x["url"] for x in read(HERE/"replication.csv") if x["include"] == "1")
        assert set(values) == urls
        scan = [inspect_body(u, values[u]["body"]) for u in sorted(urls)]
        text = values[FOCUS]["body"]
    elif opts.body:
        text = opts.body.read_text()
        if opts.body.suffix == ".json":
            text = json.loads(text)["body"]
    else:
        report()
        raise SystemExit()
    rows = list(observed(text))
    check(rows)
    if opts.out:
        write_csv(opts.out/"binding_callbacks.csv", rows)
        write_csv(opts.out/"binding_ranges.csv", list(public_ranges(text)))
        if opts.scan:
            write_csv(opts.out/"binding_scan.csv", scan)
