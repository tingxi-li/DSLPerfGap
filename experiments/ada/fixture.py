"""Additional frame K/M check on hash-identical tensors. Use the original timed kernels and guards."""
from argparse import ArgumentParser
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from experiments.merge.build import RESULTS

HERE = Path(__file__).resolve().parent
THREADS = 256
CAP = 108 * 2048 // THREADS
ADA_CAP = 142 * 1536 // THREADS


def resize(graph, blocks):
    from experiments.merge.driver_graph import checked, launches
    from experiments.merge.residency_driver import api, read_node
    node, = launches(graph)
    assert node["kind"] == 0 and "distribution_elementwise_grid_stride_kernel" in node["kernel"], node
    assert node["grid"] == [ADA_CAP, 1, 1] and node["block"] == [THREADS, 1, 1] and not node["shared"], node
    d = api()
    length = C.c_size_t(1)
    handles = (C.c_void_p * 1)()
    checked(d.cuGraphGetNodes, graph.raw_cuda_graph(), handles, C.byref(length))
    assert length.value == 1 and handles[0]
    p = read_node(handles[0])
    p.grid[0] = blocks
    checked(d.cuGraphKernelNodeSetParams_v2, handles[0], C.byref(p))
    assert launches(graph) == [dict(node, grid=[blocks, 1, 1])]


def sample(torch, out, generator, kind, scale, normal):
    def draw():
        if kind == 0:
            out.uniform_(0, 1, generator=generator)
        elif kind == 1:
            normal(out, 0, scale, generator=generator)
        else:
            out.random_(0, kind, generator=generator)

    n = out.numel()
    assert out.is_cuda and out.is_contiguous() and 0 < n < 2**31
    blocks = min(CAP, (n + THREADS - 1) // THREADS)
    if blocks <= ADA_CAP:
        draw()
        return out
    start = generator.get_offset()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    graph.register_generator_state(generator)
    origin = torch.cuda.current_stream()
    s = torch.cuda.Stream()
    s.wait_stream(origin)
    with torch.cuda.stream(s):
        graph.capture_begin()
        draw()
        graph.capture_end()
        resize(graph, blocks)
        graph.instantiate()
        graph.replay()
        s.synchronize()
    graph.reset()
    delta = 4 * ((n - 1) // (4 * THREADS * blocks) + 1)
    generator.set_offset(start + delta)
    return out


class Fixture:
    """Override contiguous random draws only during input setup in the K and M runners."""
    def __init__(self, torch):
        self.torch = torch
        self.normal = torch.Tensor.normal_

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def draw(self, kind, shape, *, generator, dtype, device, scale=1):
        torch = self.torch
        assert device == "cuda" and generator.device.type == "cuda"
        assert (kind in (0, 1) and dtype in (torch.float32, torch.float16, torch.bfloat16)) or (
            kind in (16, 256) and dtype == torch.uint8)
        result = torch.empty(shape, dtype=dtype, device=device)
        return sample(torch, result, generator, kind, scale, self.normal)

    def randn(self, shape, **kw):
        return self.draw(1, shape, **kw)

    def rand(self, shape, **kw):
        return self.draw(0, shape, **kw)

    def randint(self, low, high, shape, **kw):
        if low == 0 and high in (16, 256):
            return self.draw(high, shape, **kw)
        # Sampling uses a small vector of seeds where both devices use the same grid.
        assert (low, high) == (1000, 2000)
        return self.torch.randint(low, high, shape, **kw)


def expected(group, pr, trial):
    path = HERE / "reference" / f"{group}-inputs-{pr}-{trial}.json"
    items = json.loads(path.read_text())
    return {int(i): v for i, v in items.items()}, path


def generator(group, draws):
    if group == "aten":
        from experiments.merge import aten
        original = aten.make_inputs
        def generate(q, r):
            with patch.object(aten, "torch", draws):
                return original(q, r)
        return aten, "make_inputs", generate
    from experiments.merge import lm, lm_inputs
    original = lm.Task
    def normal(tensor, mean, std, *, generator):
        assert (mean, std) == (0, .5) and tensor.is_contiguous() and tensor.is_cuda
        return tensor.copy_(draws.draw(1, tuple(tensor.shape), generator=generator,
                                      dtype=tensor.dtype, device="cuda", scale=std))
    def make_task(q, r):
        with patch.object(lm_inputs, "torch", draws), patch.object(draws.torch.Tensor, "normal_", normal):
            return original(q, r)
    return lm, "Task", make_task


def run(group, pr, trial, smoke):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from experiments.pilot.common import session
    import torch
    assert "experiments.ada.guard" in (RESULTS.parent / "locked.sh").read_text()
    ref, path = expected(group, pr, trial)
    bench, hook, generate = generator(group, Fixture(torch))
    code = [HERE / "fixture.py", path, RESULTS.parent / "driver_graph.py", RESULTS.parent / "residency_driver.py"]
    info = dict(method="aten_native_grid", block=THREADS, max_blocks=CAP, native_blocks=ADA_CAP,
                torch=str(torch.__version__), source=sha256(code[0].read_bytes()).hexdigest(),
                reference=sha256(path.read_bytes()).hexdigest(), group=group, pr=pr, run=trial)
    dest = group + "_fixed"
    if smoke:
        assert trial == 0
        out = RESULTS.parent / "attempts" / (dest + "_preflight") / f"{pr}-3.jsonl.gz"
        with session(out, bench.seed(pr, trial), [*code, *(RESULTS.parent / f for f in bench.FILES)]) as log:
            log.write("fixture", smoke=True, **info)
            for q in bench.sequence(pr, trial):
                value = generate(q, trial)
                hashes = [bench.fingerprint(t) for t in value[0]] if group == "aten" else value.meta["input"]
                match = hashes == ref[q["index"]]
                log.write("input", index=q["index"], hashes=hashes, matches=match)
                assert match, (pr, q["index"], hashes, ref[q["index"]])
                del value
        print(group, pr, len(ref), "inputs match", flush=True)
        return

    @contextmanager
    def tagged(out, seed, files):
        with session(out, seed, [*files, *code]) as log:
            seen = set()
            write = log.write
            def checked(kind, **kw):
                if kind == "configuration":
                    kw["fixture"] = info
                if kind == "case":
                    i = log.tags["index"]
                    actual = kw["hashes"] if group == "aten" else kw["meta"]["input"]
                    assert i not in seen and actual == ref[i], (group, pr, trial, i, actual, ref[i])
                    seen.add(i)
                write(kind, **kw)
            with patch.object(log, "write", checked):
                yield log
                assert seen == set(ref)
    with patch.multiple(bench, **{hook: generate, "session": tagged}):
        bench.main(SimpleNamespace(pr=pr, run=trial, smoke=False, out=RESULTS / dest))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=("aten", "lm"))
    cli.add_argument("--pr", type=int)
    cli.add_argument("--run", type=int, choices=range(3))
    cli.add_argument("--smoke", action="store_true")
    opt = cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    if opt.group and opt.pr and opt.run is not None:
        run(opt.group, opt.pr, opt.run, opt.smoke)
    else:
        cli.error("Specify a group, PR and trial")
