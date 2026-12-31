"""Check the existing clocks under sustained load with exclusive use of GPU 0."""
import argparse
import csv
import os
import time
from pathlib import Path
from statistics import median

import pynvml as nv
import torch
import torch.nn.functional as F

from experiments.pilot.common import telemetry


def capture(step):
    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = step()

    # Keep the captured input, scratch and output addresses alive for all replays.
    def replay(keep_alive=(step, outputs)):
        graph.replay()

    return replay


def workload(name):
    def fp16(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    if name == "graph":
        # Synthetic activation and softmax at C/4733 and B/2985 input 0 shapes,
        # plus the pilot's 256 MiB eviction write. No historical PR code.
        gate, up = fp16(16384, 8192), fp16(16384, 8192)
        x = torch.randn(4096, 4096, device="cuda")
        scratch = torch.empty(256 * 1024**2, device="cuda", dtype=torch.uint8)

        def step():
            scratch.fill_(1)
            return F.silu(gate) * up, x.softmax(dim=1)

        return capture(step)

    if name == "mlp":
        # Packed q25_3 prefill geometry from merge/LM.md and lm_scope.py.
        x = fp16(1, 2048, 2048)
        packed = fp16(2 * 11008, 2048).mul_(0.02)
        down = fp16(2048, 11008).mul_(0.02)

        def mlp():
            gate, up = F.linear(x, packed).chunk(2, dim=-1)
            return F.linear(F.silu(gate) * up, down)

        return capture(mlp)

    if name == "sdpa":
        # Synthetic 8K causal prefill with q25_3 geometry from merge/long_design.py.
        q = fp16(1, 16, 8192, 128)
        k, v = fp16(1, 2, 8192, 128), fp16(1, 2, 8192, 128)
        return capture(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))

    dtype = torch.float16 if name == "fp16" else torch.bfloat16
    a, b = [torch.randn(8192, 8192, device="cuda", dtype=dtype) for _ in range(2)]
    out = torch.empty_like(a)
    return lambda: torch.mm(a, b, out=out)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--load", choices=("fp16", "bf16", "graph", "mlp", "sdpa"), default="fp16")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    sm, mem = int(os.environ["SM_MHZ"]), int(os.environ["MEM_MHZ"])
    nv.nvmlInit()
    dev = nv.nvmlDeviceGetHandleByIndex(0)
    uuid = nv.nvmlDeviceGetUUID(dev).removeprefix("GPU-")
    if telemetry()["other"] or str(torch.cuda.get_device_properties(0).uuid) != uuid:
        raise RuntimeError("Expected an exclusive GPU 0 matching CUDA device 0")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    mismatches = 0
    utilization = []
    with args.out.open("x", newline="") as file, torch.cuda.stream(torch.cuda.Stream()):
        fields = ("seconds", "load", "gr", "util", "reasons", "sm", "mem", "watts", "temp", "other")
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        step = workload(args.load)
        step()
        torch.cuda.synchronize()
        start = time.monotonic()
        elapsed = 0
        while elapsed < args.seconds:
            for _ in range(32):
                step()
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            row = dict(seconds=round(elapsed, 4), load=args.load,
                       gr=nv.nvmlDeviceGetClockInfo(dev, nv.NVML_CLOCK_GRAPHICS),
                       util=nv.nvmlDeviceGetUtilizationRates(dev).gpu,
                       reasons=nv.nvmlDeviceGetCurrentClocksEventReasons(dev), **telemetry())
            writer.writerow(row)
            utilization.append(row["util"])
            if len(utilization) % 100 == 0:
                file.flush()
            if row["other"]:
                raise RuntimeError("Another compute process appeared on GPU 0")
            clocks = row["gr"], row["sm"], row["mem"]
            if clocks != (sm, sm, mem) or row["reasons"] & ~nv.nvmlClocksEventReasonGpuIdle:
                mismatches += 1
    if median(utilization) < 95:
        raise SystemExit("Insufficient load for a clock check (median utilization below 95%)")
    if mismatches:
        raise SystemExit(f"{mismatches} samples with clock deviations or non-idle event reasons")
    print(f"{args.load} held {sm}/{mem} MHz for {elapsed:.2f} s ({len(utilization)} samples)")


if __name__ == "__main__":
    main()
