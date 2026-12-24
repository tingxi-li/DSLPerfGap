"""Check a clock pair using a short sustained matrix multiplication."""
import json
import os
import time
import torch
import pynvml as nv

from experiments.pilot.common import telemetry

if __name__ == "__main__":
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    a, b = [torch.randn(8192, 8192, device="cuda", dtype=torch.float16) for _ in range(2)]
    c = torch.empty_like(a)
    t0 = time.monotonic()
    samples = []
    for i in range(1, 13):
        while time.monotonic() < i + t0:
            for _ in range(32):
                torch.mm(a, b, out=c)
            torch.cuda.synchronize()
        sample = dict(second=i, throttle=nv.nvmlDeviceGetCurrentClocksThrottleReasons(device),
                      util=nv.nvmlDeviceGetUtilizationRates(device).gpu, **telemetry())
        samples.append(sample)
        print(json.dumps(sample), flush=True)
    assert all(not s["other"] and s["sm"] == int(os.environ["SM_MHZ"]) and
               s["mem"] == int(os.environ["MEM_MHZ"]) for s in samples)
