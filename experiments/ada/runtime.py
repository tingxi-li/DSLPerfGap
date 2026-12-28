"""Read-only settings and NVML checks for the 675 MHz RTX 6000 Ada run."""
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic, sleep

NAME = "NVIDIA RTX 6000 Ada Generation"
ARCH = (8, 9)
SMS = 142
THREADS = 1536
SM_MHZ = 675
MEM_MHZ = 9501  # observed under CUDA load, not a requested memory lock
LIMIT_C = 90
SLOWDOWN = 0x4 | 0x8 | 0x20 | 0x40 | 0x80


def validate(sample, *, active=False):
    if (sample["sm"], sample["gr"]) != (SM_MHZ, SM_MHZ):
        raise RuntimeError(f"Unexpected graphics or SM clock {sample}")
    if active and sample["mem"] != MEM_MHZ:
        raise RuntimeError(f"Unexpected memory clock during work {sample}")
    if sample["other"] or sample["temp"] >= LIMIT_C or sample["flags"] & SLOWDOWN:
        raise RuntimeError(f"Unsafe or contended GPU {sample}")


def snapshot(device, other):
    import pynvml as nv
    clock = nv.nvmlDeviceGetClockInfo
    return dict(sm=clock(device, nv.NVML_CLOCK_SM),
                gr=clock(device, nv.NVML_CLOCK_GRAPHICS),
                mem=clock(device, nv.NVML_CLOCK_MEM),
                watts=round(nv.nvmlDeviceGetPowerUsage(device) / 1000, 2),
                temp=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                other=other, util=nv.nvmlDeviceGetUtilizationRates(device).gpu,
                flags=nv.nvmlDeviceGetCurrentClocksEventReasons(device))


@lru_cache(maxsize=1)
def handle():
    import pynvml as nv
    uuid = os.environ["ADA_UUID"]
    if not uuid.startswith("GPU-") or os.environ["CUDA_VISIBLE_DEVICES"] != uuid:
        raise RuntimeError("Select exactly one physical GPU by full UUID through the Ada guard")
    device = nv.nvmlDeviceGetHandleByUUID(uuid)
    if nv.nvmlDeviceGetUUID(device) != uuid or nv.nvmlDeviceGetName(device) != NAME:
        raise RuntimeError("Wrong NVML device")
    return device


def telemetry():
    import pynvml as nv
    d = handle()
    others = sum(p.pid != os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(d))
    sample = snapshot(d, others)
    validate(sample)
    return sample


def sources():
    here = Path(__file__).resolve().parent
    return {name: sha256((here / name).read_bytes()).hexdigest()
            for name in ("runtime.py", "guard.py")}


def initialize(torch):
    import pynvml as nv
    if not __debug__:
        raise RuntimeError("Enable assertions")
    uuid = os.environ["ADA_UUID"]
    p = torch.cuda.get_device_properties(0)
    if (torch.cuda.device_count(), torch.cuda.current_device(), "GPU-" + str(p.uuid),
        p.name, (p.major, p.minor), p.multi_processor_count, p.max_threads_per_multi_processor
        ) != (1, 0, uuid, NAME, ARCH, SMS, THREADS):
        raise RuntimeError(f"CUDA device does not match NVML board {uuid} or Ada specification {p}")
    if (os.environ["SM_MHZ"], os.environ["MEM_MHZ"], os.environ["TORCH_CUDA_ARCH_LIST"]
        ) != (str(SM_MHZ), str(MEM_MHZ), "8.9"):
        raise RuntimeError("Wrong measurement profile")
    # Give the P-state transition time to settle outside warmups and timed events.
    deadline = monotonic() + 5
    while True:
        torch.cuda._sleep(2_000_000)
        torch.cuda.synchronize()
        reading = telemetry()
        if reading["mem"] == MEM_MHZ:
            break
        if monotonic() >= deadline:
            validate(reading, active=True)
        sleep(.01)
    return dict(uuid=uuid, index=nv.nvmlDeviceGetIndex(handle()), pid=os.getpid(),
                arch="sm_89", sms=SMS, threads_per_sm=THREADS, total_bytes=p.total_memory,
                l2_bytes=p.L2_cache_size, optin_shared_bytes=p.shared_memory_per_block_optin,
                sm_target=SM_MHZ, observed_mem_target=MEM_MHZ,
                monitor=os.environ["ADA_MONITOR"], sources=sources())


def mirror(path):
    """One exclusive gzip in the original layout and a hard link by physical GPU."""
    path = Path(path).resolve()
    base = Path(os.environ["ADA_ROOT"]).resolve()
    dest = base / "by-device" / os.environ["ADA_UUID"] / path.relative_to(base)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.link(path, dest)
