"""CPU-only forkserver preload. No tensor ops, CUDA calls, model or PR imports."""
import os
from pathlib import Path

import numpy
import torch


def clean():
    assert not torch.cuda.is_initialized() and not torch.cuda._is_in_bad_fork()
    assert len(list(Path("/proc/self/task").iterdir()))==1
    for fd in Path("/proc/self/fd").iterdir():
        try:
            name=os.readlink(fd)
        except FileNotFoundError:
            continue
        assert not name.startswith("/dev/nvidia"), name


SERVER=os.getpid()
clean()
