"""Exercise the cached A100 grid limit, a non-aligned tail and the paper shape."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from ViperBench.embedding import tilelang_impl as impl


@torch.inference_mode()
def check():
    torch.manual_seed(123)
    rows = []
    cfg = dict(block_N=2, block_D=256, threads=128)
    with patch.dict(impl._TUNED, cfg, clear=True):
        for n, v, d, dtype in [(2048, 8192, 256, torch.int32),
                               (131070, 257, 257, torch.int64),
                               (131071, 257, 257, torch.int64),
                               (131072, 131072, 1024, torch.int32)]:
            w = torch.randn(v, d, device="cuda", dtype=torch.float16)
            offset = 0 if d == 1024 else 42
            ids = torch.randint(offset, offset + v, (n,), device="cuda", dtype=dtype)
            if offset:
                ids[0], ids[-1] = offset - 1, offset + v
            ref = w[(ids - offset).clamp(0, v-1)]
            ref[(ids < offset) | (ids >= offset + v)] = 0
            out = torch.full_like(ref, torch.nan)
            result = impl.embedding(ids, w, offset, offset + v, out)
            assert result is out and torch.equal(result, ref)
            rows.append(dict(tokens=n, vocab=v, width=d, ids=str(dtype), cfg=cfg,
                             row_tiles=(n+1)//2, exact=True, offset=offset))
    return rows


if __name__ == "__main__":
    import sys
    results = check()
    print(results)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
