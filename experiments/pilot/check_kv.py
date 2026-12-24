"""CPU check of the shared-storage views and native SDPA control."""
from functools import partial

import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama as llama

from .assets import model_path
from .check_cached_model import native_test
from .decode import reference
from .kv import Cache, documents, LAYOUTS, forward, validate


@torch.inference_mode()
def test():
    torch.set_num_threads(6)
    torch.manual_seed(8428)
    docs = documents(0, True)
    model = AutoModelForCausalLM.from_pretrained(model_path("tiny"), attn_implementation="sdpa",
                                                torch_dtype=torch.float16, local_files_only=True).eval()
    mocked = partial(native_test, llama.ALL_ATTENTION_FUNCTIONS["sdpa"], model)
    ops = dict(source=mocked, target=mocked)
    n = 512
    x = torch.tensor([docs[0][1][:n]])
    for q in (1, 2, 128):
        pos = torch.arange(n-q, n)
        mask = (torch.arange(n)[None] <= pos[:, None])[None, None]
        saved, ref, native = reference(model, x, q)
        cache = Cache(n, q, "cpu")
        cache.load(native)
        validate(cache, saved)
        for arm in (*LAYOUTS, "sdpa", "aa"):
            cache.clear_suffix()
            y = forward(model, x[:, -q:], pos, mask, cache, ops, arm)
            assert torch.equal(y, ref), (arm, q)
            print(arm, q, "exact", flush=True)


if __name__ == "__main__":
    test()
