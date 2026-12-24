"""Optional CPU integration test for PagedAttention layout and model hooks, using native SDPA."""
from functools import partial

import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama as llama

from .assets import model_path
from .decode import LAYER, PAGE, Pages, forward, reference


def native_test(native, model, query, key_cache, value_cache, key_cache_paged, value_cache_paged, output_source,
                output_target, **kw):
    n = key_cache.shape[0]*PAGE
    assert kw["max_seqlen_q"] == query.size(0)
    assert kw["cu_seqlens_q"].tolist() == [0, query.size(0)]
    assert kw["seqused_k"].tolist() == [n]
    k, v = key_cache, value_cache
    if output_source is not None:
        k = key_cache_paged.permute(0, 3, 1, 2, 4).reshape(n, 4, 64)
        v = value_cache_paged.permute(0, 3, 1, 2).reshape(n, 4, 64)

    def prepare(x):
        return x.reshape(n, 4, 64).transpose(0, 1)[None].contiguous()

    q = query.transpose(0, 1)[None].contiguous()
    mask = torch.ones(query.size(0), n, dtype=torch.bool).tril_(n-query.size(0))
    y, _ = native(model.model.layers[0].self_attn, q, prepare(k), prepare(v),
              mask[None, None] if len(query) > 1 else None, scaling=.125)
    return y.squeeze(0)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(6)
        torch.manual_seed(7822)
        model = AutoModelForCausalLM.from_pretrained(model_path('tiny'), attn_implementation="sdpa",
                                                     torch_dtype=torch.float16, local_files_only=True).eval()
        native = llama.ALL_ATTENTION_FUNCTIONS["sdpa"]
        substitute = partial(native_test, native, model)
        ops = dict(source=substitute, target=substitute)
        n = 512
        for q in (1, 128):
            x = torch.randint(0, 32000, (1, n))
            pos = torch.arange(n-q, n)
            mask = (torch.arange(n)[None] <= pos[:, None])[None, None]
            _, ref, cache = reference(model, x, q)
            pages = Pages(n, q, "cpu")
            pages.load(cache)
            pages.validate(LAYER)
            for arm in ("source", "one", "target"):
                pages.poison(range(22))
                y = forward(model, x[:, -q:], pos, mask, pages, ops, arm)
                assert torch.equal(y, ref)
                print(q, arm, "exact", flush=True)
