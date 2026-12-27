"""One dense causal oracle for different historical attention layouts."""
from itertools import accumulate
import math
from types import SimpleNamespace

import torch

from .lineage_design import UNIFIED, DECODE, EXTEND


def indptr(lengths, device):
    return torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)


def dense(q, keys, values, lengths, chunks, width):
    """FP32 causal GQA with exact causal and local masks. Bound the score scratch."""
    h, d = q.shape[1:]
    k = keys[0].size(1)
    result = []
    for row, key, value, m, n in zip(q.split(chunks), keys, values, lengths, chunks, strict=True):
        assert 0 < n <= m == len(key) == len(value)
        key, value = [x.transpose(0, 1).float() for x in (key, value)]
        step = max(1, min(256, 16_777_216//(m*h)))
        for start in range(0, n, step):
            stop = min(start+step, n)
            left = max(0, m-n+start+1-width) if width else 0
            right = m-n+stop
            qq = row[start:stop].float().view(stop-start, k, h//k, d).permute(1, 2, 0, 3)
            scores = torch.bmm(qq.flatten(1, 2), key[:, left:right].transpose(1, 2))*d**-.5
            scores = scores.view(h, stop-start, right-left)
            pos = torch.arange(m-n+start, right, device=q.device)
            past = pos[:, None]-torch.arange(left, right, device=q.device)
            mask = past < 0
            if width:
                mask.logical_or_(past >= width)
            scores.masked_fill_(mask, float("-inf"))
            prob = torch.softmax(scores, -1).view(k, -1, right-left)
            y = torch.bmm(prob, value[:, left:right])
            result.append(y.view(h, stop-start, d).transpose(0, 1))
    return torch.cat(result, 0).to(q.dtype)


def quantize(x):
    s = x.float().abs().amax(-1).clamp_min_(1e-12)/127.
    t = torch.round(x.float()/s[..., None]).clamp_(-127, 127).to(torch.int8)
    return t, s


def vllm(pr, a, mod, q, out, key, val):
    b = len(a.n)
    width = 16
    pages = math.ceil(max(a.n)/width)
    table = torch.arange(b*pages, dtype=torch.int32, device=q.device).view(b, pages)
    k, v = key.view(-1, width, a.k, a.d), val.view(-1, width, a.k, a.d)
    extra = {}
    if a.quant:
        k, ks = quantize(k)
        v, vs = quantize(v)
        extra.update(k_scale_cache=ks, v_scale_cache=vs, kv_quant_mode=mod.KVQuantMode.INT8_PER_TOKEN_HEAD)
    if pr != 24390 and max(a.q) <= 8:
        nseg = 16
        def scratch(*dims):
            return torch.empty(len(q), a.h, nseg, *dims, device=q.device, dtype=torch.float32)
        extra.update(seq_threshold_3D=16, num_par_softmax_segments=nseg,
                     softmax_segm_output=scratch(a.d), softmax_segm_max=scratch(),
                     softmax_segm_expsum=scratch())
    one = torch.ones(1, device=q.device)
    params = dict(q=q, k=k, v=v, out=out, cu_seqlens_q=indptr(a.q, q.device),
                  max_seqlen_q=max(a.q), seqused_k=torch.tensor(a.n, dtype=torch.int32, device=q.device),
                  max_seqlen_k=max(a.n), softmax_scale=a.d**-.5, causal=True,
                  window_size=(a.window-1, 0), block_table=table,
                  softcap=0., q_descale=None, k_descale=one, v_descale=one, **extra)

    def gold():
        data = []
        for buf, name in [(k, "k_scale_cache"), (v, "v_scale_cache")]:
            x = buf.float()*extra[name][..., None] if a.quant else buf
            data.append([x.view(b, -1, a.k, a.d)[i, :m] for i, m in enumerate(a.n)])
        return dense(q, *data, a.n, a.q, a.window)

    return mod.unified_attention, params, gold


def sgl_decode(pr, a, mod, side, q, out, key, val):
    b = len(a.n)
    bptr = indptr(a.n, q.device)
    lengths = torch.tensor(a.n, device=q.device, dtype=torch.int32)
    params = dict(q=q, k_buffer=key, v_buffer=val, o=out, sm_scale=a.d**-.5)
    after = side == "after"

    def alloc(*sizes, dtype=torch.float32):
        return torch.empty(*sizes, device=q.device, dtype=dtype)

    if pr in (1138, 2394):
        table = torch.zeros(b, max(a.n), device=q.device, dtype=torch.int32)
        for i, n in enumerate(a.n):
            table[i, :n] = torch.arange(n, device=q.device, dtype=torch.int32)+bptr[i]
        params.update(req_to_token=table, b_req_idx=torch.arange(b, dtype=torch.int32, device=q.device),
                      b_start_loc=bptr[:-1], b_seq_len=lengths, max_len_in_batch=max(a.n))
        if pr == 1138:
            params.update(att_m=alloc(a.h, sum(a.n), dtype=mod.REDUCE_TORCH_TYPE),
                          total_num_tokens=sum(a.n))
        elif not after:
            params.update(attn_logits=alloc(a.h, sum(a.n), dtype=torch.float16))
    else:
        params.update(kv_indptr=bptr, kv_indices=torch.arange(sum(a.n), device=q.device, dtype=torch.int32))
    if (pr == 2394 and after) or (pr == 4553 and not after):
        params.update(attn_logits=alloc(b, a.h, a.splits, a.d+1), num_kv_splits=a.splits)
    if pr in (47410, 56818) or (pr == 4553 and after):
        mid, lse = alloc(b, a.h, a.splits, a.d), alloc(b, a.h, a.splits)
        splits = torch.full_like(lengths, a.splits)
        if pr == 4553:
            cores = torch.cuda.get_device_properties(q.device).multi_processor_count
            mod.schedule[(1,)](splits, lengths, b, a.h, a.k, a.splits, cores, MAX_BS=4096)
            params.update(attn_logits=[mid, lse])
        else:
            if a.fixed:
                splits = (lengths+255)//256
                assert max(a.n) <= a.splits*256
            if pr == 56818 or after:
                params["stop_at_request_splits"] = a.fixed
            params.update(attn_logits=mid, attn_lse=lse, k_scale=1., v_scale=1., enable_lean=False)
        params.update(num_kv_splits=splits, max_kv_splits=a.splits)

    def gold():
        return dense(q, key.split(a.n), val.split(a.n), a.n, a.q, a.window)

    return mod.decode_attention_fwd, params, gold


def sgl_extend(pr, a, mod, side, q, out, key, val):
    prefix = [m-t for m, t in zip(a.n, a.q, strict=True)]
    k, v = key.split(a.n), val.split(a.n)

    def partition(x):
        # Supply a real pointer even if every prefix is empty.
        packed = torch.cat([u[:-t] for u, t in zip(x, a.q, strict=True)])
        return (packed if len(packed) else torch.zeros_like(x[0][:1]),
                torch.cat([u[-t:] for u, t in zip(x, a.q, strict=True)]))

    kb, ke = partition(k)
    vb, ve = partition(v)
    ids = torch.arange(max(1, sum(prefix)), device=q.device, dtype=torch.int32)
    params = dict(q_extend=q, k_extend=ke, v_extend=ve, o_extend=out, k_buffer=kb,
                  v_buffer=vb, qo_indptr=indptr(a.q, q.device), kv_indptr=indptr(prefix, q.device),
                  kv_indices=ids, custom_mask=None, mask_indptr=None,
                  max_len_extend=max(a.q), sm_scale=a.d**-.5)
    if a.mask:
        masks = [torch.ones(t, m, device=q.device, dtype=torch.bool).tril_(m-t).flatten()
                 for t, m in zip(a.q, a.n, strict=True)]
        params.update(custom_mask=torch.cat(masks), mask_indptr=indptr(list(map(len, masks)), q.device))
    if pr != 3731:
        params.update(is_causal=True, sliding_window_size=a.window-1)
    if pr == 32109:
        params.update(k_scale=1., v_scale=1.)
    return mod.extend_attention_fwd, params, lambda: dense(q, k, v, a.n, a.q, a.window)


def make(pr, params, mod, side, device="cuda", audit=None):
    a = SimpleNamespace(**params)
    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    q = torch.randn(sum(a.q), a.h, a.d, dtype=dtype, device=device)
    out = torch.full_like(q, float("nan"))
    rows = (len(a.n)*math.ceil(max(a.n)/16)*16 if pr in UNIFIED else sum(a.n))
    k, v = [torch.randn(rows, a.k, a.d, dtype=dtype, device=device) for _ in range(2)]
    if pr in UNIFIED:
        fn, args, gold = vllm(pr, a, mod, q, out, k, v)
    elif pr in DECODE:
        fn, args, gold = sgl_decode(pr, a, mod, side, q, out, k, v)
    else:
        assert pr in EXTEND
        fn, args, gold = sgl_extend(pr, a, mod, side, q, out, k, v)
    if audit is not None:
        audit.update(args)

    def invoke():
        fn(**args)
        return out

    return invoke, gold
