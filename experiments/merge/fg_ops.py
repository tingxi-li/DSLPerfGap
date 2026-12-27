"""One block's calls and independent oracles for historical FlagGems changes.

All input generation, sorting of test values, reference paths and comparisons
are outside timers. The returned callable runs one upstream Python API. For
in-place APIs it also exposes all caller-visible writes to the checker.
"""
from functools import partial
import math
from types import SimpleNamespace

import torch

from .fg_design import RED, SORT

D = "cuda"
F = torch.float32
H = torch.float16
B = torch.bfloat16
I = torch.int32
U = torch.uint8
E = torch.float8_e4m3fn
TYPES = {"f16": H, "f32": F, "bf16": B, "i32": I, "bool": torch.bool}


def rand(*shape, dtype=F):
    return torch.rand(*shape, device=D, dtype=dtype)


def normal(*shape, dtype=F):
    return torch.randn(*shape, device=D, dtype=dtype)


def perm(n, dtype=torch.int64):
    return torch.randperm(n, device=D, dtype=dtype)


def ids(n, dtype=torch.int64):
    return torch.arange(n, device=D, dtype=dtype)


def buf(*shape, dtype=F):
    # Poison floats and non-floating outputs in case writes are skipped.
    return torch.full(shape, -99 if dtype != U else 213, device=D, dtype=dtype)


def irand(top, *shape, dtype=torch.int64):
    return torch.randint(top, shape, device=D, dtype=dtype)


def unique(shape, dim, dtype):
    """Random permutation with independent circular shifts in value space."""
    w = shape[dim]
    base = [1]*len(shape)
    base[dim] = w
    offsets = list(shape)
    offsets[dim] = 1
    y = (perm(w, I).view(base) + irand(w, *offsets, dtype=I)) % w
    return (y - w//2).to(dtype)


def write_op(fn, outputs, *args):
    def run():
        fn(*args)
        return outputs
    return run


def reduction(pr, a, mod):
    dim = a.axes[0]
    dt = TYPES[a.dtype]
    if pr in (952, 1174):
        x = unique(a.shape, dim, dt)
        fn = "argmax" if pr == 952 else "argmin"
        return partial(getattr(mod, fn), x, dim), partial(getattr(torch, fn), x, dim)
    if pr in (4130, 12858, 12859):
        w = math.prod(a.shape[d] for d in a.axes)
        x = rand(*a.shape) < (0.69 / w)
        if pr == 12858:
            x = ~x
        x = x.to(dt)
        if pr == 4130:
            return partial(mod.any_dims, x, tuple(a.axes)), partial(torch.any, x, dim=tuple(a.axes))
        name = "all" if pr == 12858 else "any"
        return partial(getattr(mod, name+"_dim"), x, dim), partial(getattr(torch, name), x, dim)
    if pr == 4618:
        x = (irand(2, *a.shape, dtype=I) * 2 - 1).to(dt)
        return partial(mod.prod_dim, x, dim), partial(torch.prod, x, dim)
    x = normal(*a.shape, dtype=dt)
    if pr == 2084:
        return partial(mod.mean_dim, x, (dim,)), partial(torch.mean, x, dim)
    if pr == 4304:
        return partial(mod.std, x, dim, correction=1), partial(torch.std, x, dim, correction=1)
    if pr == 4511:
        out = buf(*a.shape, dtype=dt)
        return partial(mod.log_softmax_out, x, dim, out=out), partial(torch.log_softmax, x, dim)
    assert pr == 2985
    return partial(mod.softmax, x, dim), partial(torch.softmax, x, dim)


def sorting(pr, a, mod):
    x = unique(a.shape, a.dim, TYPES[a.dtype])
    if pr == 1571:
        q = {"min": 0., "max": 1., "median": 0.5}[a.mode]
        return partial(mod.quantile, x, q, a.dim), partial(torch.quantile, x, q, a.dim)
    if pr == 5067:
        if a.mode != "finite":
            x.masked_fill_(rand(*a.shape) < (0.1 if a.mode == "nan10" else 0.5), float("nan"))
            x.select(a.dim, 0).fill_(float(max(a.shape)+1))
        return partial(mod.nanmedian_dim, x, a.dim), partial(torch.nanmedian, x, a.dim)
    name = "sort" if pr == 2087 else "argsort"
    args = dict(dim=a.dim, descending=a.mode == "desc")
    return partial(getattr(mod, name), x, **args), partial(getattr(torch, name), x, **args)


def indexing(pr, a, mod):
    if pr in (1046, 5496):
        dim = int(a.pattern == "minor")
        x = normal(*((a.w, a.rows) if dim else (a.rows, a.w)), dtype=H)
        index = perm(a.rows)[:a.t]
        if a.pattern == "hot":
            index = irand(32, a.t)
        elif a.pattern == "one":
            index = ids(a.t)*0 + 7
        elif a.pattern == "sorted":
            index = index.sort().values
        elif a.pattern == "reverse":
            index = ids(a.t).flip(0)
        elif a.pattern == "stride":
            index = 2*ids(a.t)
        if pr == 1046:
            return partial(mod.index_select, x, dim, index), partial(torch.index_select, x, dim, index)
        src = normal(*((a.w, a.t) if dim else (a.t, a.w)), dtype=H)
        return partial(mod.index_copy, x, dim, index, src), partial(torch.index_copy, x, dim, index, src)
    if pr == 4579:
        idx = irand(2 if a.style == "repeat" else a.k, a.t)
        shape, inds = (a.k, a.w), [idx]
        if a.style == "slice":
            shape, inds = (a.b, a.k, a.w), [None, idx]
        if a.style in ("repeat", "pair"):
            idx2 = irand(2 if a.style == "repeat" else a.k, a.t)
            shape, inds = (a.b, a.k, a.k, a.w), [None, idx, idx2]
        x = normal(*shape, dtype=H)
        sl = tuple(i if i is not None else slice(None) for i in inds)
        return partial(mod.index, x, inds), lambda: x[sl]
    if pr == 12861:
        x = irand({"hot": 16, "one": 1}.get(a.pattern, a.bins), a.t)
        w = irand(8, a.t, dtype=I).float()/8 if a.pattern == "weighted" else None
        return partial(mod.bincount, x, w, a.bins), partial(torch.bincount, x, w, a.bins)
    if pr == 4113:
        block = 64
        local = irand(a.pages*block, a.t, a.k, dtype=I)
        local.masked_fill_(rand(a.t, a.k) < .1, -1)
        req = ids(a.t, I) * a.b // a.t
        table = perm(a.b*a.pages, I).view(a.b, -1)
        valid = (ids(a.t, I) % 7 != 0).int() if a.mask else None

        def gold():
            ok = local >= 0
            page = table[req[:, None], local.clamp_min(0) // block]
            counts = ok.sum(1, dtype=I)
            if valid is not None:
                counts = counts * valid
            return torch.where(ok, page*block + local % block, -1), counts
        return partial(mod.compute_global_topk_indices_and_lens, local, req, table, block, valid), gold
    assert pr == 3686
    nb = math.ceil(a.s / a.page)
    p = nb*a.b
    k = normal(p, a.page, 512).to(E).view(U)
    scale = rand(p, a.page, 4)
    cache = torch.cat((k.flatten(1), scale.view(U).flatten(1)), 1).view(p, a.page, 528)
    table = perm(p, I).view(a.b, nb)
    cu = ids(a.b+1, I)*a.s
    dst = buf(a.b*a.s, 512, dtype=U), buf(a.b*a.s, 16, dtype=U)

    def ref():
        return tuple(x[table].view(a.b, -1, x.size(-1))[:, :a.s].reshape(a.b*a.s, -1)
                     for x in (k, scale.view(U)))
    return write_op(mod.cp_gather_indexer_k_quant_cache, dst, cache, *dst, table, cu), ref


def quant(pr, a, mod):
    if pr == 6432:
        dt = TYPES[a.dtype]
        # Binary fractions isolate integer packing and avoid arbitrary drift
        # from rounding a dequantized weight to A's dtype before the dot.
        x = normal(a.m, a.k, dtype=dt) / 8
        packed = irand(256, a.n, a.k//2, dtype=U)
        s = (irand(8, a.k//a.g, a.n, dtype=I)+1).to(dt)/64
        z = irand(16, a.k//a.g, a.n, dtype=I).to(dt)

        def gold():
            mat = torch.stack([packed & 15, packed >> 4], -1).flatten(1).T
            weight = ((mat.float().view(-1, a.g, a.n) - z[:, None].float()) * s[:, None].float())
            return (x.float() @ weight.reshape(a.k, a.n)).to(dt)
        return partial(mod._weight_int4pack_mm_with_scales_and_zeros, x, packed, a.g, s, z), gold
    if pr == 4319:
        x = normal(a.t, a.w, dtype=B)

        def gold():
            view = x.float().view(a.t, -1, a.g)
            s = view.abs().amax(-1).clamp_min(1e-10) / 448
            return (view/s.unsqueeze(-1)).clamp(-448, 448).to(E).view_as(x), s
        return partial(mod.per_token_group_quant_fp8, x, a.g, dtype=E,
                       column_major_scales=bool(a.col)), gold
    if pr == 3688:
        p = 2*math.ceil(a.t/a.page)
        slots = perm(p*a.page)[:a.t]
        if a.mask:
            slots[::7] = -1
        x = normal(a.t, 512, dtype=B)
        cache = torch.zeros((p, a.page, 528), device=D, dtype=U)

        def gold():
            v = x.float().view(a.t, 4, 128)
            s = v.abs().amax(-1).clamp_min(.0001)/448
            if a.fmt == "ue8m0":
                s = s.log2().ceil().exp2()
            vec = (v/s.unsqueeze(-1)).to(E).view(U).view(a.t, -1)
            dst = torch.zeros_like(cache).flatten(1)
            good = slots >= 0
            idx = slots[good]
            for src, tgt in ((vec, dst[:, :a.page*512]), (s.view(U), dst[:, a.page*512:])):
                tgt.view(p, a.page, -1)[idx//a.page, idx%a.page] = src[good]
            return dst.view_as(cache)
        return write_op(mod.indexer_k_quant_and_cache, cache, x, cache, slots, 128, a.fmt), gold
    assert pr == 4267
    nb = math.ceil(a.s/a.page)
    p = a.b*nb
    k = normal(p, a.page, 448).to(E)
    rope = normal(p, a.page, 64, dtype=B)
    scale = (irand(8, p, a.page, 8, dtype=U)+123)
    data = torch.cat([k.view(U), rope.view(U)], -1)
    cache = torch.cat([data.flatten(1), scale.flatten(1)], -1)
    seq = torch.full((a.b,), a.s, device=D, dtype=I)
    gather = torch.full_like(seq, a.gather) if a.gather else None
    table = perm(p, I).view(a.b, nb)
    out = buf(a.b, a.gather or a.s, 512, dtype=B)

    def gold():
        v = k.float().view(p, a.page, 7, 64) * (scale[..., :7].float()-127).exp2().unsqueeze(-1)
        full = torch.cat((v.flatten(2).to(B), rope), -1)[table].view(a.b, -1, 512)
        return full[:, a.s-out.shape[1]:a.s]
    return write_op(mod.dequantize_and_gather_k_cache, out, out, cache, seq,
                    gather, table, a.page), gold


def attention(pr, a, mod, side):
    if pr == 2179:
        q, k = [normal(1, a.b, 4, 128, dtype=B) for _ in range(2)]
        v = normal(1, a.b, 8, 128, dtype=B)
        g, beta = -rand(1, a.b, 8), rand(1, a.b, 8)
        scale = 128**-.5
        initial = normal(a.b, 8, 128, 128) * .125
        state = initial.clone()

        def gold():
            def unit(x):
                x = x[0].float().repeat_interleave(2, dim=1)
                return x * (x.square().sum(-1, keepdim=True)+1e-6).rsqrt()
            key = unit(k).unsqueeze(-1)
            h = initial * g[0, :, :, None, None].exp()
            delta = v[0].float() - (h*key).sum(-2)
            h = h + key * (delta * beta[0, :, :, None]).unsqueeze(-2)
            y = (h * (unit(q)*scale).unsqueeze(-1)).sum(-2)
            return y.to(B).unsqueeze(0), h
        return partial(mod.fused_recurrent_gated_delta_rule_fwd, q, k, v, g, beta, scale, state,
                       cu_seqlens=ids(a.b+1, I), ssm_state_indices=ids(a.b, I),
                       use_qk_l2norm_in_kernel=True), gold
    lengths = [1 if a.mixed and i+1 < a.b else a.q for i in range(a.b)]
    cu = torch.tensor([0]+lengths, dtype=I, device=D).cumsum(0, dtype=I)
    kv = torch.full((a.b,), a.kv, device=D, dtype=I)
    page = 16
    nb = math.ceil(a.kv/page)
    table = perm(a.b*nb, I).view(a.b, nb)
    q = normal(sum(lengths), 16, 128, dtype=H) * .5
    k, v = [normal(a.b*nb, page+a.pitch, 8, 128, dtype=H)[:, :page]
            for _ in range(2)]

    def gold():
        y = []
        for i, query in enumerate(q.split(lengths)):
            key, value = [x[table[i]].reshape(-1, 8, 128)[:a.kv].repeat_interleave(2, dim=1)
                          for x in (k, v)]
            score = (query.float().transpose(0, 1) @ key.float().permute(1, 2, 0)) * (128**-.5)
            mask = ids(a.kv)[None, :] > ids(lengths[i])[:, None] + (a.kv-lengths[i])
            prob = score.masked_fill(mask, float("-inf")).softmax(-1)
            y.append((prob @ value.float().transpose(0, 1)).transpose(0, 1).to(H))
        return torch.cat(y)
    fn = mod.flash_attn_varlen_opt_func if pr == 1972 and side == "after" else mod.flash_attn_varlen_func
    return partial(fn, q, k, v, a.q, cu, a.kv, seqused_k=kv, causal=True, block_table=table), gold


def make(pr, params, mod, side):
    a = SimpleNamespace(**params)
    if pr in RED:
        return reduction(pr, a, mod)
    if pr in SORT:
        return sorting(pr, a, mod)
    if pr in (1046, 5496, 4579, 12861, 4113, 3686):
        return indexing(pr, a, mod)
    if pr in (6432, 4319, 3688, 4267):
        return quant(pr, a, mod)
    if pr in (2179, 1972, 3564):
        return attention(pr, a, mod, side)
    if pr in (2308, 11370):
        dt = TYPES[a.dtype]
        x = normal(a.m, a.w + a.pad, dtype=dt)[:, :a.w]
        w = normal(a.w, dtype=dt)
        def gold():
            y = x.float()
            return (w.float() * y * (y.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).to(dt)
        return partial(mod.rms_norm, x, [a.w], w), gold
    if pr == 1175:
        x, y = normal(*a.a), normal(*a.b)
        return partial(mod.kron, x, y), partial(torch.kron, x, y)
    if pr == 1205:
        x, y = rand(a.w), rand(a.w)
        return partial(mod.vdot, x, y), partial(torch.vdot, x, y)
    if pr == 1485:
        out = buf(a.t, a.k), buf(a.t, a.k, dtype=I), buf(a.t, a.k, dtype=I)
        x = unique((a.t, a.e), 1, F) * (8./a.e)

        def gold():
            w, idx = x.softmax(-1).topk(a.k)
            loc = ids(a.t, I)[:, None]+ids(a.k, I)[None, :]*a.t
            if a.renorm:
                w = w/w.sum(-1, keepdim=True)
            return w, idx.int(), loc
        return write_op(mod.topk_softmax, out, *out, x, bool(a.renorm)), gold
    assert pr == 3079
    x = normal(a.t, a.mult, a.w, dtype=B)
    weight = normal(a.mult, a.mult*a.w) * (a.mult*a.w)**-.5
    scale, base = rand(1), normal(a.mult)
    out = buf(a.t, a.w, dtype=B)

    def gold():
        z = x.float().flatten(1)
        gate = (z @ weight.T) * (z.square().mean(1, keepdim=True) + 1e-6).rsqrt()
        gate = torch.sigmoid(gate * scale + base) + 1e-6
        return (gate.unsqueeze(-1)*x.float()).sum(1).to(B)
    return write_op(mod.hc_head_fused_kernel, out, x, weight, scale, base, out,
                    a.w, 1e-6, 1e-6, a.mult), gold
