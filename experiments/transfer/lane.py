"""L. Keep the historical kernel paths separate from runtime width controls."""
import ast
import re

from .emit import body, edit, enter, fun, join, part, row_loop
from .upstream import source


def ferrum():
    a, b = (source("ferrum", s) for s in ("old", "new"))
    assert "SOFTMAX_WARP_MAX_LEN: usize = 1024" in b and "SOFTMAX_ROWS_BLOCK: u32 = 256" in b
    old = fun(a, 'extern "C" __global__ void softmax_kernel(')
    old = edit(enter(old), ("m = fmaxf(m, x[(size_t)d * inner]);", "{ HIT; m = fmaxf(m, x[(size_t)d * inner]); }"))
    util = part(b, "#define FULL_MASK", "// Block-wide max")
    warp = fun(b, 'extern "C" __global__ void softmax_rows_warp_kernel(')
    warp = edit(enter(warp), ("m = fmaxf(m, x[j]);", "{ HIT; m = fmaxf(m, x[j]); }"))
    helper = edit(util[util.index("__device__"):], ("(float v)", "(float v, int width)", 2),
                  ("int o = 16", "int o = width / 2", 2))
    task = edit(body(warp, "const float* x"),
                ("j < len; j += 32", "lane < width && j < len; j += width", 4),
                ("warp_max(m)", "warp_max(m,width)"), ("warp_sum(s)", "warp_sum(s,width)"))
    ctrl = helper + row_loop("const float* __restrict__ in, float* __restrict__ out, "
                             "unsigned len, unsigned log_out", task)
    return join(old, util+warp, ctrl, """
    float *x=(float*)v[0], *y=(float*)v[1];
    if(arm==0) parent::softmax_kernel<<<m/256,256,0,stream>>>(x,y,m,n,1,0);
    else if(arm<3) landing::softmax_rows_warp_kernel<<<m/8,256,0,stream>>>(x,y,m,n,0);
    else adapted::assign<<<512,256,0,stream>>>(x,y,n,0,m,slot,width);
""")


def luminal():
    def instantiate(side):
        src = source("luminal",side)
        start = 'r#"extern "C" __global__' if side=="old" else 'r#"template <typename T>'
        templ = part(src[src.index("pub(crate) fn reduce("):], start, '"#')[3:]
        # Emit the Rust template for dynamic upstream dimensions m and n,
        # right-major strides [n,1] with zero base offset and axis=1.
        coords = ("    unsigned long long rem = inner;\n    rem = outer;\n"
                  "    long long c0 = (long long)(rem % params[0]); rem /= params[0];\n")
        assert '"acc + v"' in source("luminal", side, 1)
        if side=="new":
            assert "None => Some(32)" in src and "REDUCE_BLOCK: usize = 256" in src
            coords=coords.replace("    ", "        ")
        return templ.format(ta="float",to="float",n="params[0]",axis=1,inner="1",lanes=32,
                            extent="params[1]",coords=coords,idx="c0 * params[1] + c1",
                            chain="",init="0",fold="acc + v").replace("long long c1 =", "HIT; long long c1 =")
    old = enter(instantiate("old"))
    new = edit(instantiate("new"), ("const unsigned long long n =", "ENTER; const unsigned long long n ="))
    util = new[:new.index('extern "C"')]
    task = edit(body(new,"float acc ="),
                ("r < params[1]; r += 32", "lane < width && r < params[1]; r += width"),
                ("int mask = 32 / 2", "int mask = width / 2"))
    ctrl = util + row_loop("const float* a, float* out, const long long* params",
                           "        unsigned long long i=row, n=params[0];\n        " + task)
    return join(old, new, ctrl, """
    float *x=(float*)v[0], *y=(float*)v[1];
    auto* param=(long long*)v[2];
    if(arm==0) parent::k<<<m/256,256,0,stream>>>(x,y,param);
    else if(arm<3) landing::k<<<m/8,256,0,stream>>>(x,y,param);
    else adapted::assign<<<512,256,0,stream>>>(x,y,param,m,slot,width);
""")


def locus():
    a, b = (source("locus", s) for s in ("old", "new"))
    assert "constexpr std::uint32_t kWarpRows = 4;" in b
    old = edit(enter(fun(a, "__global__ void matvec_q8_0_kernel(")),
               ("const std::uint8_t* blk =", "HIT; const std::uint8_t* blk ="))
    util = fun(b, "__device__ float warp_sum(")
    warp = edit(enter(fun(b, "__global__ void matvec_q8_0_warp_kernel(")),
                ("if (lane < nb) {", "if (lane < nb) { HIT;"))
    new = "constexpr std::uint32_t kWarpRows = 4;\n" + util + "\n" + warp
    helper = edit(util, ("float v)", "float v, int width)"), ("off = 16", "off = width / 2"))
    task = edit(body(warp, "const std::uint32_t nblk"),
                ("b0 += 32", "b0 += width"), ("min(32u,", "min(width,"),
                ("i < nb * 17; i += 32", "lane < width && i < nb * 17; i += width"),
                ("warp_sum(acc)", "warp_sum(acc, width)"))
    ctrl = helper + "\n" + row_loop("const std::uint8_t* w, const float* x, float* out, unsigned cols",
                                    "        unsigned r = row;\n        " + task, """
    __shared__ std::uint16_t sw[256 * 17];
    std::uint16_t* mine = sw+(threadIdx.x/slot)*slot*17;
""")
    return join(old, new, ctrl, """
    auto *w=(std::uint8_t*)v[0];
    float *x=(float*)v[1], *y=(float*)v[2];
    if(arm==0) parent::matvec_q8_0_kernel<<<m/256,256,0,stream>>>(w,x,y,m,n);
    else if(arm<3) landing::matvec_q8_0_warp_kernel<<<m/4,128,0,stream>>>(w,x,y,m,n);
    else adapted::assign<<<512,256,0,stream>>>(w,x,y,n,m,slot,width);
""")


def scx():
    host = source("scx", "new", 1)
    assert "TIER_THREAD_MAX_MEAN_NNZ: usize = 8" in host and "TIER_BLOCK_MIN_MEAN_NNZ: usize = 512" in host

    def scalar(src):
        return edit(enter(fun(src, 'extern "C" __global__ void normalize_kernel(')),
                    ("sum += data[i];", "HIT; sum += data[i];"))

    b = source("scx", "new")
    util = fun(b, "__device__ __forceinline__ float warp_reduce_sum(")
    warp = edit(fun(b, "__device__ __forceinline__ void normalize_warp_row("),
                ("partial += data[i];", "HIT; partial += data[i];"))
    entry = enter(fun(b, 'extern "C" __global__ void normalize_warp_kernel('))
    new = "\n".join((scalar(b), util, warp, entry))
    helper = edit(util, ("float v)", "float v, int width)"),
                  ("warpSize / 2", "width / 2"), ("v, offset)", "v, offset, width)"))
    task = edit(body(warp, "long long start ="),
                ("[warp_global", "[row", 2),
                ("i < end; i += warpSize", "lane < width && i < end; i += width", 2),
                ("warp_reduce_sum(partial)", "warp_reduce_sum(partial,width)"),
                ("sum, 0)", "sum, 0, width)"),
                ("if (sum == 0.0f) return;", "if (sum == 0.0f) continue;"),
                ("do_log1p ? log1pf(v) : v", "v"))
    ctrl = helper+"\n"+row_loop("const long long* __restrict__ indptr, float* __restrict__ data, float target_sum", task)
    return join(scalar(source("scx","old")), new, ctrl, """
    auto *indptr=(long long*)v[0];
    float *y=(float*)v[1];
    if(arm==0) parent::normalize_kernel<<<m/256,256,0,stream>>>(indptr,y,m,1e4f);
    else if(arm==1 && n<=8) landing::normalize_kernel<<<m/256,256,0,stream>>>(indptr,y,m,1e4f);
    else if(arm<3) landing::normalize_warp_kernel<<<m/8,256,0,stream>>>(indptr,y,m,1e4f);
    else adapted::assign<<<512,256,0,stream>>>(indptr,y,1e4f,m,slot,width);
""")


def ggml():
    def paths(side):
        src = source("ggml",side)
        config = source("ggml",side,1)
        assert "CUDA_POOL2D_BLOCK_SIZE 256" in config
        main = part(src, "template <typename Ti, typename To>", "static void pool2d_nchw_kernel_f32_f32_cuda")
        main = edit(main, ("int idx = threadIdx", "ENTER; int idx = threadIdx"),
                    ("j += 1) {", "j += 1) { HIT;"))
        if side=="new":
            assert "CUDA_POOL2D_WARP_KERNEL_MIN_WINDOW 32" in config
            main = edit(main, ("const int warp_id =", "ENTER; const int warp_id ="),
                        ("t += WARP_SIZE) {", "t += WARP_SIZE) { HIT;"))
        return main

    new = paths("new")
    warp = new[new.index("void pool2d_nchw_kernel_warp("):]
    task = edit(body(warp, "const int I_HW"),
                ("t < win_elems; t += WARP_SIZE", "lane < width && t < win_elems; t += width"),
                ("WARP_SIZE/2", "width/2"), ("offset, WARP_SIZE)", "offset, width)"),
                ("#pragma unroll\n", ""))
    sig = part(warp,"const int ih","const int parallel_elements,") + warp[warp.index("const Ti *"):warp.index("op) {")+2]
    ctrl = ("template <typename Ti, typename To>\n" +
            row_loop(sig, "        int warp_id = row;\n        " + task))
    args = "(1,n,1,1,1,n,1,n,0,0,m,x,y,GGML_OP_POOL_MAX);"
    return join(paths("old"), new, ctrl, f"""
    float *x=(float*)v[0], *y=(float*)v[1];
    if(arm==0) parent::pool2d_nchw_kernel<<<m/256,256,0,stream>>>{args}
    else if(arm==1 && n<32) landing::pool2d_nchw_kernel<<<m/256,256,0,stream>>>{args}
    else if(arm<3) landing::pool2d_nchw_kernel_warp<<<m/8,256,0,stream>>>{args}
    else adapted::assign<<<512,256,0,stream>>>(1,n,1,1,1,n,1,n,0,0,x,y,GGML_OP_POOL_MAX,m,slot,width);
""", "\nconstexpr int WARP_SIZE=32;\nenum ggml_op_pool { GGML_OP_POOL_MAX, GGML_OP_POOL_AVG };\n")


def goai():
    def code(side):
        src = part(source("goai",side), "if (!gMoeGate && compile_kernel(", '"moe_gate.cu"')
        lit = re.findall(r'^\s*("(?:[^"\\]|\\.)*")', src, re.MULTILINE)
        s = "".join(map(ast.literal_eval, lit))
        assert s.endswith("}\n")
        # Instrument the initialization of the E expert weights, not the serial tail.
        return edit(enter(s), ("w[e]=0.0f;", "{ HIT; w[e]=0.0f; }"))

    return join(code("old"), code("new"), "", """
    float *x=(float*)v[0], *y=(float*)v[1];
    if(arm==0) parent::moe_gate<<<m,32,0,stream>>>(x,y,m,n,1,0,1.f);
    else landing::moe_gate<<<m,32,0,stream>>>(x,y,m,n,1,0,1.f);
""")
