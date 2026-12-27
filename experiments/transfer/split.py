"""G. Original historical kernels and runtime-controlled split loops on the landing."""
from .emit import edit, enter, fun, join, part
from .upstream import source


def flash():
    a, b = (source("flash",s,1) for s in ("old","new"))
    assert all(source("flash","old",j)==source("flash","new",j) for j in range(2,6))
    top = "template <typename T, float (*Activation)(const float&), uint32_t vec_size"
    one = fun(a, top + ">")
    assert one==fun(b,top+">")
    multi = fun(b, top+",")
    one = edit(one, ("out_vec.cast_store", "STEP; out_vec.cast_store"))
    multi = edit(multi, ("out_vec.cast_store", "STEP; out_vec.cast_store", 2))
    silu = fun(source("flash","new"), "__device__ __forceinline__ float silu(")
    assert silu in source("flash","old")
    header = """
#include "flashinfer/math.cuh"
#include "flashinfer/utils.cuh"
#include "flashinfer/vec_dtypes.cuh"
using namespace flashinfer;
""" + silu + "\n"
    ctrl = edit(multi, ("const uint32_t split) {",
                        "const uint32_t split, int rows) {\n  if (blockIdx.x >= rows*split) return;\n  ENTER;"))
    # D is always divisible by 8. PDL off for A100.
    policy = part(source("flash","new"), "uint32_t split = 1;", "if (split == 1 && !unroll)")
    return join(enter(one), enter(one)+"\n"+enter(multi), ctrl, """
    using T=__nv_bfloat16;
    T *x=(T*)v[0], *y=(T*)v[1];
    const unsigned num_sms=108, num_tokens=m, num_vecs=n/8, block_size=256;
""" + policy + """
    if(arm==0) parent::act_and_mul_kernel<T,silu,8><<<m,256,0,stream>>>(y,x,n);
    else if(arm==1){
        if(split==1 && !unroll) landing::act_and_mul_kernel<T,silu,8><<<m,256,0,stream>>>(y,x,n);
        else if(unroll) landing::act_and_mul_split_kernel<T,silu,8,2><<<m*split,256,0,stream>>>(y,x,n,split);
        else landing::act_and_mul_split_kernel<T,silu,8,1><<<m*split,256,0,stream>>>(y,x,n,split);
    }
    else adapted::act_and_mul_split_kernel<T,silu,8,1><<<m*slot,256,0,stream>>>(y,x,n,width,m);
""", header)


def foundry():
    a,b = (source("foundry", t,2) for t in ("old","new"))
    util = part(b,"#define FC_TOPK_NEG_INF","/* Warp argmax")
    assert util in a
    assert "#define FC_TOPK_CAND_CAP    4096" in util
    assert "#define FC_TOPK_RANK_MAXBLK 8" in source("foundry","new")
    old,new = (edit(fun(s,"__global__ void fc_topk_rank_select("),
                    ("int rank = 0;", "STEP; int rank = 0;")) for s in (a,b))
    ctrl = edit(new, ("int *status)\n{", "int *status, unsigned active)\n{\n"
                        "    if(blockIdx.x >= active) return;\n    ENTER;"), ("gridDim.x", "active"))
    args="(float*)v[0],(int*)v[1],(int*)v[2],257,(float*)v[3],(int*)v[4],(int*)v[5]"
    return join(enter(old),enter(new),ctrl,f"""
    if(arm==0) parent::fc_topk_rank_select<<<dim3(1,m),256,0,stream>>>({args});
    else if(arm==1) landing::fc_topk_rank_select<<<dim3(8,m),256,0,stream>>>({args});
    else adapted::fc_topk_rank_select<<<dim3(slot,m),256,0,stream>>>({args},width);
""", "\n"+util)


def tona():
    a,b = (source("tona",s) for s in ("old","new"))
    one_tag = "template <int NB, bool StateOnly = false>\n__global__ void k_deltanet_128("
    base = part(a,"struct DeltaNetArgs",one_tag)
    assert base in b
    old = fun(a,one_tag)
    one = fun(b,one_tag)
    many = fun(b,"template <int NB, bool StateOnly, int SPLIT>\n__global__ void k_deltanet_128_rows(")
    old,one,many = (edit(s, ("const int vi =", "STEP; const int vi =")) for s in (old,one,many))
    assert "while (split < 4 && v_heads * split < 2 * sms)" in b
    # RB is only used to define how many rows a warp processes and its first row.
    # Replace that extent by a runtime argument. Same loop and FP32 order per row.
    ctrl = edit(many, ("template <int NB, bool StateOnly, int SPLIT>", "template <int NB, bool StateOnly>"),
                ("(DeltaNetArgs a) {", "(DeltaNetArgs a, int SPLIT) {"),
                ("constexpr int RB =", "const int RB ="),
                ("if (vh >= a.v_heads) return;", "if (vh >= a.v_heads) return;\n    ENTER;"))
    return join(enter(old),enter(one)+"\n"+enter(many),ctrl,"""
    DeltaNetArgs a{};
    a.k=(float*)v[0]; a.v=(float*)v[1]; a.beta=(float*)v[2]; a.alpha=(float*)v[3];
    a.dt_bias=(float*)v[4]; a.a_log=(float*)v[5]; a.state=(float*)v[6];
    a.k_heads=m; a.v_heads=m; a.head_dim=128; a.nb=1; a.eps=1e-6f;
    int split=1;
    while(split<4 && m*split<216) split*=2;
    if(arm==0) parent::k_deltanet_128<1,true><<<m,256,0,stream>>>(a);
    else if(arm==1) {
        if(split==1) landing::k_deltanet_128<1,true><<<m,256,0,stream>>>(a);
        else if(split==2) landing::k_deltanet_128_rows<1,true,2><<<m*2,256,0,stream>>>(a);
        else landing::k_deltanet_128_rows<1,true,4><<<m*4,256,0,stream>>>(a);
    }
    else adapted::k_deltanet_128_rows<1,true><<<m*slot,256,0,stream>>>(a,width);
""", "\n"+base)


def ort():
    a,b = (source("ort",s) for s in ("old","new"))
    old = fun(a,"template <typename TIn, bool IsArgMax>\n__global__ void arg_min_max_last_axis_kernel(")
    util = (part(b,"constexpr auto MAX_NUM_ELEMENTS_PER_THREAD","dim3 compute_block_dim") +
            part(b,"constexpr int MIN_NUM_COLS_FOR_COOPERATIVE_ARG_REDUCTION",
                 "template <typename TIn, bool IsArgMax>\n__global__ void arg_min_max_last_axis_kernel("))
    kernel = fun(b, "template <typename TIn, bool IsArgMax>\n__global__ void arg_min_max_last_axis_cooperative_kernel(")
    old = edit(old, ("TIn best_value = input", "STEP; TIn best_value = input"))
    kernel = edit(kernel, ("const int remaining = num_cols - id;", "STEP; const int remaining = num_cols - id;"))
    host = fun(b,"std::pair<dim3, dim3> compute_arg_min_max_grid_and_block_dims(")
    header = """
#define WARP_SHFL_DOWN(v,offset) __shfl_down_sync(0xffffffffu, (v), (offset))
constexpr int GPU_WARP_SIZE=32, GPU_WARP_SIZE_HOST=32;
constexpr int get_device_thread_capacity(){ return 108*2048; }
""" + util + host + "\n"
    ctrl = edit(kernel, ("num_blocks_in_grid_row = gridDim.x;", "num_blocks_in_grid_row = active;"),
                ("int* const block_done_counts_buffer) {",
                 "int* const block_done_counts_buffer, unsigned active) {\n  if(blockIdx.x>=active) return;\n  ENTER;"))
    return join(enter(old),enter(kernel),ctrl,"""
    float* x=(float*)v[0];
    int64_t* y=(int64_t*)v[1];
    if(arm==0) parent::arg_min_max_last_axis_kernel<float,true><<<(m+255)/256,256,0,stream>>>(x,y,m,n);
    else{
        const auto dims=compute_arg_min_max_grid_and_block_dims(m,n);
        unsigned effective=arm==1 ? dims.first.x : width;
        float* values=nullptr;
        int *indices=nullptr,*counts=nullptr;
        if(effective>1){
            values=(float*)v[2]; indices=(int*)v[3]; counts=(int*)v[4];
            cudaError_t result=cudaMemsetAsync(counts,0,m*sizeof(int),stream);
            if(result!=cudaSuccess) return result;
        }
        int bytes=MAX_NUM_WARPS_PER_BLOCK*(sizeof(int)+sizeof(float));
        if(arm==1) landing::arg_min_max_last_axis_cooperative_kernel<float,true>
            <<<dims.first,dims.second,bytes,stream>>>(m,n,x,y,values,indices,counts);
        else adapted::arg_min_max_last_axis_cooperative_kernel<float,true>
            <<<dim3(slot,m),dim3(32,8),bytes,stream>>>(m,n,x,y,values,indices,counts,effective);
    }
""",header)
