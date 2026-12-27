// Standalone tensor metadata for a single call to an unchanged historical launcher.
// A separate shared library per revision, each with a private context and pool.
#include GGML_OPERATOR_HEADER
#include <cstring>

namespace {
void init_tensor(ggml_tensor & t, void * ptr, ggml_type type,
                 int n0, int n1, int n2, int n3, int stride=1) {
    t.data=ptr;
    t.type=type;
    t.ne[0]=n0;
    t.ne[1]=n1;
    t.ne[2]=n2;
    t.ne[3]=n3;
    t.nb[0]=ggml_type_size(type)*stride;
    for (int i=1; i<4; ++i) t.nb[i]=t.nb[i-1]*t.ne[i-1];
}
}

extern "C" void merge_ggml_call(cudaStream_t stream, void * input, void * indices, void * out,
                                int n, int m, int y, int z, int stride, int k) {
    static ggml_backend_cuda_context ctx(0);
    ctx.streams[0][0]=stream;
    ggml_tensor x={}, ids={}, result={};
    constexpr ggml_type src_type=GGML_INPUT_TYPE;
    init_tensor(x,input,src_type,n,m,y,z,stride);
    result.src[0]=&x;

#if GGML_PR == 10441
    init_tensor(result,out,GGML_TYPE_I32,m*y*z,1,1,1);
#elif GGML_PR == 15132
    init_tensor(result,out,src_type,1,m,y,z);
#elif GGML_PR == 15715 || GGML_PR == 33137
    init_tensor(result,out,src_type,n,m,y,z);
    const float eps=1e-5f;
    std::memcpy(result.op_params,&eps,sizeof(eps));
#elif GGML_PR == 18343 || GGML_PR == 18362
    init_tensor(result,out,src_type,n,m,y,z);
#elif GGML_PR == 18930
    init_tensor(result,out,GGML_TYPE_I32,n,m,y,z);
    result.op_params[0]=GGML_SORT_ORDER_ASC;
#elif GGML_PR == 25929
    init_tensor(ids,indices,GGML_TYPE_I32,k,1,1,1);
    result.src[1]=&ids;
    init_tensor(result,out,src_type,n,k,1,1);
#elif GGML_PR == 28713
    init_tensor(result,out,GGML_TYPE_I32,k,m,y,z);
#else
#error Unknown operator
#endif
#if GGML_PR == 15715
    if (k==1) {
        ggml_tensor scale={}, product={};
        init_tensor(scale,indices,src_type,n,1,1,1);
        init_tensor(product,out,src_type,n,m,y,z);
        product.src[0]=&result;
        product.src[1]=&scale;
        ggml_cuda_op_rms_norm_fused(ctx,&result,&product);
    } else {
        GGML_ORIGINAL_OP(ctx,&result);
    }
#else
    GGML_ORIGINAL_OP(ctx,&result);
#endif
    // The caller owns the stream. The private pool outlives all graph replays.
    ctx.streams[0][0]=nullptr;
}
