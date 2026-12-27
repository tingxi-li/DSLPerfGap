// N. The same historical ggml CUDA objects as the I study. Here we also
// bind the printed epsilon and the test runner's half-extent view.
#include "ggml-cuda/norm.cuh"
#include <cstring>

static void describe(ggml_tensor & t, void * p, const int64_t * dims) {
    t.data=p;
    t.type=GGML_TYPE_BF16;
    size_t bytes=ggml_type_size(t.type);
    for (int j=0; j<4; ++j) {
        t.ne[j]=dims[j];
        t.nb[j]=bytes;
        bytes*=dims[j];
    }
}

extern "C" void merge_ggml_call(cudaStream_t stream,void * input,void * output,
                                int n,int m,int y,int z,int view,float eps) {
    static ggml_backend_cuda_context ctx(0);
    ctx.streams[0][0]=stream;
    ggml_tensor x={},out={};
    int64_t dims[]={n,m,y,z};
    describe(x,input,dims);
    if (view) {
        // Keep all the original strides, including those of singleton axes.
        for (int j=0; j<4; ++j) x.ne[j]/=2;
    }
    describe(out,output,x.ne);
    out.src[0]=&x;
    std::memcpy(out.op_params,&eps,sizeof(eps));
    ggml_cuda_op_rms_norm(ctx,&out);
    ctx.streams[0][0]=nullptr;
}
