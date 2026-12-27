// O/P. Run only inside isolated experiment processes on verified count vectors.
// The CUDA override is dormant outside an explicit thread-local experiment.
#include <ATen/native/Repeat.h>
#include <ATen/ops/repeat_interleave_native.h>
#include <c10/cuda/CUDAGuard.h>

namespace study {
struct Plan {
    bool active=false;
    int64_t n=0, m=0, mask=0, observed=0, switched=0, supplied=0, count=0;
};
static thread_local Plan plan;

static void arm(int64_t n, int64_t m, int64_t mask) {
    TORCH_CHECK(n>1 && m>0 && mask>=-1 && !plan.active);
    plan=Plan{true,n,m,mask};
}

static std::vector<int64_t> disarm() {
    TORCH_CHECK(plan.active);
    plan.active=false;
    return {plan.count,plan.observed,plan.switched,plan.supplied};
}

template<void run(int64_t*,int64_t*,int64_t*,int64_t)>
static void compute(const int64_t* x,const int64_t* a,int64_t* y,int64_t n,int64_t m) {
    TORCH_CHECK(n==plan.n && m==plan.m);
    run(const_cast<int64_t*>(x),const_cast<int64_t*>(a),y,n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static at::Tensor dispatch(const at::Tensor& repeats,std::optional<c10::SymInt> size) {
    const c10::cuda::CUDAGuard guard(repeats.device());
    std::optional<int64_t> m;
    if (size) m=size->expect_int();
    if (!plan.active) return at::native::repeat_interleave_cuda(repeats,m);
    TORCH_CHECK(repeats.is_cuda() && repeats.scalar_type()==at::kLong);
    TORCH_CHECK(repeats.dim()==1 && repeats.numel()==plan.n && plan.count<62);
    auto bit=int64_t(1)<<plan.count++;
    plan.observed|=bit;
    if (m) {
        TORCH_CHECK(*m==plan.m);
        plan.supplied|=bit;
    }
    if (plan.mask<0) return at::native::repeat_interleave_cuda(repeats,m);
    if (plan.mask&bit) {
        plan.switched|=bit;
        return at::native::repeat_interleave_common<int64_t,compute<after::compute_cuda>>(repeats,m);
    }
    return at::native::repeat_interleave_common<int64_t,compute<before::compute_cuda>>(repeats,m);
}

static void width(const at::Tensor& x,const at::Tensor& a,at::Tensor y,int64_t group) {
    TORCH_CHECK(x.is_cuda() && x.device()==a.device() && a.device()==y.device());
    TORCH_CHECK(x.dim()==1 && x.sizes()==a.sizes() && y.dim()==1);
    TORCH_CHECK(x.is_contiguous() && a.is_contiguous() && y.is_contiguous());
    const c10::cuda::CUDAGuard guard(x.device());
    auto raw=x.data_ptr<int64_t>(), cs=a.data_ptr<int64_t>(), out=y.data_ptr<int64_t>();
    switch (group) {
        case  1: g1::compute_cuda(raw,cs,out,x.numel()); break;
        case  2: g2::compute_cuda(raw,cs,out,x.numel()); break;
        case  4: g4::compute_cuda(raw,cs,out,x.numel()); break;
        case  8: g8::compute_cuda(raw,cs,out,x.numel()); break;
        case 16: g16::compute_cuda(raw,cs,out,x.numel()); break;
        default: TORCH_CHECK(false,"Unsupported study group");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace study

TORCH_LIBRARY(study_rows, m) {
    m.def("arm(int n, int size, int mask) -> ()",&study::arm);
    m.def("disarm() -> int[]",&study::disarm);
    m.def("width(Tensor x, Tensor a, Tensor(a!) y, int group) -> ()",&study::width);
}
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
    m.impl("repeat_interleave.Tensor",TORCH_FN(study::dispatch));
}
