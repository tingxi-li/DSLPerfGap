// Host-only binding for dense last-axis FP16/FP32, largest, 32-bit offsets.
// Inputs and attached tensors are owned by the caller. No allocations in the replay.
namespace at { namespace native {
template <typename T>
using Info = at::cuda::detail::TensorInfo<T, uint32_t>;

template <typename T>
Info<T> reduce_info(T* ptr, int rank, const uint32_t* shape, uint32_t width) {
    uint32_t sizes[3], strides[3], stride = 1;
    for (int j = rank - 1; j >= 0; --j) {
        sizes[j] = j == rank - 1 ? width : shape[j];
        strides[j] = stride;
        stride *= sizes[j];
    }
    Info<T> result(ptr,rank,sizes,strides);
    result.sizes[rank-1] = 1;
    int dim = result.collapseDims(rank-1);
    if (STRIDE_FIX) result.strides[dim] = 1;
    if (result.strides[dim] != 1) throw 101;
    return result;
}

template <typename T, int D, int P>
void bitonic(dim3 grid, cudaStream_t stream, Info<T> y, Info<int64_t> a, int64_t rows, int k) {
    bitonicSortKVInPlace<T,int64_t,D,-1,GTOp<T,true>,uint32_t,P>
        <<<grid,P/2,0,stream>>>(y,rows,(uint32_t)k,1u,a,1u,GTOp<T,true>());
}

template <typename T, int D>
void small_dispatch(dim3 grid, cudaStream_t stream, Info<T> y, Info<int64_t> a, int64_t rows, int k) {
    if (k <= 1) return;
    if (k <= 32) bitonic<T,D,32>(grid,stream,y,a,rows,k);
    else if (k <= 128) bitonic<T,D,128>(grid,stream,y,a,rows,k);
    else if (k <= 1024) bitonic<T,D,1024>(grid,stream,y,a,rows,k);
    else bitonic<T,D,2048>(grid,stream,y,a,rows,k);
}

template <typename T>
int original(void* px, void* py, int64_t* pa, int rank, const uint32_t* shape,
             int k, int sorted, int override_limit, cudaStream_t stream) {
    int64_t rows=1, cols=shape[rank-1];
    for (int j=0; j<rank-1; j++) rows*=shape[j];
    if (rows<1 || cols<1 || k<1 || k>cols || rows*cols>=INT32_MAX || (sorted && k>2048)) return -2;
    if (override_limit && override_limit!=512) return -3;
    auto x=reduce_info(reinterpret_cast<T*>(px),rank,shape,cols);
    auto y=reduce_info(reinterpret_cast<T*>(py),rank,shape,k);
    auto a=reduce_info(pa,rank,shape,k);
    if ((x.dims!=1 && x.dims!=2) || x.dims!=y.dims || x.dims!=a.dims) return -4;
    dim3 grid;
    if (!getGridFromTiles(rows,grid)) return -5;
    int64_t sliceSize=cols;
    ORIGINAL_BLOCK
    if (override_limit) block.x=std::min(block.x,(unsigned)override_limit);
    if (x.dims==1)
        gatherTopK<T,uint32_t,1,true><<<grid,block,0,stream>>>(x,cols,k,rows,1u,y,rows,1u,a,1u);
    else
        gatherTopK<T,uint32_t,2,true><<<grid,block,0,stream>>>(x,cols,k,rows,1u,y,rows,1u,a,1u);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    if (sorted && k>1) {
        if (y.isContiguous()) small_dispatch<T,-2>(grid,stream,y,a,rows,k);
        else small_dispatch<T,2>(grid,stream,y,a,rows,k);
    }
    return cudaGetLastError();
}
}}

extern "C" int limits_topk(void* x,void* y,int64_t* ids,int precision,
    int rank,uint32_t s0,uint32_t s1,uint32_t s2,int k,int sorted,int limit,cudaStream_t stream) {
    if (rank<1 || rank>3 || (precision!=16 && precision!=32)) return -1;
    uint32_t shape[3]={s0,s1,s2};
    try {
        if (precision==16) return at::native::original<at::Half>(x,y,ids,rank,shape,k,sorted,limit,stream);
        return at::native::original<float>(x,y,ids,rank,shape,k,sorted,limit,stream);
    } catch (...) {return -6;}
}
