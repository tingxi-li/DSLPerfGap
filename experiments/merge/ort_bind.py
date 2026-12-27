"""Build host calls to historical operators. No device memory is allocated here."""


def tile(src,get):
    gen2="size_input_row_vec" in src
    use_copy="void TileMemcpyImpl" in src
    batched="void TileBatchedMemcpyImpl" in src
    stream="stream," if "cudaStream_t stream" in src else ""
    dispatch=""
    if use_copy:
        select=get("onnxruntime/core/providers/cpu/tensor/tile.cc")
        part=select[select.index("bool IsTileMemcpy("):]
        dispatch=part[:part.index("\n}")+2]+"\n"
    branch=""
    if batched:
        call="x,y,per_batch,n,copies_total,reps" if gen2 else "x,per_batch,num_batch,div,y,t"
        branch=f"""
        if (IsTileMemcpy(TensorShape(shape),multiples.data(),shape.size(),batch,per_batch,reps,copies_total)) {{
            if (batch) {{
                auto div=fast_divmod(int(per_batch*reps));
                return [=](cudaStream_t stream){{TileBatchedMemcpyImpl({stream}{call});}};
            }}
        }} else reps=0;
        """
    elif use_copy:
        branch="""
        if (!IsTileMemcpy(TensorShape(shape),multiples.data(),shape.size(),reps)) reps=0;
        """
    if use_copy:
        call="x,y,n,reps" if gen2 else "x,n,y,t"
        branch+=f"""
        if (reps) return [=](cudaStream_t stream){{TileMemcpyImpl({stream}{call});}};
        """
    return dispatch+f"""
    static Action bind_operator(Request q) {{
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        V shape=q.list(1), out=q.list(2), multiples=q.list(3);
        size_t n=count_dim(shape), t=count_dim(out);
        ORT_ENFORCE(t>n && t==n*count_dim(multiples));
        size_t num_batch=shape[0];
        bool batch=false;
        size_t reps=1,copies_total=1,per_batch=1;
        {branch}
        const A pitch(strides(shape));
        const B denom=fdm(shape),opitch=fdm(strides(out));
        size_t rank=shape.size();
        return [=](cudaStream_t stream){{TileImpl({stream}rank,denom,pitch,x,opitch,y,t);}};
    }}
    """


def code(pr,op,side,src,get):
    if op in ("where","onehot"):
        client=get("onnxruntime/core/providers/cuda/tensor/"+op+".cc")
        return {"onehot":onehot,"where":where}[op](side,client)
    if op=="transpose":
        return transpose(get,pr==10891 and side=="new")
    if op=="expand":
        return expand(side,get)
    if op=="scatter_elements":
        return scattered(side)
    if op=="resize":
        return resize()
    if op=="split":
        return split(side,get)
    if op=="pad":
        return pad(side,get)
    if op=="upsample":
        return upsample()
    if op=="gather_elements":
        return gathered(pr,side,src,get)
    if op=="slice":
        return sliced(pr,side,src,get)
    if op=="tile":
        return tile(src,get)
    raise ValueError((pr,op,side))


def sliced(pr,side,src,get):
    helper=get("onnxruntime/core/providers/cpu/tensor/slice.cc")
    begin=helper.index("static void FlattenOutputDims(")
    flatten=helper[begin:helper.index("\n}",begin)+2]
    if pr==4753:
        call="FlattenOutputDims(shape,out,starts,steps,output);"
    else:
        extra="input," if side=="new" else ""
        call=f"""FlattenOutputDims({{shape.data(),shape.size()}},{{out.data(),out.size()}},
                      starts,ends,steps,{extra}output);"""
    stream="stream," if "cudaStream_t stream" in src else ""
    return "using TensorShapeVector=V;\nusing gsl::narrow;\n"+flatten+f"""
    static Action bind_operator(Request q) {{
        V shape=q.list(1),out=q.list(2),starts=q.list(3),ends=q.list(4),steps=q.list(5),ish,osh;
        V *input=&ish,*output=&osh;
        if (!q.param(1)) {{ {call} }}
        else output=nullptr;
        if (output) {{
            out=osh;
            if (ish.empty()) {{
                I trailing=count_dim(V(shape.begin()+osh.size()-1,shape.end()));
                shape.resize(osh.size());
                shape.back()=trailing;
            }} else shape=ish;
        }}
        int rank=out.size();
        ORT_ENFORCE(rank==q.param(0) && rank==shape.size() && rank==starts.size() && rank==steps.size());
        A a(starts),b(steps),in(strides(shape));
        B o=fdm(strides(out));
        size_t n=count_dim(out);
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        return [=](cudaStream_t stream){{
            ORT_ENFORCE(SliceImplEx<false>({stream}sizeof(float),rank,a,b,in,o,x,y,n).IsOK());
        }};
    }}
    """


def onehot(side,client):
    special=""
    if side=="new":
        assert "cudaMemset(" in client
        special="""
        if (off==0.f) return [=](cudaStream_t stream){
            CUDA_CALL(cudaMemsetAsync(y,0,n*sizeof(float),stream));
            OneHotWithZeroOffValueImpl(x,bs,depth,1.f,y,indices);
        };
        """
    return """
    static Action bind_operator(Request q) {
        auto x=q.ptr<const int64_t>(0);
        auto y=q.ptr<float>(1);
        V shape=q.list(1);
        I axis=q.param(0),depth=q.param(1),off=q.param(2);
        size_t indices=count_dim(shape),n=indices*depth;
        I suffix=count_dim(V(shape.begin()+axis,shape.end()));
        fast_divmod bs(suffix),ds(depth*suffix);
        """+special+"""
        return [=](cudaStream_t stream){OneHotImpl(x,ds,bs,depth,1.f,float(off),y,n);};
    }
    """


def where(side,client):
    start=client.index("struct TernaryElementwisePreparation")
    prep=client[start:client.index("\n};",start)+3]
    args=", ".join((f"p.{sym}_index_type, " if side=="new" else "")+
                   f"p.{sym}_padded_strides, {sym}" for sym in "abc")
    return """
    struct Tensor {};
    struct TensorPitches: public V {
        explicit TensorPitches(const V& shape): V(strides(shape)){}
    };
    """+prep+"""
    static Action bind_operator(Request q) {
        TernaryElementwisePreparation p(nullptr,nullptr,nullptr);
        auto a=q.ptr<const bool>(0);
        auto b=q.ptr<const float>(1);
        auto c=q.ptr<const float>(2);
        auto y=q.ptr<float>(3);
        TensorShape out(q.list(4));
        size_t n=out.Size();
        ORT_ENFORCE(p.TernaryElementwiseBroadcastPrepareHelper(
                    TensorShape(q.list(1)),TensorShape(q.list(2)),TensorShape(q.list(3)),out).IsOK());
        return [=](cudaStream_t stream){
            WhereImpl(p.output_rank_or_simple_broadcast,"""+args+""",p.fdm_output_strides,y,n);
        };
    }
    """


def gathered(pr,side,src,get):
    helpers=""
    if pr==11374 and side=="new":
        client=get("onnxruntime/core/providers/cuda/tensor/gather_elements.cc")
        i=client.index("namespace {\nbool CanSkip")
        j=client.index("\n}",client.index("void CoalesceDimensions"))+2
        helpers="""
        using TensorShapeVector=V;
        namespace gsl {
            template<typename To,typename From> To narrow_cast(From x){return static_cast<To>(x);}
        }
        struct TensorPitches: public V {
            explicit TensorPitches(const V& shape): V(strides(shape)){}
        };
        """+client[i:j]
        prep="""
        A p;
        B d;
        I along;
        if (q.param(2)) {
            V stride=strides(shape);
            along=stride[axis];
            stride[axis]=0;
            p=A(stride);
            d=fdm(strides(index));
        } else {
            CoalesceDimensions(shape,index,axis,axis,rank,along,p,d);
        }
        ORT_ENFORCE(dim==shape[axis]);
        """
        call="stream,rank,axis,x,dim,along,p,idx,n,d,y"
    else:
        masked="masked_input_strides" in src
        prep="""
        V stride=strides(shape);
        I along=stride[axis];
        """+("stride[axis]=0;" if masked else "")+"""
        A p(stride);
        B d=fdm(strides(index));
        """
        stream="stream," if "cudaStream_t stream" in src else ""
        extra=",sizeof(Index)" if "index_element_size" in src else ""
        call=(stream+"rank,x,dim,"+("along," if masked else "")+
              "p,idx,n,d,"+("" if masked else "axis,")+"y,sizeof(float)"+extra)
    return helpers+"""
    template<class Index> static Action make_gather(Request q) {
        V shape=q.list(1),index=q.list(2);
        I axis=q.param(0),dim=shape.at(axis),n=count_dim(index),rank=shape.size();
        auto x=q.ptr<const float>(0);
        auto idx=q.ptr<const Index>(1);
        auto y=q.ptr<float>(2);
        """+prep+"""
        return [=](cudaStream_t stream){GatherElementsImpl("""+call+""");};
    }
    static Action bind_operator(Request q) {
        return q.param(1)==4 ? make_gather<int32_t>(q) : make_gather<int64_t>(q);
    }
    """


def upsample():
    return """
    static Action bind_operator(Request q) {
        V shape=q.list(1),out=q.list(2);
        size_t rank=shape.size(),n=count_dim(out);
        A p(strides(shape));
        B s=fdm(q.list(3)),d=fdm(strides(out));
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        return [=](cudaStream_t stream){
            UpampleImpl(stream,UpsampleMode::NN,rank,0,p,d,s,x,y,n);
        };
    }
    """


def pad(side,get):
    helpers=choose=""
    if side=="new":
        client=get("onnxruntime/core/providers/cuda/tensor/pad.cc")
        i=client.index("static bool IsNCHWInput")
        helpers=client[i:client.index("\n}",i)+2]
        choose="""
        if (!q.param(0) && IsNCHWInputWithPaddingAlongHAndW(rank,lo,hi)) {
            I batch=rank==4 ? shape[0] : 1,channel=rank>=3 ? shape[rank-3] : 1;
            I h=rank-2,w=rank-1;
            return [=](cudaStream_t stream){
                PadNCHWInputWithPaddingAlongHAndWImpl(stream,batch,channel,shape[h],out[h],shape[w],
                                                       out[w],lo[h],lo[w],-1.f,0,x,y,n);
            };
        }
        """
    return helpers+"""
    static Action bind_operator(Request q) {
        V shape=q.list(1),out=q.list(2);
        size_t rank=shape.size(),n=count_dim(out);
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        A lo(q.list(3)),hi(q.list(4));
        """+choose+"""
        A pitch(strides(shape)),dims(shape);
        B opitch=fdm(strides(out));
        return [=](cudaStream_t stream){
            PadImpl(stream,rank,dims,pitch,lo,"""+("hi," if side=="old" else "")+"""-1.f,0,x,opitch,y,n);
        };
    }
    """


def split(side,get):
    client=get("onnxruntime/core/providers/cuda/tensor/split.cc")
    enabled="SplitSameSplitDimImpl" in client
    assert enabled==(side=="new")
    return """
    static Action bind_operator(Request q) {
        TensorShape shape(q.list(1));
        V sizes=q.list(2);
        I axis=q.param(0);
        int outer=shape.SizeFromDimension(axis),inner=shape.SizeFromDimension(axis+1);
        int count=sizes.size();
        I size=sizes[0],n=shape.Size();
        auto x=q.ptr<const float>(0);
        auto ys=q.ptr<void*>(1);
        if ("""+("!q.param(1)" if enabled else "false")+""" && std::all_of(sizes.begin(),sizes.end(),[=](I x){return size==x;})) {
            if(count<=32) {
                TArray<void*,32> out(count);
                for(int i=0;i<count;++i) out[i]=q.ptr<void>(5+i);
                return [=](cudaStream_t stream){
                    ORT_ENFORCE(SplitSameSplitDimImpl(stream,4,outer,inner,size,count,x,out,n).IsOK());
                };
            }
            return [=](cudaStream_t stream){
                ORT_ENFORCE(SplitSameSplitDimImpl(stream,4,outer,inner,size,count,x,ys,n).IsOK());
            };
        }
        auto splits=q.ptr<const I>(2),endpoints=q.ptr<const I>(3),mapping=q.ptr<const I>(4);
        return [=](cudaStream_t stream){
            ORT_ENFORCE(SplitImpl(stream,4,outer,inner,splits,endpoints,mapping,count,x,ys,n).IsOK());
        };
    }
    """


def expand(side,get):
    if side=="old":
        helpers=""
        prep="""
        Meta<fast_divmod> a(divisors(shape),scratch,0),b(divisors(out),scratch,1),c(divisors(strides(out)),scratch,2);
        """
        call="4,rank,n,m,x,y,a.GpuPtr(),b.GpuPtr(),c.GpuPtr()"
    else:
        client=get("onnxruntime/core/providers/cuda/tensor/expand.cc")
        i=client.index("static void CalcEffectiveDims")
        helpers="using std::vector;\n"+client[i:client.index("\n}",i)+2]
        prep="""
        CalcEffectiveDims(shape,out);
        V p=strides(shape);
        for(size_t i=0;i<p.size();++i) if(shape[i]==1) p[i]=0;
        Meta<fast_divmod> a(divisors(strides(out)),scratch,0);
        Meta<I> b(p,scratch,1);
        """
        call="4,n,m,x,y,a,b"
    return helpers+"""
    static Action bind_operator(Request q) {
        V shape=q.list(1),out=q.list(2);
        void* scratch=q.ptr<void>(2);
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        size_t n=count_dim(out),m=count_dim(shape),rank=out.size();
        ORT_ENFORCE(n>m && rank==shape.size());
        """+prep+"""
        return [=](cudaStream_t stream) mutable {ORT_ENFORCE(ExpandImpl("""+call+""").IsOK());};
    }
    """


def scattered(side):
    fields="rank,x,m,a,b,idx,n,c,d,updates,axis,y"
    if side=="old":
        fields="rank,x,m,a.GpuPtr(),b.GpuPtr(),idx,n,c.GpuPtr(),d.GpuPtr(),updates,axis,y"
    call="ScatterElementsImpl("+fields+")"
    if side=="new":
        call="ORT_ENFORCE("+call+".IsOK())"
    return """
    template<class Index> static Action make_scatter(Request q) {
        V shape=q.list(1),index=q.list(2);
        auto x=q.ptr<const float>(0);
        auto idx=q.ptr<const Index>(1);
        auto updates=q.ptr<const float>(2);
        auto y=q.ptr<float>(3);
        auto scratch=q.ptr<void>(4);
        int rank=shape.size(),axis=q.param(0);
        I n=count_dim(index),m=count_dim(shape);
        Meta<I> a(shape,scratch,0),b(strides(shape),scratch,1),c(index,scratch,2);
        Meta<fast_divmod> d(divisors(strides(index)),scratch,3);
        return [=](cudaStream_t stream) mutable {"""+call+""";};
    }
    static Action bind_operator(Request q) {
        return q.param(1)==4 ? make_scatter<int32_t>(q) : make_scatter<int64_t>(q);
    }
    """


def resize():
    return """
    static Action bind_operator(Request q) {
        V shape=q.list(1),out=q.list(2);
        auto x=q.ptr<const float>(0);
        auto y=q.ptr<float>(1);
        void* scratch=q.ptr<void>(2);
        void* mapping=q.ptr<void>(3);
        int rank=shape.size();
        std::vector<float> scales(rank),roi(2*rank);
        for(int i=0;i<rank;++i) {
            scales[i]=float(out[i])/shape[i];
            roi[i+rank]=1.0f;
        }
        size_t n=count_dim(out);
        Meta<I> a(shape,scratch,0),b(out,scratch,1),c(strides(shape),scratch,2);
        Meta<fast_divmod> d(divisors(strides(out)),scratch,3);
        Meta<float> e(scales,scratch,4),f(roi,scratch,5);
        return [=](cudaStream_t stream) mutable {
            ResizeImpl(UpsampleMode::NN,rank,a,b,c,d,e,f,x,y,n,false,0.f,-0.75f,false,
                       ResizeCoordinateTransformationMode::ASYMMETRIC,ResizeNearestMode::FLOOR,mapping);
        };
    }
    """


def transpose(get,control):
    """Lift the decision tree from DoTranspose. Refuse copy or cuBLAS cases."""
    import re
    client=get("onnxruntime/core/providers/cuda/tensor/transpose.cc")
    i=client.index("static std::tuple<int, int> TryTransposeWithCublas")
    guard=client[i:client.index("\n}",i)+2]
    i=client.index("auto rank = static_cast<int32_t>(input_dims.size())")
    branch=client[i:client.index("return status;",i)]
    if "TryTransposeWithCublas" in branch:
        key="if (new_rank <= 1)" if "if (new_rank <= 1)" in branch else "auto element_type ="
        branch=branch[:branch.index(key)]+"""
        ORT_ENFORCE(new_rank>1);
        ORT_ENFORCE(std::get<0>(TryTransposeWithCublas(new_permutations,TensorShape(new_input_dims)))==0);
        """+branch[branch.index("dim3 grid_size, block_size;"):]
    else:
        branch="""
        ORT_ENFORCE(std::get<0>(TryTransposeWithCublas(permutations,TensorShape(input_dims)))==0);
        """+branch
    branch=branch.replace("size_t element_size = input.DataType()->Size();","")
    branch=branch.replace("input.DataRaw()","x").replace("output.MutableDataRaw()","y")
    branch=branch.replace("output.Shape().Size()","n").replace("auto status = TransposeImpl(","return TransposeImpl(")
    branch=re.sub(r"return (Transpose\w+\([^;]+\));",
                  r"return [=](cudaStream_t stream){ORT_ENFORCE(\1.IsOK());};",branch)
    if control:
        token="TensorPitches new_input_strides(new_input_dims);"
        branch=branch.replace(token,"""
        if (q.param(1)) {
            ORT_ENFORCE(block_size.x==32);
            block_size=dim3(16,16/NUM_ELE_PER_THREAD);
            grid_size=dim3(new_input_dims[2]/16,new_input_dims[1]/16,new_input_dims[0]);
        }
        """+token,1)
    return """
    using TensorShapeVector=V;
    template<class T> using InlinedVector=std::vector<T>;
    namespace gsl {
        template<typename To,typename From> To narrow_cast(From x){return static_cast<To>(x);}
    }
    struct TensorPitches: public V {
        explicit TensorPitches(const V& shape): V(strides(shape)){}
    };
    static V ToShapeVector(const V& x){return x;}
    static gsl::span<const I> ToConstSpan(const V& x){return {x.data(),x.size()};}
    """+guard+"""
    static Action bind_operator(Request q) {
        const auto prop=DeviceProp::GetDeviceProps();
        const size_t element_size=q.param(0);
        V input_dims=q.list(1),output_dims=q.list(2),perm=q.list(3);
        size_t n=count_dim(input_dims);
        std::vector<size_t> permutations(perm.begin(),perm.end());
        auto x=q.ptr<const void>(0);
        auto y=q.ptr<void>(1);
        """+branch+"""
    }
    """
