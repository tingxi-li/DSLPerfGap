// CPU metadata is fully resolved during binding, before either timer.
using namespace onnxruntime;
using namespace onnxruntime::cuda;
static std::vector<fast_divmod> divisors(const V& shape) {
    std::vector<fast_divmod> d;
    for(auto v:shape) d.emplace_back(static_cast<int>(v));
    return d;
}
#if ORT_ARRAYS
using A=TArray<I>;
using B=TArray<fast_divmod>;
static B fdm(const V& v) {return B(divisors(v));}
#endif
static Action bind_operator(Request);
extern "C" void* ort_setup(void** buffers, const I* fields) {
    try {
        return new Action(bind_operator(Request{fields,buffers}));
    } catch(const std::exception& e){
        std::cerr << "operator preparation: " << e.what() << std::endl;
        return nullptr;
    }
}
extern "C" int ort_launch(void* action,cudaStream_t stream) {
    try {
        active_stream=stream;
        (*static_cast<Action*>(action))(stream);
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "operator launch: " << e.what() << std::endl;
        return 1;
    }
}
extern "C" void ort_destroy(void* action) {delete static_cast<Action*>(action);}
