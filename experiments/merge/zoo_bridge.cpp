// Tile overlay for a single sequential ORT session. KernelCompute is entered
// on the caller's CUDA stream. The empty- and identity-case scope is documented
// in ZOO_REPLAY.md. No domain registration for an op in the standard domain.
#include "onnxruntime_c_api.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
using I = int64_t;
using Status = OrtStatus*;
constexpr int MaxSites = 12, MaxRank = 8;
constexpr int Variants = 3;   // parent, merged, next repair
const OrtApi* api = nullptr;

struct Backend {
  using Create = void* (*)(void**, const I*);
  using Run = int (*)(void*, cudaStream_t);
  using Destroy = void (*)(void*);
  Create create;
  Run run;
  Destroy destroy;
};
Backend endpoints[2][Variants]{};
struct Record {
  I n, last, bytes, rank, input_size, output_size, xoffset, yoffset;
  I shape[MaxRank], repeats[MaxRank];
  I hist[Variants];
};
struct Sample {
  void* x;
  void* y;
  size_t input_bytes;
  size_t output_bytes;
};
struct Site {
  Record meta;
  Sample capture;
  int choice;
};
Site sites[MaxSites]{};

void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
struct ApiError {Status value;};
void ok(Status s) {
  if (s) throw ApiError{s};
}
void gpu(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void* address(const OrtValue* value, OrtMemoryInfoDeviceType device) {
  const OrtMemoryInfo* info = nullptr;
  ok(api->GetTensorMemoryInfo(value, &info));
  OrtMemoryInfoDeviceType where;
  api->MemoryInfoGetDeviceType(info, &where);
  require(where == device, "invalid memory placement");
  void* p = nullptr;
  ok(api->GetTensorMutableData(const_cast<OrtValue*>(value), &p));
  require(p, "empty tensor");
  return p;
}
using Info = std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(OrtApi::ReleaseTensorTypeAndShapeInfo)>;
Info info(const OrtValue* v) {
  OrtTensorTypeAndShapeInfo* out = nullptr;
  ok(api->GetTensorTypeAndShape(v, &out));
  return {out, api->ReleaseTensorTypeAndShapeInfo};
}
struct Op : OrtCustomOp {
  const char* name;
  ONNXTensorElementDataType type;
  int bytes;
};
struct Kernel {
  Site& site;
  int bytes;
  void execute(OrtKernelContext* context) const {
    const OrtValue* data = nullptr;
    const OrtValue* multiple = nullptr;
    ok(api->KernelContext_GetInput(context, 0, &data));
    ok(api->KernelContext_GetInput(context, 1, &multiple));
    size_t d = 0, n = 0;
    I r = 0;
    // The historical shims consume 64-wide length-prefixed lists. Only
    // the first four slots (opt, shape, output extent, repeats) are read.
    I fields[4*64]{};
    I* shape = fields+65;
    I* out = fields+129;
    I* reps = fields+193;
    auto sizes = info(data);
    auto repeats = info(multiple);
    ok(api->GetDimensionsCount(sizes.get(), &d));
    ok(api->GetDimensionsCount(repeats.get(), &n));
    require(n == 1 && d > 0 && d <= MaxRank, "invalid ranks");
    ok(api->GetDimensions(repeats.get(), &r, 1));
    require(r == static_cast<I>(d), "incompatible rank");
    ok(api->GetDimensions(sizes.get(), shape, d));
    auto host = static_cast<const I*>(address(multiple, OrtMemoryInfoDeviceType_CPU));
    fields[64] = fields[128] = fields[192] = r;
    I nx = 1, ny = 1;
    for (size_t k = 0; k < d; ++k) {
      reps[k] = host[k];
      require(reps[k] > 0 && shape[k] > 0 && shape[k] <= INT_MAX / reps[k], "invalid axis");
      out[k] = shape[k]*reps[k];
      require(ny <= INT_MAX / out[k], "oversized output");
      nx *= shape[k];
      ny *= out[k];
    }
    OrtValue* result = nullptr;
    ok(api->KernelContext_GetOutput(context, 0, out, d, &result));
    void* buf[] = {address(data, OrtMemoryInfoDeviceType_GPU), address(result, OrtMemoryInfoDeviceType_GPU)};
    void* stream = nullptr;
    ok(api->KernelContext_GetGPUComputeStream(context, &stream));
    auto active = static_cast<cudaStream_t>(stream);
    require(active != nullptr, "CUDA stream required");
    const size_t ix = nx*bytes, iy = ny*bytes;
    const int variant = site.choice;
    const auto& capture = site.capture;
    if (capture.x) {
      require(ix == capture.input_bytes && iy == capture.output_bytes && capture.y, "capture sizes");
      gpu(cudaMemcpyAsync(capture.x, buf[0], ix, cudaMemcpyDeviceToDevice, active));
    }
    if (nx == ny) {
      // Byte-identical D2D branch at all three endpoints.
      gpu(cudaMemcpyAsync(buf[1], buf[0], ix, cudaMemcpyDeviceToDevice, active));
    } else {
      const auto& impl = endpoints[bytes/4-1][variant];
      require(impl.create && impl.destroy && impl.run, "missing callback");
      void* handle = impl.create(buf, fields);
      require(handle, "historical host binding failed");
      int failed = impl.run(handle, active);
      impl.destroy(handle);
      require(!failed, "historical launch failed");
      gpu(cudaPeekAtLastError());
    }
    if (capture.x)
      gpu(cudaMemcpyAsync(capture.y, buf[1], iy, cudaMemcpyDeviceToDevice, active));
    Record& m = site.meta;
    ++m.n;
    ++m.hist[variant];
    m.last = variant;
    m.bytes = bytes;
    m.rank = r;
    m.input_size = nx;
    m.output_size = ny;
    m.xoffset = reinterpret_cast<uintptr_t>(buf[0]) % 32;
    m.yoffset = reinterpret_cast<uintptr_t>(buf[1]) % 32;
    std::memcpy(m.shape, shape, sizeof(I)*d);
    std::memcpy(m.repeats, reps, sizeof(I)*d);
  }
};

template<typename Func>
Status guard(Func f) {
  try {
    f();
    return nullptr;
  } catch (ApiError e) {
    return e.value;
  } catch (const std::exception& e) {
    return api->CreateStatus(ORT_FAIL, e.what());
  } catch (...) {
    return api->CreateStatus(ORT_FAIL, "unhandled Tile callback error");
  }
}

Op build(const char* name, ONNXTensorElementDataType type, int bytes) {
  Op op{};
  op.name = name;
  op.type = type;
  op.bytes = bytes;
  op.version = ORT_API_VERSION;
  op.GetName = [](const OrtCustomOp* p) { return static_cast<const Op*>(p)->name; };
  op.GetExecutionProviderType = [](const OrtCustomOp*) { return "CUDAExecutionProvider"; };
  op.GetInputType = [](const OrtCustomOp* p, size_t k) {
    return k ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : static_cast<const Op*>(p)->type;
  };
  op.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 2; };
  op.GetOutputType = [](const OrtCustomOp* p, size_t) { return static_cast<const Op*>(p)->type; };
  op.GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
  op.GetInputCharacteristic = [](const OrtCustomOp*, size_t) {return INPUT_OUTPUT_REQUIRED;};
  op.GetOutputCharacteristic = op.GetInputCharacteristic;
  op.GetInputMemoryType = [](const OrtCustomOp*, size_t k) {
    return k == 1 ? OrtMemTypeCPUInput : OrtMemTypeDefault;
  };
  op.GetStartVersion = [](const OrtCustomOp*) {return 1;};
  op.GetEndVersion = [](const OrtCustomOp*) {return INT_MAX;};
  op.CreateKernelV2 = [](const OrtCustomOp* p, const OrtApi* a, const OrtKernelInfo* descriptor,
                          void** kernel) -> Status {
    return guard([&] {
      require(a == api, "inconsistent APIs");
      I id = -1;
      ok(api->KernelInfoGetAttribute_int64(descriptor, "site", &id));
      require(0 <= id && id < MaxSites, "site out of range");
      *kernel = new Kernel{sites[id], static_cast<const Op*>(p)->bytes};
    });
  };
  op.KernelComputeV2 = [](void* kernel, OrtKernelContext* context) -> Status {
    return guard([&] { static_cast<Kernel*>(kernel)->execute(context); });
  };
  op.KernelDestroy = [](void* kernel) { delete static_cast<Kernel*>(kernel); };
  return op;
}
}  // namespace

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
  api = base->GetApi(ORT_API_VERSION);
  static Op variants[] = {build("StudyI64", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 8),
                          build("StudyI32", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 4),
                          build("StudyF32", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 4)};
  // Borrowed by all sessions. This shared object stays loaded for the process.
  static OrtCustomOpDomain* domain = nullptr;
  return guard([&] {
    if (!domain) {
      ok(api->CreateCustomOpDomain("org.dslperfgap.tile", &domain));
      for (auto& item : variants) ok(api->CustomOpDomain_Add(domain, &item));
    }
    ok(api->AddCustomOpDomain(options, domain));
  });
}

extern "C" int study_endpoint(int bytes, int arm, Backend::Create a, Backend::Run b, Backend::Destroy c) {
  if ((bytes!=4 && bytes!=8) || arm<0 || arm>=Variants || !a || !b || !c) return 1;
  endpoints[bytes/4-1][arm] = {a,b,c};
  return 0;
}
extern "C" void study_reset() { std::memset(sites, 0, sizeof(sites)); }
extern "C" int study_select(uint64_t choices) {
  for (auto& site : sites) {
    int v = choices & 3;
    if (v>=Variants) return 1;
    site.choice=v;
    choices >>= 2;
  }
  return choices != 0;
}
extern "C" int study_capture(int slot, void* x, void* y, size_t nx, size_t ny) {
  if (slot<0 || slot>=MaxSites) return 1;
  sites[slot].capture = {x,y,nx,ny};
  return 0;
}
extern "C" int study_read(int slot, void* dest, size_t bytes) {
  if (bytes!=sizeof(Record) || slot<0 || slot>=MaxSites || !dest) return 1;
  std::memcpy(dest, &sites[slot].meta, sizeof(Record));
  return 0;
}
