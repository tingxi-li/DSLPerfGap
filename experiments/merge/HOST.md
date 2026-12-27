# Diagnosing the build of TensorRT-LLM #6818

This is an explanatory audit after the default direct-call result. The
controlled binaries and GPU measurements were designed in [CONTROLS.md](CONTROLS.md).
Keep the original screen in the denominator. Do not extrapolate that outcome
to a TensorRT-LLM package.

The [merged routing module](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/tensorrt_llm/_torch/modules/fused_moe/routing.py#L184-L206)
checks expert count and top k before dispatch. The
[launcher](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/cpp/tensorrt_llm/kernels/customMoeRoutingKernels.cu#L248)
calls a [host helper](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/cpp/include/tensorrt_llm/common/cudaUtils.h#L147-L202)
that conditionally synchronizes the stream. Compare those helpers with
[task 8](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/NVIDIA_TensorRT-LLM/6818/e0/target.py#L130-L181).
The merged code initializes firstCall to true and guards the only assignment
with if (!firstCall). The task checks if (firstCall). This difference matters
for an explicit environment variable. Both omit the unconditional debug check
when NDEBUG is defined. The
[wheel builder](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/scripts/build_wheel.py#L876-L882)
defaults to Release and [passes this to CMake](https://github.com/NVIDIA/TensorRT-LLM/blob/c7269ea93a473ed016904179d0592eba73a42d13/scripts/build_wheel.py#L629).

* Pin the five Git blobs. Test the default mapping in a minimal local CUDA
  CMake project. This establishes neither the final flags in an installed
  wheel nor the behavior of an end-to-end serving stack.
* Compile the two verbatim host predicates from each source, stubbing only
  the capture state. Exercise calls one and two in each fresh subprocess,
  with NDEBUG on or off and CUDA_LAUNCH_BLOCKING absent, 0 and 1. Treat
  these as tests of the explicit helper, independent of runtime behavior
  such as implicit blocking at 1. The GPU tests only use absent and 0.
* Hash the full unedited cuobjdump --dump-sass output from all three measured
  extensions. Verify that the control probes have identical CUDA source and
  match the binaries logged in the control build inventory. The two probes
  also expose the host predicate on a real CUDA stream. No profiler is used.
* Within each process and input, compare direct calls, replay and two cache
  preparations when available. Preserve the original, release-style, debug
  probe and A/A paired intervals. Report paired **probe to release** separately,
  since those variants have the same wrapper and differ in NDEBUG. Interleave
  within each path, never across independent processes. An elapsed interval
  around a host-synchronizing call can include an idle device.
