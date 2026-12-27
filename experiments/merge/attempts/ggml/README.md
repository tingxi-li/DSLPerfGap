# Build and workload inspection before A100 timings

The initial build used the installed CUDA headers. The merge version of
#18930 uses cuda::make_strided_iterator and cuda::make_counting_iterator,
absent there. The context destructor in #33137 needs a later internal-ops
object and cuBLASLt. See build-diagnostics.txt. Add these dependencies
and use the same pinned CCCL headers from the separate append build across
all 18 sides of this panel. The 19 earlier build stages are unaffected.
No competing toolchain timings were run. The run used for measurements
is recorded in results/ggml_build.csv.

A first grid included non-unit innermost strides to expose the fallback
in CUMSUM. Portability inspection and later #33576 showed this is outside
the common operator contract. No GPU measurements had been collected.
The earlier grid generator is preserved here. Replace those cells by
contiguous scans and use a separate build intervention for the fallback,
including the synchronization issue in #18448. See GGML.md. CPU-only
checks of generated references, prior to the correction, are not used
for any conclusions.
