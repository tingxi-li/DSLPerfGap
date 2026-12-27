# Measuring the effect of the binding's explicit device property reads

A follow-up to [the framework study](FRAMEWORK_EXEC.md). Some direct
invocations took several milliseconds for operations with replay times of
a few microseconds. This affected both sides of some pairs and one side
of others. Do not interpret these direct timings as historical upstream
latency, even when changes affect the same launch metadata. The primary
comparison uses graph replay.

Test all 37 changes that passed the original validity checks, including all
846 anchor, held and additional examples. Keep the pinned toolkit,
dependencies, Git files and compiler options. Build a second copy of each
binding. Before modifying it, regenerate the original translation unit
and compare its hash with the pinned manifest. Change only explicit
cudaGetDeviceProperties calls in each generated unit, on the host.
Read the device description on every request in one mode and serve a
saved copy for that same device in another. Use the same binary and
the same tensors for both modes. Use one calling thread. Outside timing,
count explicit calls on both sides and both modes, recheck correctness,
compare captured launch descriptors with the unmodified binding and
recheck the copied schedule. Calls in other libraries are outside this
counter. No hardware performance counter is needed.

Time the two modes of all three arms as six randomly interleaved host
submissions on identical inputs, using the original event benchmark with
eviction before each start. Use 31 matched blocks in each of three new
processes with fresh value seeds. Add an untimed pass. Report original,
counting and cached paths. Keep unequal query counts, equal positive
counts and zero counts separate. Report loss of apparent effects and
remaining effects on their original inputs. Endpoints capture any idle
time between GPU events, including waiting for host submission. The effect
of changing this call site can depend on previously enqueued work. It
does not estimate isolated host API latency or kernel throughput.

Use the same primary gates as in the framework study on each direct
mode, require all 17 core examples for admission, and give the
intersection of losses with graph replay. Use the same simultaneous
sensitivity with 900 possible examples and two counted modes. This is
a sensitivity analysis. Do not substitute these results for the original
observations and do not use them in the original policy comparisons.

Build via experiments.merge.fw_variant --kind properties --jobs 4.
Run experiments.merge.properties with the same group and run arguments
as the framework module. Smoke mode uses --smoke and a separate --out.

Preflight amendment before any timing. In the first untimed example
(#9373) NVCC encoded different private namespace identifiers in the two
builds. The original comparison failed before timing. Preserve the
failure in attempts/props0. Store every launch list and compare raw
names and geometry between the measured modes. Only when comparing
with the separately built original, mask the NVCC-generated translation
unit token under 44_GLOBAL__N__. Retain all other kernel name bytes,
launch shapes, multiplicities, and shared memory.

Second preflight amendment, still before any timing. #76890 calls
GetDevicePropImpl to initialize a function-local static on its first
use. Preserve this preflight in attempts/props1. Record the count
from one initial lookup call per arm and input before checking steady
counts. Continue to require identical steady counts between ordinary
and captured calls, lookup versus copy, and both old denominators.
