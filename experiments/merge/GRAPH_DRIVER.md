# K2b and K2c measurement amendment

In the first full-model smoke test, CUDA runtime node parameter queries
returned code 98 for a kernel in the graph. No speed observations were
collected. The initial process outputs and logs are in
[attempts/kdriver](attempts/kdriver) and the previous sources are in
[provenance/kdriver](provenance/kdriver).

Read the same CUDA graph nodes with the driver API, including the function
or kernel handle and its name. Use this API for every kernel in both studies.
The Python structure was checked against the installed CUDA 12.8 header
for all eight member offsets and its total size of 72 bytes. Require a
successful name lookup, keep the original graph count and signature
checks, and repeat all smoke tests. All changes happen outside timing.
No hardware counters, model inputs, optimization variants, test thresholds
or measurement schedules change. The new hashes in
[flat_driver_protocol.sha256](flat_driver_protocol.sha256) supersede the
files of the same names in the first timing protocols.
