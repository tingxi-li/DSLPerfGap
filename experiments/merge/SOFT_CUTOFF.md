# K3a. One predicted launch corrected before timing

At FP32 width 12256 the first smoke check correctly observed a shared
kernel under the small-block intervention. The original static route label
reused the unmodified 1024-thread cutoff. It predicted the general kernel.
Going to 512 threads needs 64 instead of 128 bytes of reduction scratch.
A 49024-byte input plus 64 bytes now fits strictly below 49152. The source
guard changes outcome. The [original smoke](attempts/soft_cutoff) and
[first predicted labels](provenance/soft_cutoff/soft_grid.csv) are retained.

In [the revised grid](soft_grid.csv) a single descriptor changes from
general/512/64 to shared/512/49088. This pair changes both block size and
the chosen path. Use the forced general arms for a block-only interpretation.
Repeat both smoke tests with the same binaries and settings before timing.
The updated protocol seals the three files that supersede the original
program, prediction script and grid. No thresholds or samples changed.
