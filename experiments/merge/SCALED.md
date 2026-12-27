# CCCL #12763. Cross a test parameter with a benchmark size

This is a follow-up to RADIX.md, written after all three primary G passes.
The result at N = 2^20 in the controlled sweep was already known. All 208
developer dimensions passed the local direct gate. No actual signed
bit-window test in G was classified as harmed. The scaled cases below
are diagnostic, never an extra PR or a validation of a new prioritizer.

## Change the length in the original test

* Repeat the [bit-window test](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/test/catch2_test_device_radix_sort_keys.cu#L114-L162)
  at both revisions with fresh Catch2 seeds 28687, 97609 and 191021.
  In a second build, consume exactly the same length generator at the same
  location but replace its result by **1,048,576**, the second of the four
  public sizes. Include every signed I8 and I16 input. Keep code, fixtures,
  offsets, bit ranges, direction, generators and checks. Require byte-equal
  captures across PR revisions within a test build. Record the seed,
  observed input/output hashes and a comparison of the unscaled input to
  the equal-length prefix of the larger input. Never assume identity.
  This is a modified test, not the upstream CI run.
* Repeat the original and scaled cases for timing. Also take the larger
  input's prefix at the exact length and scratch offset of the original
  draw. Use the same enlarged test's offset for the prefix if offsets
  differ, reporting this explicitly. Use CUB's original size_t launcher.
  Compare each original window to a full-bit call on the exact same keys,
  including empty windows. The initial and enlarged cases must match the
  C2H references. Independently check all three lengths/sources using
  stable NumPy ordering. No CPU reference from another CUB implementation.
* On each cell interleave both code revisions, the separate first parent
  and merge, their full-key variants and A/A in the same randomized block,
  as in G. Use direct and CUDA Graph timing separately. Compare all 36
  cases, then the two preselected low-bit tests and the ascending I8
  2-bit case in particular. Each condition uses 31 pairs per process,
  three processes and the original G thresholds. Compare lengths with
  envelopes of simultaneous bounds, never by pairing blocks from different
  lengths. Keep the repeated original panel separate from G.

## Hold the sorted output fixed

* For an ascending sort, if all input integers are nonnegative and fit
  in b bits, sorting by any low-bit range at least b wide gives exactly
  the full signed order, including the order of ties. Test this separate
  hypothesis by keeping a single tensor and comparing different end_bit
  arguments. Require every output to be exactly equal to NumPy's stable
  ordering of the original keys. For key-value calls use the initial
  index of each key as its 32-bit value, including all ties.
* Test all published sizes up to 2^20, the default test length bound
  2^18 and two intermediate sizes 2^19 and 3 × 2^18. Use prefixes of the
  same random tensor across lengths. Use signed I8 keys in [0,32) with
  5, 6 and 8 requested bits, signed I16 keys in [0,256) with 8, 9 and
  16 bits. Include I32 controls over identical values with corresponding
  requests plus full width. Run key-only and 32-bit value cases. Use
  int32 counts, begin_bit=0 and unskewed scratch, under the build and
  calling conventions of G's controlled grid. Randomize case order.
* Capture static graph nodes and repeat direct and graph measurements.
  Interleave range choices and revisions within each cell as above.
  For I8 test if adding one bit eliminates a loss by increasing the
  work done on the **old** side. For I16 test whether the next bit
  instead increases work on the **new** side. Present measurement
  and launch counts on each revision separately. Identify the plus-one
  ratio of effects using paired blocks. No substitution of G for a null.

## Joint sensitivity

Use G's usual held bootstrap bounds, independent A/A check and absolute
change rule. For more conservative conclusions, form simultaneous
two-sided median intervals from 31 blocks over each reported new/old
comparison in this extension, the two revision pairs, both timers
and two held processes. Count range-specific terms, covering all 108 × 2
test contrasts (window/full), and 20 × 3 + 20 × 4 bounded contrasts,
before multiplying by pairs, timers, processes and tails. Require
replicated classifications on both revision pairs. Report the >2 µs
bootstrap floor as a separate sensitivity. Keep all failed checks.
