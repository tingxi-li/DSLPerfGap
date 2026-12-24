# Which part of paged attention changed?

The first mixed-batch and TinyLlama tests have already been observed.
This is a selected mechanism study. The two extracted kernels consume
different physical KV layouts. An old/new comparison cannot attribute a
loss to one piece alone. Use the existing, explicit stride parameters to
make either implementation consume buffers in alternative layouts where
possible. No kernel edits or cache repacking in the timed interval.

* Repeat the sixteen mixed-batch interventions in PAGED.md. For the old
  code, cross legacy and new storage of K and V independently. For the new
  code, use the new K with either V layout. Compare the old and new
  algorithms on the very same new KV allocation. Check view storage
  addresses, numerical error versus dense FP32 and exact agreement with
  the original layout of the same kernel. At query lengths (1,1,1), also
  increase just the launch upper bound to 2 with the old code. This adds
  a context launch whose programs should exit early. Observe whether its
  cost alone accounts for the change from (1,1,1) to (1,1,2).
* Use the same pretrained TinyLlama configuration and 16 fresh documents
  from Multi-News in the already pinned LongBench archive. Sort by ID,
  retain contexts with >=2048 TinyLlama tokens, take two groups of eight.
  At 512 and 2048 total tokens use a suffix of 1, 2 and 128 tokens. The
  one-token to two-token transition is a new test in a single request.
  Use the original model with native SDPA and ordinary cached inference
  to establish the reference. Include an SDPA timing control that updates
  a preallocated contiguous cache in place. It has no paging or allocation
  obligations. This describes a separate single-request alternative.
* At layer 11, check attention on captured Q and the actual logical KV
  prefix, then time only the reads. Time the full model with one layout
  policy for all layers, including K and V writes. Include the old A/A
  capture, each of the six paged combinations and dense SDPA. Apply the
  original relative error budgets and report agreement within the same
  algorithm separately. No selection based on validation timings.
* Use two new seeds, the same per-request pairing, 31 blocks for fixed
  synthetic cases, 21 for captured attention after 256 MiB preparation,
  and 11 for complete forwards. Use two independent runs and the same 1%
  and A/A checks as previously. Timing changes with fixed layout can still
  reflect dispatch, launch count and address arithmetic. Static strides
  and memory transactions are not interchangeable evidence.
