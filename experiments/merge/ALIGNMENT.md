# Input and output alignment amendment

Recorded after the aborted vector control, before any matched-buffer run.
The main measurement never moves only one buffer and is unchanged.

* First attempt on 2026-12-24 at 22:04:07 UTC. In the controls worker
  for vLLM #20331, seed 90410, eight complete vector cells precede a
  misaligned address error in the first warmup group of the next graph
  capture. The shuffle reproduces those eight recorded cell IDs and all
  their capture orders. Next is index 54, FP16 4096 × 1024 symmetric,
  input offset 1, parent first. The failure was reported at synchronization
  before the next graph setup completed. The inferred first arm is not
  a device trace. The process exited. Retain the whole partial record
  under attempts/alignment (SHA-256
  20559e37640fb386aee015886e2a099a7485e12b397749f969d1c85a143e909a)
  outside results. Retain the script in provenance/vector0.
* In the [parent extraction](https://github.com/IBM/swe-kernel-bench/blob/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/vllm-project_vllm/20331/e0/source.py#L55-L91)
  and merged extraction, the common output pass advances both pointers
  by the scalar prefix derived from the input address, then stores 16
  INT8 values as an aligned vector. A contiguous input offset by one
  element and freshly allocated aligned output have different residues.
  A 15-element prefix aligns the input but gives an output offset of
  15 bytes modulo 16. Treat the eight input-only shifts as unsupported.
  Do not execute them again. No inference that the PR introduced this
  constraint. No timing, count or imputation for an unsupported case.
* Restart all three passes with the same 79 eligible original cells,
  logging every exclusion and randomizing order with 16 additional
  cases. In the added pairs use both original extension functions and
  the three read variants, supply the output buffer at the same offset
  in elements as the input, and assert matching residues before launch.
  Compare offsets 0 and 1 using identical inputs, the same graph harness
  and the same preallocated buffer semantics within this intervention.
  Report as matched_output, separately from the original graph cells.
  Both address changes can affect the common write. This control cannot
  isolate the independent effect of displacing only the read.
