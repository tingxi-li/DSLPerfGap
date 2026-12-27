# Three forward changes in two more code bases

* Apply the title and history rule in REPLICATION.md. See replication.csv
  for each of ten decisions. The bitsandbytes #1949 title did not match.
  That comparison is outside the search sample. Frequency of changes missed
  by wording is unknown. Deduplicate over paths.
* [bitsandbytes #1746](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1746).
  Rebuild complete unmodified CMake libraries for sm80 in release mode.
  Use the public C entry point of the changed CUDA dequantizer with
  preallocated output, uncompressed FP32 scales and random packed bytes,
  verify all values against a PyTorch index and unpack formula. The
  [H100 stress figure](https://github.com/user-attachments/assets/6b336f7d-89fb-462d-9d85-f614475d8a3c)
  identifies five square NF4 sizes, but does not identify every parameter.
  Use FP16, block 64 and largest dimension as the primary development case.
  Report a separate multi-input gate on the five sizes. Other inputs include
  a different bit encoding, a repeated nibble, different block size, output
  type, and neighboring dimensions. Total lengths use whole storage tiles.
* [FLA #368](https://github.com/fla-org/flash-linear-attention/pull/368)
  changes two operators. Choose L2Norm, which has a new benchmark. The
  committed code creates a [B*T,D] tensor where D=2048/H. Use T=16384,
  B=16, H=16, BF16 as the large small-head probe. Test near row-count
  and per-head dispatch boundaries. [FLA #371](https://github.com/fla-org/flash-linear-attention/pull/371)
  changes normalization with groups. Use the unit-test geometry of B=2,
  T=512, total D=512, G=4 and FP32. This is a dimension match to a check
  with no speed requirement. Test grouped per-token normalization. The
  controlled width is features per group. Both PRs share repository history.
  Keep the original forward entry functions and Triton kernels, substitute
  imports used by autograd wrappers only. Verify public inference outputs
  with FP32 formulas and tolerances from HISTORY.md. Record exactness.
* These are separate holdouts. Same screen, gates, confirmation, strategy
  definitions and count budgets as in the earlier arms. Actual-order and
  context experiments already defined on the previous cohorts are unchanged.
  The same authentication and audit limitations apply. Number of additional
  changes is three regardless of experiments per PR.
