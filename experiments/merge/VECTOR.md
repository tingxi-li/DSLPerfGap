# INT8 reduction work and timing

Descriptive analysis of the completed CONTROLS.md and ALIGNMENT.md
intervention on the two [released functions](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/vllm-project_vllm/20331/e0).
The new read helper is in target.py, lines 122–175. Its implementation
uses a scalar prefix P followed by V vectors of W elements and a scalar
tail R. The row length is P+VW+R. Each of these three loops distributes
its iterations to lanes starting at thread 0 with blockDim.x stride.
Hence min(blockDim.x, max(P,V,R)) distinct threads load at least one
element during this reduction pass. Account for the actual input pointer
residue at the start of every row. The row block has min(width,256) threads.
The old scalar read and W=1 are separate binaries. All variants have the
same quantizing write code. The 16-element read at full alignment and
a multiple of 16 has a separate fast path with P=R=0.

* Verify every cell, precision, displacement, seed, exclusion and exact
  output including scales. Generate vector_threads.csv for each binary.
  Register allocation and shared storage are static properties per kernel.
  The number of threads that read input does not describe how many
  participate in block reduction, executed instructions, actual occupancy,
  bandwidth or memory transactions.
* Use the existing paired intervals, and show sensitivity to accepting
  only cases with A/A in (1/1.05,1.05) or less than 2 µs absolute median
  difference in every pass. Show pass 1 and 2 confirmation, including
  upper endpoints under 1.20 after the intervention for each confirmed
  loss. The endpoints are descriptive over a selected grid. The rerun
  of vector process 0 finished after processes 1 and 2. It supplies no
  new independent population or selection evidence.
* Same values across the two paired displacements of both allocations.
  The displacements of the input and output cannot be separated here.
  Precision branches use their own fixed tensors. This is a functional
  workload comparison, not a conversion test that holds values constant.
