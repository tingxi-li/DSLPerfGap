# Process launch for the fresh-order and context replications

Before either set of production runs, replace the repeated Python and
PyTorch import with Python 3.12 multiprocessing's forkserver start method.
See [PyTorch 2.8 multiprocessing notes](https://docs.pytorch.org/docs/2.8/notes/multiprocessing.html#cuda-in-multiprocessing).
This reduces process startup outside timed regions over 1,449 workers.
The original launchers are in provenance/worker0.

* The server preloads only the CPU-side library imports in cpu_start.py.
  Require a single thread, no CUDA initialization or bad fork state and
  no open NVIDIA devices. Repeat those guards in every worker before
  entering the original worker function. Record both process IDs on
  stdout. Run the CPU-only self-check with python -m experiments.merge.fresh
  in the measurement environment (including OPENBLAS_NUM_THREADS=1).
* Every case list still gets its own process, fresh CUDA context and
  original seeds, checked against its exact predeclared schedule. Wait for
  the process to exit before starting the next. No overlap and no reuse of
  model, input, tuning or allocator state between workers. Disk caches
  follow the same settings as before. The server never imports benchmark
  implementations or executes a worker. Direct --worker invocations still
  support diagnosing isolated failures.
* No changes to timed code, test counts, policy order, repetitions, costs,
  preselected cases, compilation flags, source or filters. Full controller
  time includes process startup and teardown. The order study's first input
  remains uncharged. Neither study estimates startup or independent builds.
