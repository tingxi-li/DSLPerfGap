# Check the same CUDA compilation in an empty build directory

A post-hoc reproducibility check on a second local **build**. No change
of toolkit, driver or compiler and no extra A100 timing observations.
Both directories share the hardware stack, Python packages and cached
input repositories and files. The rehearsal starts with no native
extensions in its cache and an isolated local source copy. Use the same
CPU build helpers with CUDA_VISIBLE_DEVICES empty.

For the 53 A tasks with explicit native prebuilds, enumerate the .so
libraries after build.py. Match by the exact relative path. Omit the
five controlled variants built later for #6818 and #20331. Do not include
dynamically compiled Triton or Inductor implementations. Save binary and
host .text hashes. For each embedded cubin (cuobjdump --extract-elf all),
record every nonempty executable ELF64 program-bits section, its size,
architecture, symbol digest and digest of the actual code bytes in
order. Check counts, ordered lists of sizes and digests, and a separate
order-insensitive multiset within each library. Preserve repeated
sections and libraries with no device code. No binaries are distributed.
The offline command checks the paired manifests, without requiring CUDA.

~~~bash
# To regenerate the two input manifests use the measurement cache in
# MERGE_CACHE and the separate empty-cache build as the second argument.
CUDA_VISIBLE_DEVICES='' python -m experiments.merge.clean_code --clean "$REHEARSAL_CACHE"
# To compare the provided manifests only
python -m experiments.merge.verify --stage rebuild
~~~

Use the first command on a fresh measurement copy. Existing manifests
are protected against accidental overwrites. To inspect another build
choose a separate new --root directory for the manifests and --dest for
the summary. Some internal names can contain path-dependent fragments.
Equal device text does not establish identical symbol names, ELF metadata,
data sections, host behavior, runtime path, timing, or numerical results.
No hardware counters are involved. The raw files are clean_code.csv and
clean_sizes.csv under results.
