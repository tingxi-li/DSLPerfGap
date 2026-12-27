# Check the other native build products

Extend [the A build check](REBUILD.md) to all shared libraries from a
clean rehearsal of the 21 ordered stages in prepare.py, plus four host
guard executables and the four historical CUB test fixtures used by
RADIX.md. Enumerate from the second, isolated cache. Look up that same
relative path in the measurement cache. Include experimental controls and
diagnostic libraries. Do not pull in libraries from discarded prototype
builds or bnb_alias links to existing libraries. Ignore check binaries
from CMake compiler detection. Every tracked executable and library
is a separate file, including repeated code and paths that may never
be hit in a measurement. No dynamic coverage claim.

The A products are already archived. Supplement their two manifests
with extended_code.csv and extended_sizes.csv. Each of the four CUB test
executables has an extra SM52 ELF image with **no** nonempty executable
sections. Require that condition explicitly and record it in link52.
All nonempty device text used in the comparison must be SM80. Match in
cuobjdump output filename order then ELF section order within a file, with
the same sizes, bytes and optional symbol checks as REBUILD.md. Host .text
and whole-file equality remain separate. These aggregates are device
code comparisons within matched build products. They do not validate
runtime addresses, graphs, kernels reached at runtime, the performance
of another environment or equivalence of independently built host code.

Run after clean_code --clean and the full clean CPU build with
CUDA_VISIBLE_DEVICES empty. Use the same two cache directories.

~~~bash
python -m experiments.merge.clean_extended --clean "$REHEARSAL_CACHE"
python -m experiments.merge.verify --stage rebuild
~~~
