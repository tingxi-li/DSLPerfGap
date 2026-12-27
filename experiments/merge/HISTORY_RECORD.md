# D4 preflight correction

The first untimed run stopped in the partial-output check of the first
case. The helper accepted parameters in a different order from both of
its call sites. Retain the attempt and original source. Reorder the
formal arguments to match both calls. Restart preflight with the original
cases, kernels, inputs, numerical and performance criteria.
