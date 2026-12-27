# Reading the Tile figure from the raw logs

From the extracted archive root, use Python 3.12.

~~~bash
python3 -I -S experiments/merge/check_tile.py
~~~

The [reader](check_tile.py) uses only the standard library. It first
derives all three panels from 21 compressed logs without reading
the published outcomes. It then checks the recovered numbers against
*ort_cells*, *rollback_cases* and *zoo_transport*. An assertion failure
requires investigation. The [first five standalone checks](SMALL.md)
cover the primary panel, the later grid and the GroupNorm trajectory.

## Panel A

Read 60 Tile settings for ONNX Runtime #11053 in each of three
processes. Recover 18 published and 16 held inputs from the recorded
flags. Require the pre/post correctness flags, checks for damaged inputs,
and balanced blocks of 31 graph timings with a duplicate parent. The
bootstrap median interval for these runs uses observations 11 and 21
after sorting the ratios. The reader takes these positions directly.
The point comes from all three process medians. Require both confirmation
intervals to lie above 1.20 to call an input a regression. Speedups on
the public panel use geometric means separately in each process.

## Panel B

At three widths near 1,024 recover the stored launch records for
the two forced assignments in the repair. Verify their grids, block
dimensions, input and output shapes and code paths. Read the median
of 31 timings per process and the median of those three values. The
input is FP32, shape 1 by 1 by L, with the middle dimension repeated
512 times. The assessment is conditional on these controlled kernels.

## Panel C

Read all 32 settings in the five model graphs, including T5 decoder
scoring with a single INT64 Tile. At batch four verify expansion to
4 by L by L and a separate local launch record for the three plotted
points. Use 21 matched forward timings per request, seven requests per
process and two confirmations after screening. Check the actual invocation
counts, exact output comparisons and duplicate baseline. Calculate the
two-sided percentile interval on the median of request ratios by summing
binomial probabilities exactly. Compare both the change and the repair
against the same original parent. Retain the larger envelope of both
intervals and use a 1% margin. The plotted values come from the mean of
the two confirmation medians. Repeated requests cannot be counted as
independent PRs.

The reader trusts the recorded input tags and observations. It does not
download source, recompile code, execute the models or independently
validate the mapping between upstream benchmarks and recorded tags. The
two operator and model examples use different tensors. The shared grid
pattern by itself cannot identify model effects. Panel C relies on the
full forward interventions.
