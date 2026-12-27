# Reading the randomized orders in the 8K width experiment

The untimed preflight contains no timer schedules. On the first timed
file the parser failed while checking the ordering of the first block.
The capture function stores graphs in a freshly shuffled insertion order.
The timer re-shuffles that list, not the initial schedule of arms.
Preserve the original analysis files and use the independently regenerated
setup order as the input to every shuffle. Require the sample labels to
match that order, verify the corresponding warmup advancement, and reject
corrupted schedules. No changes to the producer, sample, graph, decision
threshold, resampling or outcome calculation. Keep the entire run.
