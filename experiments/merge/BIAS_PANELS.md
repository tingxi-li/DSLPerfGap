# Classifier commissioning amendment

After the 48 local measurement processes and before **any** timed
whole-classifier observation, the 11-graph preflight ran out of device
memory for g02n with FP32 and 16 images. The original graph captures
had separate private pools. About 34.35 GiB was held in those pools on
failure. The original protocol, runner and the incomplete record are in
bias0_protocol.sha256, provenance/bias0 and attempts/bias_full_oom.
Commissioning results are excluded. No model, precision, batch size,
assignment or request was removed.

For every classifier split the 11 alternatives into two independently
captured panels of seven. Both contain a parent, its duplicate and the
merge. Each graph still has its own private pool. Release the graphs
between panels. Use the same request groups and the same order within
each panel. Randomize panel order within a setting, and use fresh
randomized arm orders within every paired block. Preserve the 21
blocks per image group. Recommission the complete panel before timing.

- The scope panel includes the three references, native, first, rest
  and grid. Use this panel alone for the primary historical comparison,
  first versus rest, grid, native, forecasting and warning transfer.
- The choice panel includes the three references, narrow, screen,
  frequent and positive. Use it for these four alternatives. Require
  all four historic comparisons and the A/A check **within the same
  panel**. Preserve the repeated old, AA and merge results as a
  diagnostic, never pool them as extra groups. Check all prediction
  and input hashes across panels.
