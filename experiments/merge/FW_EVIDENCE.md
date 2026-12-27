# Public numerical evidence for the two-framework extension

The basis for comparison is the pair of published timings in the
developer's own table. Transcription followed the workstation runs.
The PRs, grouping, selected shapes, flags and held inputs precede these
measurements. See [the grid](FRAMEWORK_EXEC.md) and
[the original mapping](framework_sources.csv). Do not search the
remaining evidence types for numeric positive results.

[The ledger](fw_public_numbers.csv) follows the public index of each
change. Six Markdown tables (32 rows) and five images (58 rows)
cover 90 public examples in 11 Paddle PRs. The review unit is one PR.
Where present, use Paddle's original and optimized columns. Ignore
comparisons to another library and rounded percentage columns. Ratios
use times in the same units as printed. Unspecified or truncated units
are not inferred. For #51131 the first table prints the optimized value
before the original. For #77098 use only the forward figure. On #78409
use displayed A100 FP32 examples supported by both implementations, with
1 < k < width / 4. This leaves out other precision and hardware
combinations and the cases outside the selected path. Do not call this
all of the PR's results. Some graphs use flattened leading dimensions.

Take old over new. Use 1.10 as the speedup threshold. For the comparison
to earlier mapped examples, use geometric mean speedup at least 1.10 with
no individual new-over-old ratio above 1.20, both on the published rows
and in process zero of our own graph replay for those rows. Also report
the geometric mean alone and the stricter requirement of 1.10 or better
on every matched example, with repeated and simultaneous checks.
A panel with invalid held tests cannot establish transfer. Paired
evidence at original dimensions does not in itself imply the same inputs,
path, precision settings, clock policy, measurement granularity, revision,
or conditions in upstream CI. #40941 used a V100 in the original report.

The output references the pinned body SHA-256 from
[the records](framework_records.csv) or the SHA-256 and URL in
[the image list](framework_images.csv). Verify tables and figure
identities with experiments.merge.fw_evidence --sources DIR if DIR
contains fmeta and fpic. A visual transcription is still needed for the
numbers in figures. This optional step does not re-fetch mutable sources.
