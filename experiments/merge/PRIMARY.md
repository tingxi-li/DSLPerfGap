# A100 timing audit

This subset verifies the primary regression and aggregation numbers on
one A100-SXM4-40GB. It contains 451 original compressed JSON-lines files,
the three CSVs below, two Python readers and their documentation.
Keep the directory structure. Run the two readers from the archive root
with Python 3.12 on Linux. Neither imports the project, GPU libraries,
third-party packages or remote services.

~~~bash
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_retention.py
~~~

In the archive, run **sha256sum --quiet -c FILES.sha256** to check file
contents against the included manifest. This detects accidental changes.

## What can be verified

1. [Change index](results/tables/change_index.csv). The URL identifies
   one landed PR. There are 174, including ten excluded from timing
   comparisons. An E replication of a PR in A is visible in the input
   ledger. Retain A when counting unique changes. Gate decisions on all
   three processes are checked, including E's extra worst-case criterion.
2. [Workload index](results/tables/workload_index.csv). Identify a case by
   *frame, identifier, index*. The *log0*, *log1* and *log2* paths are
   relative to *results/*. One file can contain several PRs or many
   measurement modes. Match the identifier, input and timed phase as in
   the reader. Keep *selected=1* and *eligible=1* for the 6,648 paired
   measurement series. Keep *in_denominator=1* to count the 1,533 held
   inputs of 125 admitted changes. Blanks on excluded rows supply no
   evidence of speed. Historical inputs need not be equally frequent.
3. [Performance bounds and alternative decisions](results/tables/retention_changes.csv).
   Keep *method=ordinary* for one row per admitted PR. The *joint*
   sensitivity uses both tails of paired ratios. The *both* sensitivity
   also requires agreement against the second parent in the 39 later
   admissions. Never sum the three methods. On all held inputs of one
   PR, *mean0* and *sum0* give process-zero speedups, respectively the
   inverted geometric mean of paired median ratios and the sum of old
   marginal medians divided by the sum of new ones. *worst0* is the
   largest paired median new/old ratio. *first* is its input index.
   This is a retrospective comparison on a fully measured list.

## What counts as evidence

The [first reader](recheck.py) reconstructs 206,088 matched time pairs.
Each block pairs old and new latencies before computing ratios. Process
0 admits a PR at 1.10× development speedup and screens other inputs.
A confirmed loss needs the same input's 95% lower ratio endpoint above
1.20 in **both** processes 1 and 2. The [rank calculation](RECHECK.md)
uses exact finite bootstrap probabilities. E additionally requires a
maximum development ratio of 1.20. The expected counts are 18/125 PRs
and 38/1,533 held inputs. The more conservative check on ratio and
microseconds gives 17/125 and 37/1,533.

The [second reader](check_retention.py) uses exact products of the
recovered machine ratios for comparing the geometric mean with 1.10.
It verifies all 289 method-specific PR records. Of 99 PRs that would
also pass the held-list mean requirement, seven have a confirmed loss.
For a fixed input, *gate*, *parent* and *ceiling* compare the ratio
with 1/1.10, 1 and 1.20. A PR is supported if every upper endpoint is
at or below the threshold. A contradiction needs a single input whose
lower endpoints all exceed it. Others are undecided. L and U are the
largest across inputs of the minimum lower and maximum upper endpoint,
respectively. *index_L* and *index_U* identify the attaining inputs.
The joint ratio sensitivity budgets both tails and both confirmations
on 2,170 planned cases and the 52 × 16 duplicate-parent contrasts.
The order limits are 4th and 28th of 31, conditional on independent
blocks within a process. Inverting the geometric mean of upper endpoints
within each process and taking the minimum gives *geo_low*. Five PRs
still have *geo_low* ≥ 1.10 and L > 1.20 simultaneously.

## Scope

The readers take the supplied sample, exclusion, numerical validity,
mode and input assignments as given. The full archive supplies code,
recorded checks, protocols, raw model comparisons and the complete
table verifier. These logs are observations from deliberately selected
inputs on one machine. Admission is a research replay. A landed PR need
not have passed the same tests upstream. Do not infer deployment frequency
or a population regression rate from these counts.

Frame A uses adapted task metadata from
[IBM SWE-Kernel-Bench](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Upstream PR URLs and landed revisions are in the change index.
