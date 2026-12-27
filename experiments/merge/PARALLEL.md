# Why can fewer iterations take longer?

Explanatory after two passes of DISTRIBUTION.md. The small 16-program
result was already visible. The new tests contribute zero extra PRs.
[FlagGems #12859](https://github.com/flagos-ai/FlagGems/pull/12859)
uses a [single pass](https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/src/flag_gems/ops/any.py#L150-L254)
with early exit once an entire group of outputs has resolved. For a
non-inner dimension call of shape [O,N,I] it uses O × ceil(I/BI)
programs, at most 128 columns each, and for I=128 advances 16 rows
per loop. There are only two programs at [4097,256], axis zero. One
unresolved column can keep its whole program active.

## Fixed tensor, change the reduction tree

Use the three affected B cases (indices 8, 9 and 11) and the development
case (index 0, an already fast row path). In addition to capturing both
original calls, invoke the **same** merged any_dim twice. View the
reduced dimension as [parts,N/parts], reduce the within-part dimension,
then reduce the parts. Require a shared input pointer without padding,
no transpose and no kernel code edits. Time both calls including the
intermediate write and read. The number of first-stage programs changes
along with loop length, temporary storage and the extra launch.

* Use all proper nontrivial factors of 4097 (17,241) and 511 (7,73).
  At 1024 test 2 through 256 by powers of two. At 4096 on the row path
  keep 2,4,8 with outer×parts ≤65535. No tuning or selection of a best
  value. This is a probe of an alternative grouping, with no claim of
  a portable fix. Predict more benefit at [4097,256] than at [4096,4096]
  axis one. The latter has many independent programs to start with.
* For each case generate the same 31 seeds per run as the main B screen.
  FP16 Bernoulli 0.69/N. Capture first, then change inputs at every paired
  block. Compare every arm to torch.any on the first ten input batches.
  Each invocation follows a 256 MiB scratch touch. Report A/A of the
  current implementation. Three processes. Compare each alternative
  separately against the parent and the merged version. CUDA graphs omit
  host dispatch, differing from the primary screen.

## Fixed distribution of hits, change grouping

Pair packed and dispersed in a single random order per timing block
on two equal-sized allocations. One decisive value per output, 1/8
late, same hit positions as a multiset, all-true output. Use N=1024
with O=16,64,104,108,112,216,432,864,1728. Repeat at N=4096 with
O=16,108,432 and N=16384 with O=16,108. Fixed I=128. Increasing O
also increases the number of elements. The target is the same-shape
packed vs dispersed contrast within each O. A longer sweep checks how
this contrast changes with the number of independent programs.

* Packed has ceil(O/8) long programs and O−ceil(O/8) short ones.
  Dispersed has O long programs. Predict identical **longest** paths
  (N/16 steps), different total work. The two placements use the
  same input size and access geometry. A decrease in total loop steps
  need not reduce time when only a few programs run. Check whether
  the packed/dispersed ratio drops for larger O. Never interpret the
  number of SMs as the actual number of resident or active programs.
* Include the original pair, duplicate merged version, the break and
  mask interventions in DISTRIBUTION.md, and the two-stage variant with
  eight parts. Pair across variants and layouts with both pre-event
  regimes. Check exact booleans. Three processes, 31 blocks. Compare
  every case in both confirmation processes with 95% paired bootstrap
  intervals. Report the >1.20 and ≥1.10× criteria and A/A sensitivity
  (under 2 µs absolute or inside [1/1.05,1.05]). Retain nulls.
