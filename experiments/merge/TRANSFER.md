# Linking a PR to the same site in three contexts

Post hoc synthesis of the seven BASELINES.md panels. We saw the primary data
and many confirmation results before this analysis. All 281 settings. No
new timings, sampling, causal attribution to a launch feature, or inference
about the distribution of future PRs. These are dependent measurements of
purposively chosen model workloads. Preserve sources and PRs separately.
In particular #16828 uses the released implementations and again the Git
implementations with real cache writes. Retain #4733 as diagnostic.

1. Link by change and source to the A/B/C/E study. Preserve development
   gain, admission and held-out losses as properties of that study. The
   operator in the model has its own contract, e.g. FP32 rather than FP16,
   real KV history, or one index instead of two. Do not use a new setting to
   change the PR denominator or to declare an RQ1 miss.
2. Select **one** matched local input per model setting, without searching
   for the worst input. For SITES use the first invocation and its actual
   first tensor. For attention use layer 0 with updates, for LM the middle
   site that supplied the isolated input, for AWQ the first dequantization
   matrix. If dequantization is bypassed, treat the isolated result as
   counterfactual and exclude the setting from linkage counts. For Top-P
   and real lookup use the only site. Scope one is identical to scope all
   for these. Use the 256 MiB preparation in all cases. The same input can
   trigger different work in the surrounding application.
3. For each local comparison retain the original 1.10 gain and >1.20 loss
   criteria on the two confirmations. Check numerical validity in all
   processes. Where an old duplicate was measured locally, require it to
   pass, repeat both intervals with this denominator and require agreement.
   Flag local instability if either held-out old duplicate moves by a
   factor >1.05 and at least 2 microseconds. Attention has no duplicate at
   the isolated site. Show a further sensitivity requiring a 2 microsecond
   difference for the local gain or loss in both confirmations. Do not
   require such a floor to check deployment.
4. Match the site identity in the full forward, first with just that site
   switched and then all eligible sites. Apply the ±1% band, numeric and
   A/A requirements of BASELINES.md. Require valid primary comparisons
   including screening and agreement across both denominators. Report
   sensitivity requiring the same decision at every held-out request.
   Restrict matched counts to active sites and valid stable measurements in
   all three contexts. Keep invalid, unstable, unresolved and bypass cases.
5. Define dilution narrowly as a local certified gain or loss but an entire
   single-site forward bounded within ±1%. A bounded single site may also
   accumulate. For accumulation require a bounded single-site forward, a
   material all-site forward **and** an incremental cost or saving exceeding
   one percentage point in the direction of the latter. Estimate the
   increment directly as (all minus single) over all-old within 11 paired
   blocks. Request medians and conditional 95% intervals follow SITES.md.
   Use both denominators and both held-out processes. Distinguish growth
   aligned with a large local effect from growth without one. Count a
   single-to-all reversal only for opposite material effects, separately from
   a local-to-all reversal. These outcomes can overlap. The definitions
   characterize the measured contexts, not all possible forms of attenuation
   or conditional execution.
