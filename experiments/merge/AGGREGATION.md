# Offline aggregation scope

A clean rebuild on 25 December exposed a shared count dictionary that grew
when the separate VMoBA and bitsandbytes case studies were added. Two
earlier aggregations iterate that dictionary. The rebuild halted at VMoBA
before writing the baseline tables. Restore the original seven studies
and 281 settings for those aggregations. Retain both later study sizes
in a separate dictionary for checking individual graph studies. The two
earlier files are in provenance/graph0 and provenance/graph1. No change
to timings, eligibility, thresholds, confidence intervals or earlier
published values. Compare to the earlier CSV bytes in the offline check.
