# What if timings move together?

Post hoc robustness analysis of A–D followed by a separate check on F.
All A–D results and per-run counts for confirmed losses were visible.
Keep PRs, the original admission, full numerical checks, durations and
held-out answers unchanged.

* Count paired ratios above 1.20 in each confirmation. For the frozen
  31-pair bootstrap scheme, the lower 2.5% endpoint is exactly the 11th
  order statistic (verified from the sampled median ranks). A confirmation
  therefore needs 21 of 31 above the threshold. With v above it takes
  v−20 replacements to overturn that decision if v≥21. The ordinary
  median requires 16, so overturning that decision takes v−15. These
  deterministic counts hold for the recorded observations regardless of
  serial dependence. They do not make an interval valid under dependence.
  A sufficiently large subset also guarantees the median direction. With
  b observed exceptions, any subset of 2b+1 or more observations must
  retain a strict majority, regardless of ordering or which pairs are
  deleted. Check all three consecutive chunks of size 10,10,11 as well.
  The unit remains the input in each independent process. A PR can have
  several such inputs. A process failure or a changed environment is not
  bounded by this argument.
* With eligibility fixed, apply the original >1.20 alarm to each held
  input's **first** 1,3,5,7,11,15,21 and 31 pass-0 pairs. Keep the labels
  from passes 1 and 2, never shorten their confirmation. Check absolute
  +2 µs as a separate filter on alarms without changing the reference.
  Exhaust each grid, without early stopping. Report both an alarm on a
  non-confirmed input and a PR-level false alarm (a PR with a flag and
  no confirmed failing input). A confirmation anywhere and a warning
  anywhere on one PR can refer to different inputs.
* For prefixes below 10 this is a timing diagnostic using existing records
  with all original checks retained. A short measurement alone cannot
  certify numerical agreement and it yields no estimate of actual wall
  time saved. REPETITIONS.md uses a separate equal-call budget with at
  least 14 measured pairs. There is no claim of a universal sample size.
