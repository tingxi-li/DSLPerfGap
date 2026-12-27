# Does the finding depend on reusing the pilot projects?

This is a post hoc sensitivity check, after inspecting counts by project,
collection and the exclusions below. It responds to the concern that the
two motivating failures or their repositories could drive the observation.
Preserve the [main ledger](RESULT_INDEX.md), including the pre-existing
deduplication of vLLM #20331. Never put its second copy back into a
denominator after deleting the first.

Use the 32 **completed** pilot comparisons in
[the bridge](BRIDGE.md). Identify the repositories from those original
URLs, including those for which *none* of the original tests survived the
inference and comparability filters. The two incomplete entries in the
pilot log are not in these 32. Use the lowercased owner/repository path
and the owner namespace for two levels of grouping. In particular,
pytorch/ao and pytorch/pytorch have distinct paths but share their
namespace. Account names or numeric IDs are not needed. As in
[the account audit](ACCOUNTS.md), a local submitting-account group is
only an equality label.

1. Remove the two motivating PRs, Liger #1112 and vLLM #16828.
2. Separately remove all original pilot URLs, then all PRs in those
   repositories.
3. Remove the whole A extraction frame, retaining only the primary Git
   comparisons. Within those rows exclude the pilot repositories, then
   the broader set of pilot owner namespaces instead. This checks one
   external dependency of the sample. It does not establish independence
   between different projects or rule out copies of an implementation.
4. Within the two restricted Git sets, also remove each remaining
   repository in turn. Report every deletion including projects with no
   admissions. These are different review lists, with different mixes of
   operators, PRs, test sizes and source adapters.

For each slice count attempted, comparable, admitted and confirmed URLs.
Check held inputs as well. Preserve the 1.10 development and 1.20
regression criteria, plus the original 2 µs, simultaneous relative and
simultaneous dual-margin flags. Keep the original multiplicity correction
even for the smallest subset. Never recompute a gate using fewer tests.
Retain all excluded rows in the URL inventory. No estimate of a general
incidence rate or original CI performance is intended.
