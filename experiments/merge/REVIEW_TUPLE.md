# D2 offline reader correction

The first attempt to reduce all three processes stopped at the count
assertion for 15 checks per setting. graph_report.by uses tuples even
for a single key. Read status[name,] in review_fix_report.summarize to
address the existing (case,) entry. The original reader looked up an
empty list using a string. The original source is archived in
provenance/d2_tuple. Keep all counts, cases, margins and rules unchanged.
