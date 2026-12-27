# K4b. Initial trace correction

All three first preflights raised a KeyError on the initial stock trace
before graph capture. A hook tried to read set membership on its freshly
created record before all layers were known. Use the already frozen CPU
site membership after checking every field of the live site against it.
Recompute membership from the complete live sequence and require the
original full equality at the end of the trace. No changes to the
requests or analysis. See attempts/guard_focus and provenance/guard_focus.
