# Replay a one-test-per-shape decision in the Swin subset

The previous activation timings informed the diagnosis and choice of
these architectures. Use the new isolated timings to check the diagnosis.
The outcome of the new interventions and new images is unknown at design.
Do not present this as independent validation of a new selection rule.

Keep only **native** inputs in [SHIFT](SHIFT.md) for this analysis.
The same shape is a given historical PR, precision and pair of row and
column counts. Group across models following the fixed inventory. Within
each PR and precision there are 24 shapes over 144 calls. Sixteen shapes
have both shifted and plain positions, and eight have only plain calls.
Before knowing SHIFT timings, we verified that every shape with a shifted
call has a plain first position, a shifted second, and a shifted last.
The structure can make an apparently semantic rule redundant.

One test per shape. Compare first, last, earliest shifted if any (first
otherwise), second if present (first otherwise), and exact uniform draw
over positions. Test positional choices fixed in the CSV order, with no
timing or validation filtering. Count shape groups in which at least one
native position confirms a slowdown greater than 20%. Report how many
such groups would be found by requiring an alarm and confirmation at
the same selected position. Separately count the number of PR-precision
units in which at least one such group would be found. For uniform
sampling use the product of miss probabilities for independent draws
between shapes. This independence is imposed for the draw process, not
assumed for labels. Report unconfirmed alarms. Failed attempts use a
slot. A group with no confirmed loss and invalid timing or validation
remains unknown. Show each PR and the totals across four. No latency
budget equivalence or deployment cost claim. Show the cold and immediate
repeat regimes separately. This check never uses altered penalties.
