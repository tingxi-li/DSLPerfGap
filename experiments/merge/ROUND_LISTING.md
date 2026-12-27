# What the executable can and cannot show

This inspection supplements [the numerator intervention](SOFT_ROUND.md).
It was added after the common binary builds, before the timed runs.
Each of the six normalized SASS listings in results/fw_round_listing.csv
matches the SHA-256 recorded at build time in results/fw_round_code.csv.
Its hash covers every included instruction line, including the encoded
word printed on the same line, joined by newlines with no trailing newline.
Rebuild with the same nvcc and cuobjdump. The A100 machine code may
change with the toolkit or target. The ordinary timing verifier only
requires the archived text.

For each FCHK, record the predicate and inputs. In a short contiguous
region look for a negated predicate branch to an address after a CALL,
with no intervening predicate producer or jump. Require an actual
instruction at the destination. Retain each location, target and call.
The pattern occurs in both original merges and both variants that
divide. The two variants using explicitly rounded reciprocals still
have a CALL in the listing but lack this FCHK pattern. This pattern is
descriptive and specific to these binaries. It establishes a possible
path around an out-of-line call. It does not count executed branches,
identify which lanes took the path or attribute a measured duration
to any individual instruction.

On the original build host `python -m experiments.merge.round_listing
--capture` saves the six listings. In an audit copy use
`python -m experiments.merge.round_listing` to regenerate the static
tables. The full raw timing audit also performs that step.
