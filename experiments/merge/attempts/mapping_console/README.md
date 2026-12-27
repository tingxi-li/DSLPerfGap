The transfer preflight and timing logs correspond to bags_suite and segments_suite,
in that order, each pair in one locked.sh invocation. The map logs cover the
four separate implementations in mapping_suite. The preflight deliberately
tests whether consumed invalid indices trigger warnings. See BAGS.md and
MAPPING.md for the validity rules. The hardware permits graphics clock locking
but rejects memory locking. Use the clocks and other-process checks in every
JSONL log to audit the realized 1,215 MHz clocks. Nothing here is used to infer
either measured time or thread activity.
