04:59 UTC on 2026-12-25. The unmodified project runner emitted 527
ordinary TOP_K records plus six cases from test_top_k_inf. Both backends
were built with the same merged test file. The pre-measurement text parser
rejected the suffix ",inf=1" on the first such record. Accept exactly that
additional suffix, mark every record with an inf flag and disallow it for
perf. test_topk now checks both positive and negative examples. No code
on the measurement path, admission rule or workload changed. The original
postprocessor is kept here with its digest in topk0_protocol.sha256.
