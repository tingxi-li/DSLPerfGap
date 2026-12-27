# O2 preflight clarification

The first untimed preflight ran all configurations. Its offline reader
expected a namespaced symbol such as the one in the PyG bridge. The
two isolated historical objects actually use the same mangled symbol
in two distinct libraries. Preserve that attempt. Before timing,
repeat preflight with stricter runtime checks. Require identical function
handles for the old graph and its copy and a different handle for the
new graph. Verify all pointers and the row count read from each node.
Only identity comparisons are retained. No inputs, operators or timing
rules have changed.
