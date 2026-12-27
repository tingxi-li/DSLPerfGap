# M2e preflight record correction

The first untimed A100 preflight failed while packaging launch metadata.
The same dictionary key k was used for the number of KV heads and the
list of strides of the key tensor. Retain the preflight under attempts
and the original files under provenance/head_record. Store all the
strides inside a nested pitches dictionary in the writer and reader.
Inputs, layout, kernels, numerical checks, ordering and decision rules
are unchanged. Run the entire untimed check again before any timing.
