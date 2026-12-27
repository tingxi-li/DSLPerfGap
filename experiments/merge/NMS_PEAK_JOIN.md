# Single-model peak summary join

On the first full reduction of the cap-only measurements the peak reader
stopped with a missing model key. It expected the detector table schema,
but the single-model table omits the two invariant columns. Restore the
Faster R-CNN model and PR 8925 from the cap plan only for that table before
joining. Assert that any keys already present are consistent. Neither
eligibility nor measurement code changed. No timing was repeated. The
prior reader and tests are preserved under provenance/nms_peak_join,
with the original hashes in nms_peak_protocol.sha256.
