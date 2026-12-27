# Link activity to launch geometry

The first full offline run of tuning_report.link stopped before reporting
results. The backend_launches table contains one record per captured
graph. It lacks the active field. Join this flag from backend_checks via
model, PR, process, configuration index, context and arm. Assert its
invariance over requests and uniqueness of the 180 relevant graphs.
Keep the original requirement that every #3465 inactive non-stock graph
use a 128-thread paged kernel. This is a reader correction only.
The earlier reader is archived in provenance/tuning_join. No new
measurements, thresholds or numerical exclusions are involved.
