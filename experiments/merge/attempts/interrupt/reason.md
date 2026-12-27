# Partial graph recording

At 2026-12-25 00:04 UTC the active command session and a process waiting for
the GPU queue returned status 143. No cause inferred. The worker executing
attention_scope, q3, run 1 had started at 2026-12-24 23:59:04 UTC. Its
output did not pass gzip integrity. No end-of-job record, result classification
or completed status was written for it. The second queue had not yet begun.
After checking that no worker was active and that the GPU was free, the
partial file was moved here. Digest of q3-1.jsonl.gz.partial follows.

    7cddf89264d64dcfd8cb9ed217ebc28ef70fc7f8345c47e22f22d4d2ea6490be

Use the unmodified launcher with --run 1 2 to skip already-completed
measurements and start the full configuration again at the original seed.
The first new worker started at 00:05:18 UTC under the same lock. No part
of the interrupted job is included in the results or the runtime estimates.

At 01:38 UTC the command session returned status 143 during lookup
#4579 on TinyLlama, run 2. The job had started at 01:37:59. The gzip
stream was incomplete. As above, no classification or completed status
had been written for that job. After confirming no active worker, the
file was moved here as 4579-tiny-2.jsonl.gz.partial with digest

    e6c2c90ca3b54cca55a12ac4ccc1a9884b108357400d7281d9c34e0c53cb6693

The unmodified launcher with --run 2 restarted it at 01:38:52 UTC.

At 02:50 UTC the command session again returned 143 during attention_scope
Qwen2.5-3B run 2, which started at 02:49:35. The stream was truncated and
no completion status was written. After checking for live workers, moved
the incomplete data to q25_3-2.jsonl.gz.partial.

    e69abde5b6f77053ecd8057edbea490687b806f7df10d27295d3c76e3e353516

At 02:50:51 UTC the same launcher with --run 2 resumed. This time the
queue runs in a separate process group to reduce interruptions.
