# Can ordinary launch and graph replay be compared when the work is fully queued?

An additional mechanism check after the six preflights in
[FORWARD_CLOCK](FORWARD_CLOCK.md). On their commissioning document,
the start event was pending after submitting the end event in all 72
delayed graph forwards and **none** of 72 delayed eager forwards.
The 55 ms lead did not allow the host to enqueue the complete ordinary
forward before the device started it. The full model study remains
unchanged. This experiment tests a much smaller unit. The prior NF4
data and commissioning cases are known. No production observation of
the matched clock study or of this module was available when designing it.

Use all 24 settings and the same documents from FORWARD_CLOCK. Fix the
MLP of decoder block floor(L/2), zero-based. For each document collect
its actual input and output during the quantized all-parent forward at
the given batch, prefix and cache position. Preserve input strides.
Compare an isolated invocation of the same module at the same input:
gate, up and down projections, nonlinearity and multiplication. Use the
three original quantized calls and keep the rest of the module unchanged.
Check every projection on the parent's intermediate activation. Require
the parent module to reproduce its recorded output exactly. Require
exact equality of every timed output to its corresponding eager reference.
Keep the local 0.005 relative L2 limits and the module output 0.02 limit
of #1949, enforcing exact implementation-pair equality for #1746.

Use the same twelve conditions and five randomized blocks per request as
for a full forward. Independently shuffle with a fixed offset. Apply a
256 MiB scratch write and synchronize before **each** invocation. Give a
device delay of 9,720,000 cycles (nominally 8 ms) before the initial event
in the lead condition. This is shorter because one MLP includes only
three projections. The time of the delay is outside the event interval.
Measure regular host and event times and the lead event time. Never
subtract the delay from an end-to-end measurement. Keep the actual
pending-start check on every delayed call. Report all attempts.
Do not generalize a measured wall time of the isolated MLP to the
whole model.

Repeat the full clock analysis as a separate family of 1,152 endpoints
with the same request medians, process gates, duplicate check, paired
effects and comparisons. No top-1 outcomes on hidden activations.
The primary question is how often in the same module an ordinary
execution changes direction at 1% on the same CUDA event clock when
the host can get ahead. Require all 540 delayed eager calls in that
setting to pass the submission check to attribute the contrast to
a full lead. Check for any corresponding shift on replay. For the
non-shifted control show whether the ratio of effects is inside 1%
or unresolved. Also report how often ordinary and captured execution
agree in direction with the lead. As in FORWARD_CLOCK, the delay
can affect state as well as submission. No hardware counters or
specific estimates of pure CPU overhead are used.

Recreate with the measurement group **mlp_queue**, after **extras**
and with the weights and archive of FORWARD_CLOCK. The preflight is
separate and excluded from analysis. Verify offline via **mlp_queue**.
