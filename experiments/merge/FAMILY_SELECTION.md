# K2c. Additional architecture replication

The breadth of [potential guard changes](FLAT_CATALOG.md) motivates this
test. Freeze the rule after the CPU census and before K1 timers, the GPU
preflight of K2b, or K2c timings. Exclude all eight initially inspected
architectures. Of the 464 remaining eligible definitions, 53 have a
potentially exposed module when using the architecture's parameter order.
Group them by the Python model implementation class. For each of the
eleven classes select the smallest positive definition by total parameter
count. When available, pair it with a different definition from the same
class with no predicted exposure and the smallest absolute difference in
total parameter count. Break both ties by architecture name. The resulting
21 selections include ten negative controls. These controls inform path
validation and are not matched for baseline latency. A causal contrast uses
the same weights, request, batch and model with two layouts.

Use the default pretrained tag for each of these architectures with a
1,000-output ImageNet head. The only exception is TinyViT-5M, whose
default tag has a larger head. Use its plain in1k tag. Selection on the CPU
definition precedes this adjustment. Verify the actual call list, addresses,
offset predictions and graph launch changes after loading. Keep load or
forward failures and do not replace exclusions with a different architecture.
Read [the exact selection](family_frame.csv) and [code](family_frame.py).
The architecture cases cannot be counted as new PRs or used to estimate
the fraction of a population affected by the optimization.
