# P · Cora inference under a PyTorch CUDA substitution

This is a single adapted deployment of [PyTorch #43354](https://github.com/pytorch/pytorch/pull/43354).
It shares the O build and uses the O intervention. It contributes no new
PR or independent held-out policy evaluation.

## Data and interpretation

Use the public [Planetoid Cora split](https://github.com/kimiyoung/planetoid)
and all named parameters of the [MIT checkpoint](https://huggingface.co/Anormalmaniac/cora_gat).
Verify the pinned files before reading. Reorder test features as in
the PyG Planetoid reader. Normalize each row to unit sum, coalesce the
symmetric edge list, insert exactly one self-loop at each vertex and
provide a destination-major adjacency. Compare sparse CSR to sparse COO
with identical ordered nonzeros. Use PyG 2.7.0 without torch-scatter or
pyg-lib. All model timings cover inference in FP32.

The card does not specify every block operation. The implementation is
an adaptation. Use a 1433→256 projection, three residual blocks with
four 64-dimensional heads, layer normalization before ELU, concatenated
block outputs, a final LayerNorm and a seven-class head. Load every model
tensor with strict matching. As a feasibility check before timing, CPU
reconstructions varied feature normalization, residual arrangement and
activation. The first configuration in that search matching the reported
406/500 validation count was chosen. Several matching variants were also
checked on the public test split, so this is no fresh accuracy assessment.
This one has 808/1000 versus the card's 804/1000. No fitted model or
accuracy equivalence is claimed.

Time all 2708 vertices. Also use the three consecutive 256-query groups
in file order in the public test index, taking prefixes of 1, 8, 64 and
256. Keep the induced union of their three-hop neighborhoods. The
forward produces logits for every retained vertex. Compare queried
outputs to CPU full-graph results and all returned outputs to the
appropriate native CUDA path. Exclude graph extraction and query slicing
from timing. Separately repeat disjoint identical graphs 8, 64 and 256
times as scaling probes. Do not pool duplicates as independent graphs,
sessions or requests. These are synthetic batch sizes.

## Paths and clock

For CSR contexts, trace the real calls once outside timing. Verify each
repeat vector against the actual row degrees. There should be 12 targets,
four per GAT layer. The pointer calls have known output length. The two
softmax calls in the middle do not. Preserve the framework's item()
synchronizations. Time the old, old duplicate, first call, first layer,
all six pointer, all six softmax, all twelve new and native pass-through
arms. Check actual counts, known-size bits and replacements each time.
Run full COO as bypass and the first CSR residual block as module probes
for full graphs. Report replacements against the same format's baseline.

Use synchronous, warmed eager wall time, bounded by a synchronized stream
and completion of a final CUDA event. Time the forward, including normal
host overhead, internal waits, enqueue and final event wait. Exclude arm
selection, output checking and counter reads. Also log the CUDA event
interval (it too includes idle gaps). With the same degrees replay the
isolated fill and the complete PyG ptr2index graphs in random arm order
after a 256 MiB sweep. Do not subtract CUDA graphs from eager times to
estimate a causal fraction.

Randomize workload, phase and within-block arm order. Use 31 blocks per
session and three separately started sessions. Require exact results in
both local phases. Require all tensor elements within absolute and
relative tolerances of 0.0002 and no class changes for compared logits.
Record the maximum absolute error and every failed check. Suppress
ineligible comparisons. Use pass 0 descriptively, then require sign
intervals on both other passes for direction. Report inclusion within
±1%, ±2% and ±5% separately. Treat unresolved differences as inconclusive.
Repeat these summaries with simultaneous order-statistic bounds over
all primary whole-CSR contrasts and show A/A drift explicitly.
