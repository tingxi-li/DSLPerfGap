# K2a. Would ordinary parameter packing change a dispatch guard?

The motivation is [PyTorch #107287](https://github.com/pytorch/pytorch/pull/107287).
Vectorized LayerNorm now checks alignment of scale and bias. Given equal
width, dtype and activation layout, could real inference weights differ in
that respect? The upstream script creates a fresh affine module. PyTorch
also exposes [parameter flattening](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.parameters_to_vector.html)
and [rebinding](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.vector_to_parameters.html).
The [pinned implementation](https://github.com/pytorch/pytorch/blob/a1cb3cc05d46d198467bebbb6e8fba50a325d4e7/torch/nn/utils/convert_parameters.py)
uses consecutive slices of the vector in the order supplied, without
padding between parameters.

## Frame

We inspected eight architectures first using only module shapes. These
are marked in [the registry](flat_architectures.csv). They suggested
nonzero offsets for some Swin and MaxViT configurations and zero for
Swin-Base and ConvNeXt-Base. Before measuring any K timings, expand to
all named architectures with at least one pretrained tag in installed
timm 1.0.20, 1,689 tags and 1,062 distinct architecture strings. Strip
the tag beginning at the first dot and instantiate the corresponding
default architecture with pretrained weights disabled. This is a census
of architecture definitions for this release. Default heads or shapes
can differ from specific pretrained configurations.

[CPU construction](flat_catalog.py) uses ordinary model constructors,
deterministic seeds and the regular parameter iterator. Limit each CPU
worker to 32 GiB of virtual address space. Keep failures and their causes.
No timing or weights are needed. Save each parameter's element count and
name in registration order, dtypes, non-contiguity, shared parameters
and affine LayerNorm metadata. Keep each architecture and additionally
report implementation families grouped by qualified Python model class.
Never interpret architecture variants as independent optimization PRs.

## Endpoint

Only consider registered modules derived from torch.nn.LayerNorm whose
class is named LayerNorm with both affine parameters. Exclude other
subclasses such as LayerNorm2d, absent parameters and widths indivisible
by four. A name can be registered without being called. Attribute a
potential change only to the parameter check and condition on an aligned
input and output, vectorizable input dtype, width at most 2^24 and a flat
allocation starting on a four-element boundary. A site is exposed if
either the scale or bias starts at a multiple of one, two or three
elements modulo four. Use the cumulative element counts in the actual
parameter order and distinguish the effect of sorting names. Use a
uniform FP32, contiguous, untied CPU-parameter subset as the primary
denominator. Report incomplete and unsupported architectures.

Separately measure pretrained instances of Swin-Tiny, Swin-Small,
Swin-Base, SwinV2-Tiny, MaxViT-Tiny and ConvNeXt-Base chosen from the
initial inspection. Keep their roles distinct from the full census.
Actual vector layouts, call counts, model outputs and timing require
direct observations. This study does not estimate the frequency of
weight packing in deployment, default library regressions or model
accuracy. No training or dtype version comparisons.
