# K4b. Carry the 512-element guard through a pretrained network

This is a targeted extension of [K4](JOINT.md). After seeing the first
PyTorch screen we traced stock model shapes and designed these probes
before collecting K4 or K4b timings. The same [three checkpoints](SITES.md)
and Liger change already appear elsewhere. We add a PyTorch change to
the model study, with no new PR or checkpoint in the corpus. The
Liger comparison here keeps its exact two Git modules.

## Inputs

- [CPU inventory](guard_sites.csv) includes 1,024 site occurrences across
  20 settings. ResNet‑50 GN at 224 and 288, BiT R50 at 448, and the
  32 × 32 pretrained CIFAR-10 DDPM U-Net at diffusion index 999, batches
  1 and 8. This times a complete forward per request. No denoising loop.
  Use FP32 with each checkpoint's epsilon and weights throughout.
- [420 request entries](guard_requests.csv) use 21 independent slots
  per model, seven per process. Reuse the same 168 validation image
  identities across both classifiers and sizes, from shuffled Imagenette
  positions 2920 through 3087. Batch one takes the first image of the
  corresponding batch of eight. The U-Net receives seeded initial noise.
  Inputs of different shapes within a slot do not count as independent
  replicates. Preserve the hash of every materialized request.
- For each classifier also use three diagnostic crops. Take a centered
  160 × 193 subwindow of the 224 or 448 tensor, retain its first 191,
  192 or 193 columns. These sizes were chosen because the stock CPU
  trace showed five calls on 5 × 6 maps at widths 191 and 192, then
  5 × 7 at 193. Sixteen channels per group turn this into W = 480
  and 560. Other layers also change shape. Estimate differences between
  PR penalties within each size and use fixed-input graph interventions
  to test the mechanism. Never equate the change in total time across
  input widths with the effect of the guard. These artificial crops
  do not estimate natural traffic or model accuracy.

## Implementations

Replace each observed GroupNorm once and preserve its post operations.
Use the original [PyTorch parent](https://github.com/pytorch/pytorch/blob/75bf5f2b59148ea8b6a3844248bcc645dd80e0c8/aten/src/ATen/native/group_norm.cpp)
and [landed](https://github.com/pytorch/pytorch/blob/a87a1c110342dff912963aac1d8095878c79f914/aten/src/ATen/native/group_norm.cpp)
CUDA forward units as in K, with contiguous inputs, weight and bias as
on that historical path. Present contiguous inputs to both Liger
revisions. The copy for a strided input stays inside all measured
replacements. Preserve each site's native shape and stride in local
replay. Group observations by that signature including groups, epsilon
and membership in the controlled subsets. Use actual first occurrences
from a stock forward on the first randomized request for that setting.
All outputs from every complete model forward are checked.

- Old, old A/A and new for both projects. Use both old and new at all
  sites in their respective graphs. Include unedited current stock.
  For PyTorch additionally change just the first site, just the five
  sites of minimum width (15 sites below 512 in the U-Net), an equal
  count of the earliest remaining sites, or every site except the focus
  set. These four partial replacements keep all other calls old.
  The selected sites depend only on shape and call order.
- Two all-new PyTorch controls use a driver-level block-size edit on
  the captured moments nodes. Reset selects 512 threads everywhere.
  Pin selects 32 for the five CNN focus sites on stress crops and the
  seven U-Net W=512 sites, preserving all other new choices. Set the
  parameters also for unchanged launches as a sham. Match the parameter
  bytes for the scalar width and epsilon, three tensor pointers and
  the FP32 kernel symbol to the captured call. Verify all launch metadata
  before and after the edit. No model-timer instrumentation.
- Predict dilution at default classifier sizes with no natural sub-512
  groups. Expect a penalty for PyTorch at W=480, and a smaller penalty
  for 560. Expect reset to reduce the excess at 480 and pin to reintroduce
  it at 560. Use the unmodified graph for each PR's effect. Interpret
  data movement and changed pointwise code as possible residuals.

## Measurement and analysis

Untimed preflight uses one request per setting. Three fresh processes per
model in the full study. Timer is paired CUDA graph replay after warmup.
Collect 31 randomized blocks of local replays with cache eviction and
eightfold repetitions as in K4, then 21 blocks of complete model
inference per request. Use the time of one full model, with no added cache
preparation. Require exact before/after replay agreement and input
integrity. Shape, scope, graph edit and schedule checks are mandatory.

Check the three local outputs against FP64 moments and the final FP32
result. Use elementwise 1e−4 absolute and relative limits. At model scope
compare each historical variant with its own old graph and separately
with stock. Primary model eligibility requires finite outputs, relative
L2 no more than 1e−4 to its own old endpoint, strict 1e−4 elementwise
agreement with that endpoint and identical classifier top-1. Check
stock graph against stock eager, and show cross-stock agreement separately.
Report failed checks and a relative-norm sensitivity analysis. No inference
of task accuracy. For local decisions use 20% harm and 10% speedup as in
K4. For full models use request-clustered ratios as in J3b. Require
both later intervals to clear the same 1% margin and A/A drift inside
1%. Keep the two-process interval envelope, distinguish unresolved
cases and report 2% and 5% sensitivity. Match requests by slot when
differencing the PR penalty across adjacent crops.
