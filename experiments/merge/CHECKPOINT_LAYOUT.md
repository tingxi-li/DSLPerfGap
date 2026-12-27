# K2d. Do real checkpoint offsets expose the same calls?

An additional structural diagnostic after the K2 catalogue and some
timings in [K2b](FLAT.md) and [K2c](FAMILY.md), before scanning these
checkpoint offsets. No change to the trials or their model populations.
Do not add another change, inference result, exposure estimate for
running applications or timing observation. No device computation here.

Use all six K2b and 21 K2c checkpoints. Select all pinned safetensors
files, retaining any other formats with a reason for omission. Use only
the registered sites from the original panels. For each scale and bias
vector in FP32 consider the four-element alignment guard in PyTorch
#107287. Keep header positions, raw names, filtered keys and source
correspondence, including unresolved transformations.

* Use the same loader, filters, versions and file digest checks as the
  performance panels, on CPU. Record the residue of every affine parameter
  after ordinary state-dict loading and the residue after passing the same
  state with assign=True. Test whether the latter shares its address with
  the filtered tensor.
* Read the raw safetensors byte ranges, checking that the index addresses
  the whole payload exactly. Locate every directly shared vector by byte
  range and the pointer identities of the initially loaded tensors.
  Independently map the whole file, verify the value at the recorded
  byte position against the actual module and check its observed residue
  including the header. Only assign a raw tensor if its identity is unique.
* As a separate storage intervention, copy only the entire payload to a
  contiguous, aligned host byte tensor. Check each view against its loaded
  vector. Do not assume any GPU loader, application or device would
  choose this method. A loader may reallocate tensors independently.
* Compare the set of sites at risk in each case with parameter packing
  by registration order on the same modules. Distinguish exact sets,
  missed risks, additional risks and unknown cases. Preserve site lists
  rather than just checkpoint-level totals. Do not count parameter names
  as independent samples. Repeat in a fresh process in reverse model order,
  checking all residues and identities. Archive no weights or pointers.

The GPU study changes actual addresses under controlled layouts, independent
of this file audit. Only an explicit model-level timing can establish a
forward slowdown or gain. Relative file offsets are insufficient to
deduce the actual load path, effective device addresses, the applicable
shape and type gates, or the resulting latency.
