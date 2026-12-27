# Which A100 inputs should be replayed?

The [board plan](DEVICES.md) describes fixed and device-specific eligibility,
including native builds. This small package supplies join keys for later runs.
Measurement code, original sources, weights, graph inputs and the full records
are separate. Do not assume the A100 builds execute on another GPU. Retain
the A100 tables as read-only originals.

| Input group | Rows | Primary rows | Meaning of the primary selector |
| --- | ---: | ---: | --- |
| device_coat | 10,740 | 20 | Original head packing, all sites, merge versus parent |
| device_unflagged | 160 | 56 | All-site model setting, including numerical exclusions |
| device_light_clock | 5,076 | 282 | Direct and graph calls under the same synchronized host clock |
| device_bags | 968 | 438 | Opt-in bounds check after a buffer write, parent versus landing |
| device_segments | 1,145 | 459 | Integer reduction after a buffer write, parent versus landing |

These five additional sets use verification stage **device_extra** in
the complete study. The selectors identify comparisons within each study.
Do not interpret them as distinct PRs or combine them to estimate rates.
For CoaT and the supplementary consumers, the fingerprint binds the model
setting, weights and evaluation images or documents. For LightLLM it
binds the two arm definitions, lead, seeds and original input. The two
FBGEMM studies share some offsets. Retain input order, dataset, mode,
geometry, dtype and all timing phases. Recheck launch metadata on each
new device. For matched interventions require identical device text
within the constrained comparison on that device.

### Other groups

* [Main measurements](DEVICES.md) include the earlier operators and models.
* [Later panels](DEVICE_REVIEW.md) and [other deployments](DEVICE_MODEL.md)
  preserve different units, including measured sequences of substitutions.
* [Public workloads](DEVICE_PANELS.md) cover the separate framework
  study, single-argument edits, LightLLM and the greedy decoder.
* [Controls](DEVICE_CONTROLS.md) cover the matched triplets, forced paths
  and decoder RMSNorm.

### Checking a new CSV

From the unpacked package or complete project, verify the original
seventeen files with

~~~bash
python3 -I -S experiments/merge/check_device_keys.py
~~~

Copy the desired CSV to a new directory under its original name.
Populate only the fields for that GPU. Keep all rows including rejected
cases. Leave fields empty if untested and set the valid flag to 0 on a
failed comparison. Use the study-specific decision rules in the full
archive and keep a separate log of device metadata and rejection reasons.
Once the separate CSV exists, check its alignment using, for example,

~~~bash
python3 -I -S experiments/merge/check_device_keys.py --board gh200 --compare measurements/device_neighbors.csv
~~~

The alternative board identifier is **rtx6000_ada**. The command accepts
a different row order, checks all keys, rejects changes to the A100 fields,
workload coordinates and reserved GPU columns, and reports how many rows
are valid on both devices. A row without new data cannot contribute to a
paired result. This check only validates alignment. Correct source extraction,
execution and statistical decisions still require the original protocols,
measurement logs and board-specific builds.
