# NMS preflight

These logs exercise the eligibility tests for [ordinary and batched NMS](../../NMS.md)
and [detector inference](../../NMS_MODELS.md). The seeds and three
images are reserved for setup. None of the timings in this directory are
used in any measurement table. Run the checks from the repository root
with the offline requirements. The validators read the original build
ledger in experiments/merge/results.

```bash
dir=experiments/merge/attempts/nms
(cd "$dir" && sha256sum --quiet -c SHA256SUMS)
python -m experiments.merge.nms_report --smoke "$dir/ops"
python - "$dir/models" <<'PY'
from pathlib import Path
import sys
from experiments.merge.nms_detector_report import MODELS, collect

for j, model in enumerate(MODELS):
    data = collect(Path(sys.argv[1]), True, [model], [j % 3])
    for t in data["requests"]:
        if t["scope"] == "all" and t["pr"] and not t["valid"]:
            print(model, t["config"], t["pr"], "same_set", t["same_set"],
                  "visible", t["visible"])
PY
```

The operator checks cover 26 inputs and 396 arms. All comparisons passed
the input and output checks. Each detector saw one of the three preflight
images under three settings. RetinaNet and FCOS in the limit condition
and SSDLite in the low condition each had an ineligible comparison for
#3426, #4990, #8766 and #8925. The end results agreed exactly. Intermediate
retained indices differed. Some comparisons on the same request reuse
the same underlying implementation. These observations do not estimate
the frequency of disagreements. Keep all scheduled measurements and apply
the same eligibility rule to them independently.
