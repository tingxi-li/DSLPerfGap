"""Classify strict checks before considering relative error or timings."""


PARTIAL="5907f3fc1ec5c59e2ab4d8a18a1af1337fc97e3fdd4321bbf60e2fdf96b073f3"


def failure(record,phase):
    return (record["model"],record["run"],record["index"],record["request"],phase)==("qwen",0,16,4,"full")


def integrity(q,phase,a,ref,before,terminal,after,previous):
    group=not q["active"] and a!="stock"
    needs=group or a=="aa" or (q["pr"]==3510 and a=="restore")
    unchanged=not needs or ref["old"]["exact"]
    expected=a!="stock" or ref["stock"]["exact"]
    exact_replay=before[a] and terminal[a] and after[a]
    strict=exact_replay and unchanged and expected
    keep=strict and not (group and previous)
    return dict(valid=int(keep and ref["old"]["valid"] and ref["stock"]["valid"]),
                direct_required=int(needs or a=="stock"),direct_match=int(unchanged and expected),
                replay_ok=int(exact_replay),prior_failure=int(group and previous))
