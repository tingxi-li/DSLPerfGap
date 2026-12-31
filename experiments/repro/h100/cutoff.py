"""Scope of this recording, defined by the order in the original following plan."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json


MARKER = "stop-after-coat.json"
LAST = "0938-coat-coat_suite"
REASON = "user requested stop after CoaT"
ORDER_SHA = "780fc81b114d99bdef2a5d985150d3af80171f118bf24cc8a366833b635b8142"
# mlp_queue had only a smoke command. It has no target in the A100 inventory.
ARMS = {"forward_clock": 18, "light": 18, "greedy": 15, "routed_models": 2,
        "nms_bench": 9, "nms_spread": 3, "nms_rank": 3, "nms_models": 21,
        "nms_cap": 3, "nms_offset": 8, "nms_heap": 12}


def decision(order, utc):
    assert datetime.fromisoformat(utc).utcoffset() is not None
    assert sha256(("\n".join(order) + "\n").encode()).hexdigest() == ORDER_SHA
    end = order.index(LAST) + 1
    assert order[end - 2:end + 1] == ["0937-coat-coat_suite", LAST, "0939-forward_clock-clock_suite"]
    assert len(order) == len(set(order)) == 1016 and end == 948
    return dict(utc=utc, reason=REASON, last=LAST, order_sha256=ORDER_SHA,
                skipped=order[end:], excluded_arms=ARMS)


def read(path, order=None):
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if order is not None:
        assert data == decision(order, data["utc"])
    assert data["last"] == LAST and data["excluded_arms"] == ARMS and data["order_sha256"] == ORDER_SHA
    assert len(data["skipped"]) == 68 and data["reason"] == REASON
    return data


def excluded_files(targets, cutoff):
    if cutoff is None:
        return set()
    excluded = {k for k in targets if k.split("/")[0] in ARMS}
    assert Counter(k.split("/")[0] for k in excluded) == ARMS and len(excluded) == 112
    return excluded
