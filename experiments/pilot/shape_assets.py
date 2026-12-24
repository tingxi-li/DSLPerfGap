"""Index disjoint follow-up batches and support one intermediate crop."""
import random

from .vision_assets import IMAGES, CORPUS_HASH, digest, requests

CASES = [(px, b) for px in (224, 256, 288) for b in (1, 4, 16)]
METHODS = ("source", "target", "static", "cap")
ARMS = ("stock", "one", "one_aa", "one_new", "one_static",
        "all", "all_aa", "all_new", "all_static", "all_cap", "guard", "lookup")


def batches(run, smoke=False):
    rows = list(range(3925))
    random.Random(41129).shuffle(rows)
    start = 704 if smoke else 352+160*run
    picked = rows[start:start + (32 if smoke else 160)]
    return [rows[672+run*16:688+run*16]] + [picked[i:i+16] for i in range(0, len(picked), 16)]


def inputs(net, ids, px):
    if px != 256:
        return requests(net, ids, px)
    from io import BytesIO
    import pyarrow.parquet as pq
    import timm
    import torch
    from PIL import Image

    config = timm.data.resolve_model_data_config(net, use_test_size=False)
    assert config["input_size"] == (3, 224, 224) and config["crop_pct"] == .94
    config["input_size"] = (3, 256, 256)
    transform = timm.data.create_transform(**config, is_training=False)
    assert digest(IMAGES) == CORPUS_HASH
    images = pq.read_table(IMAGES, columns=["image"]).column("image")

    def decode(idx):
        with Image.open(BytesIO(images[idx].as_py()["bytes"])) as img:
            return transform(img.convert("RGB"))

    return config, [torch.stack([decode(idx) for idx in batch]) for batch in ids]


def method(arm, group):
    if arm == "stock" or (arm.startswith("one") and group["index"] != 0):
        return "stock"
    if arm == "guard":
        return group["dispatch"]
    if arm == "lookup":
        return group["winner"]
    suffix = arm.split("_")[-1]
    return {"new": "target", "static": "static", "cap": "cap"}.get(suffix, "source")
