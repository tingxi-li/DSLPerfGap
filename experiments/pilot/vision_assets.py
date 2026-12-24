"""Fetch a pinned pretrained GroupNorm network and disjoint image batches."""
from io import BytesIO
import random

from .assets import DATA, digest, fetch

MODEL = "timm/resnet50_gn.a1h_in1k"
MODEL_REV = "b5b1dcfc1a526af275ec440b8d697c66c90a98b1"
MODEL_FILE = "model.safetensors"
MODEL_HASH = "62e492d274e18fe5e15ee446973067022d15f7b36638d9b39bf8b9961bfb25ee"
CORPUS = "datasets/frgfm/imagenette"
CORPUS_REV = "7436da8254e74379ed1da50c7baec5f45682772b"
CORPUS_FILE = "320px/validation-00000-of-00001.parquet"
CORPUS_HASH = "a1aaa9927c359a5e02cb73666a54fae38347cd70145a67c3c784e4ba0c068cff"
WEIGHTS = DATA / MODEL.split("/")[-1] / MODEL_FILE
IMAGES = DATA / CORPUS.split("/")[-1] / CORPUS_FILE


def indices(run, smoke=False):
    rows = list(range(3925))
    random.Random(41129).shuffle(rows)
    selected = rows[320:352] if smoke else rows[run*160:(run+1)*160]
    return [selected[i:i+16] for i in range(0, len(selected), 16)]


def classifier():
    import timm
    from safetensors.torch import load_file
    assert digest(WEIGHTS) == MODEL_HASH
    model = timm.create_model(MODEL.split("/")[-1], pretrained=False)
    model.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    return model.eval()


def requests(model, ids, pixels):
    import pyarrow.parquet as pq
    import timm
    import torch
    from PIL import Image
    config = timm.data.resolve_model_data_config(model, use_test_size=pixels == 288)
    assert config["input_size"] == (3, pixels, pixels)
    assert config["crop_pct"] == {224: .94, 288: .95}[pixels]
    transform = timm.data.create_transform(**config, is_training=False)
    assert digest(IMAGES) == CORPUS_HASH
    images = pq.read_table(IMAGES, columns=["image"]).column("image")
    assert len(images) == 3925

    def decode(idx):
        with Image.open(BytesIO(images[idx].as_py()["bytes"])) as img:
            return transform(img.convert("RGB"))

    batches = [torch.stack([decode(idx) for idx in batch]) for batch in ids]
    return config, batches


if __name__ == "__main__":
    fetch(MODEL, MODEL_REV, MODEL_FILE)
    fetch(CORPUS, CORPUS_REV, CORPUS_FILE)
    net = classifier()
    for px in (224, 288):
        config, x = requests(net, indices(0, smoke=True), px)
        print(config, x[0].shape)
