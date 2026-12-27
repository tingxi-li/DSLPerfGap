"""Deterministic data partitions for whole-model inference."""
import json
import random
from zipfile import ZipFile

from experiments.pilot.assets import (CORPUS, DATA, MODELS, HASHES, digest, model_path)
from .models import directory, verify


def image_indices(fold, count, batch):
    # The pilot shuffled with this seed. Start beyond its 352 used rows.
    indices = list(range(3925))
    random.Random(41129).shuffle(indices)
    start = 1152 + fold * 192
    assert batch*count <= 192 and start+batch*count <= len(indices)
    return [indices[j:j+batch] for j in range(start, start+batch*count, batch)]


def images(model, runs, pixels):
    from io import BytesIO
    from PIL import Image
    from experiments.pilot.vision_assets import IMAGES, CORPUS_HASH
    import pyarrow.parquet as pq
    import timm
    import torch
    config = timm.data.resolve_model_data_config(model, use_test_size=pixels == 288)
    assert config["input_size"] == (3, pixels, pixels)
    transform = timm.data.create_transform(**config, is_training=False)
    assert digest(IMAGES) == CORPUS_HASH
    records = pq.read_table(IMAGES, columns=["image"]).column("image")
    def decode(i):
        with Image.open(BytesIO(records[i].as_py()["bytes"])) as im:
            return transform(im.convert("RGB"))
    return config, [torch.stack([decode(i) for i in ids]) for ids in runs]


def vision_model(key):
    import timm
    from safetensors.torch import load_file
    if key == "resnet":
        from experiments.pilot.vision_assets import classifier
        return classifier()
    r = verify(key)
    if key == "unet":
        from diffusers import UNet2DModel
        return UNet2DModel.from_pretrained(directory(key), local_files_only=True, use_safetensors=True,
                                          low_cpu_mem_usage=False).eval()
    model = timm.create_model(r[0]["repo"].split("/")[1], pretrained=False)
    weights = load_file(str(directory(key)/"model.safetensors"))
    if key == "swin":
        from timm.models.swin_transformer import checkpoint_filter_fn
        weights = checkpoint_filter_fn(weights, model)
    model.load_state_dict(weights, strict=True)
    return model.eval()


def language_model(key, dtype):
    from transformers import AutoModelForCausalLM
    if key in MODELS:
        folder = model_path(key)
        assert digest(folder/"model.safetensors") == HASHES[key]
    else:
        verify(key)
        folder = directory(key)
    return AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, torch_dtype=dtype,
                                                attn_implementation="sdpa").eval()


def text_rows(key, fold, count, batch, seq, task="multi_news", reserve=24, stride=32):
    """Index documents before tokenization. Return only numeric ids to the experiments."""
    from tokenizers import Tokenizer
    import torch
    folder = model_path(key) if key in MODELS else directory(key)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    assert digest(DATA/"LongBench/data.zip") == HASHES["data.zip"]
    with ZipFile(DATA/"LongBench/data.zip") as archive:
        rows = sorted(map(json.loads, archive.open("data/"+task+".jsonl")), key=lambda r: r["_id"])
    ids = tok.encode_batch([r["context"] for r in rows], add_special_tokens=False)
    valid = [(r["_id"], v.ids) for r, v in zip(rows, ids) if len(v.ids) >= seq]
    start = reserve + fold*stride
    assert count*batch <= stride and start+count*batch <= len(valid), (key, len(valid), seq, start)
    take = valid[start:start+count*batch]
    names = [[u for u, _ in take[j:j+batch]] for j in range(0, len(take), batch)]
    inputs = [torch.tensor([s[:seq] for _, s in take[j:j+batch]], dtype=torch.int64)
              for j in range(0, len(take), batch)]
    return names, inputs


def model_info(key):
    if key in MODELS:
        repo, revision, _ = MODELS[key]
        return dict(name=repo, sha=revision, digest=HASHES[key])
    if key == "resnet":
        from experiments.pilot.vision_assets import MODEL, MODEL_REV, MODEL_HASH
        return dict(name=MODEL, sha=MODEL_REV, digest=MODEL_HASH)
    return dict(files=verify(key))
