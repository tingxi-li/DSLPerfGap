"""A fixed-shape, zero-history-leak one-token forward with a real prefix."""
from functools import lru_cache
import json
import random
from zipfile import ZipFile

import torch
from tokenizers import Tokenizer
from transformers import StaticCache

from experiments.pilot.assets import DATA, digest, HASHES, MODELS, model_path
from .models import directory


@lru_cache(maxsize=12)
def windows(key, fold, count=6, max_batch=128, n=129):
    """Nonoverlapping, disjoint-document folds of GovReport for cached inference."""
    path = DATA/"LongBench/data.zip"
    assert digest(path) == HASHES["data.zip"]
    folder = model_path(key) if key in MODELS else directory(key)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    with ZipFile(path) as archive:
        docs = sorted(map(json.loads, archive.open("data/gov_report.jsonl")), key=lambda d: d["_id"])
    random.Random(45763).shuffle(docs)
    docs = docs[fold::3]
    pool = []
    for row in docs:
        tokens = tok.encode(row["context"], add_special_tokens=False).ids
        for start in range(0, len(tokens)-n+1, n):
            pool.append((row["_id"], start, tokens[start:start+n]))
    random.Random(87104+fold).shuffle(pool)
    assert len(pool) >= count*max_batch
    return [pool[r*max_batch:(r+1)*max_batch] for r in range(count)]


def select(key, fold, b, count=6):
    items = [batch[:b] for batch in windows(key, fold)[:count]]
    meta = [[(uid, start) for uid, start, _ in batch] for batch in items]
    requests = [torch.tensor([seq for _, _, seq in batch], dtype=torch.int64) for batch in items]
    return meta, requests


class Step:
    def __init__(self, model, data):
        self.model = model
        b, n = data.shape
        self.ids = torch.empty((b, 1), device="cuda", dtype=torch.long)
        self.pos = torch.tensor([n-1], device="cuda", dtype=torch.long)
        self.cache = StaticCache(config=model.config, max_batch_size=b, max_cache_len=n,
                                 device="cuda", dtype=model.dtype)
        self.length = n
        self.update(data)

    def __call__(self):
        # At the last index with a full prefix, every key can be attended to.
        # A single-token query has no future keys. Pass positions explicitly
        # so replay overwrites just the final key and value, in-place.
        return self.model(input_ids=self.ids, past_key_values=self.cache, use_cache=True,
                          position_ids=self.pos[None], cache_position=self.pos,
                          logits_to_keep=1).logits

    def poison(self):
        for layer in self.cache.layers:
            layer.keys[:, :, -1:].fill_(float("nan"))
            layer.values[:, :, -1:].fill_(float("nan"))

    def update(self, data):
        x = data.cuda()
        assert self.ids.shape[0] == x.shape[0] and self.length == x.shape[1]
        self.ids.copy_(x[:, -1:])
        history = self.model.model(input_ids=x[:, :-1], use_cache=True).past_key_values
        assert len(history) == len(self.cache.layers)
        for (k, v), layer in zip(history, self.cache.layers, strict=True):
            layer.keys[:, :, :-1].copy_(k)
            layer.values[:, :, :-1].copy_(v)
        self.poison()
        # Dynamic-cache reference at the same granularity as the measured step.
        return self.model(input_ids=self.ids, past_key_values=history,
                          use_cache=True, logits_to_keep=1).logits
