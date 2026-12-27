"""Hold fixed the Multi-News document IDs for the three W8A8 checkpoints."""
from functools import lru_cache
import hashlib
import json
from zipfile import ZipFile

from tokenizers import Tokenizer
import torch

from experiments.pilot.assets import DATA, HASHES, digest
from .models import directory
from .build import HERE
from .design import read
from .stats import write_csv
from .w8_assets import KEYS

PLAN = HERE/"w8_documents.csv"


@lru_cache(maxsize=3)
def rows(key):
    src = DATA/"LongBench/data.zip"
    assert digest(src) == HASHES["data.zip"]
    with ZipFile(src) as archive:
        docs = sorted(map(json.loads,archive.open("data/multi_news.jsonl")), key=lambda r:r["_id"])
    t = Tokenizer.from_file(str(directory(key)/"tokenizer.json"))
    return {doc["_id"]:sample.ids[:4096] for doc,sample in zip(docs,
            t.encode_batch([d["context"] for d in docs],add_special_tokens=False),strict=True)
            if len(sample.ids) >= 4096}


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def select_docs(key, run):
    plan = [r for r in read(PLAN) if int(r["run"]) == run]
    assert len(plan) == 6
    chunks = [rows(key)[r["id"]] for r in plan]
    assert all(token_digest(tokens) == r[key] for tokens,r in zip(chunks,plan,strict=True))
    return [[r["id"]] for r in plan], [torch.tensor([c]) for c in chunks]


def records():
    common = sorted(set.intersection(*(set(rows(k)) for k in KEYS)))
    assert len(common) >= 18
    for i,uid in enumerate(common):
        yield dict(id=uid, run=(i-len(common)+18)//6 if i>=len(common)-18 else -1,
                   **{k:token_digest(rows(k)[uid]) for k in KEYS})


if __name__ == "__main__":
    data = list(records())
    if PLAN.exists():
        assert [{k:str(v) for k,v in r.items()} for r in data] == read(PLAN)
    else:
        write_csv(PLAN,data)
    print("Common documents",len(data))
