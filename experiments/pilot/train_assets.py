"""Pinned checkpoint and additional documents for the training-path check."""
import json
from zipfile import ZipFile

from tokenizers import Tokenizer

from .assets import DATA, digest, fetch, model_path

REPO = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
WEIGHTS = "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
FOLDER = DATA / "pythia-70m"


def documents():
    # Complement of the length condition used in the two inference models.
    with ZipFile(DATA / "LongBench/data.zip") as archive:
        docs = sorted(map(json.loads, archive.open("data/gov_report.jsonl")), key=lambda d: d["_id"])
    tok = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    qwen = Tokenizer.from_file(str(model_path("qwen") / "tokenizer.json"))
    prompts = ["Summarize the following government report.\n\n" + d["context"] for d in docs]
    rows = [(d["_id"], tok.encode(p, add_special_tokens=False).ids)
            for d, p, q in zip(docs, prompts, qwen.encode_batch(prompts, add_special_tokens=False))
            if len(q.ids) < 8192]
    valid = [(uid, tokens[:2048]) for uid, tokens in rows if len(tokens) >= 2048]
    assert len(valid) >= 34
    return valid


if __name__ == "__main__":
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        fetch(REPO, REVISION, name)
    assert digest(FOLDER / "model.safetensors") == WEIGHTS
    print(len(documents()), "suitable documents")
