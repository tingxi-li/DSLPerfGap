"""An aligned, pretrained vocabulary and held-out requests for token scoring."""
import json
from zipfile import ZipFile

from tokenizers import Tokenizer

from .assets import DATA, digest, fetch
from .train_assets import documents as pythia_documents

REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
WEIGHTS = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
FOLDER = DATA / "SmolLM2-135M"
VOCAB = 49152


def documents():
    # Use the unused tail of the eligibility list for the training experiment.
    selected = {k for k, _ in pythia_documents()[34:]}
    tok = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    with ZipFile(DATA / "LongBench/data.zip") as archive:
        docs = sorted(map(json.loads, archive.open("data/gov_report.jsonl")), key=lambda d: d["_id"])
    rows = [(d["_id"], tok.encode(d["context"], add_special_tokens=False).ids)
            for d in docs if d["_id"] in selected]
    valid = [(uid, tokens[:2049]) for uid, tokens in rows if len(tokens) >= 2049]
    assert len(valid) >= 26
    return valid


if __name__ == "__main__":
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        fetch(REPO, REVISION, name)
    assert digest(FOLDER / "model.safetensors") == WEIGHTS
    assert json.loads((FOLDER / "config.json").read_text())["vocab_size"] == VOCAB
    print(len(documents()), "suitable documents")
