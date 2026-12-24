"""Fetch only immutable weights, tokenizer files, benchmark data and reviewed tasks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

DATA = Path(os.environ.get("PILOT_DATA", "/tmp/dslpilot-data"))
SWE = DATA / "swe-kernel-bench"
ENTRIES = SWE / "src/swe_kernel_bench/entries"
REV = "d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1"
MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775",
             (128, 512, 2048, 4096, 8192)),
    "tiny": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
             (128, 512, 2048)),
}
CORPUS = ("datasets/THUDM/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672")
HASHES = {
    "data.zip": "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64",
    "qwen": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tiny": "6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933",
}


def model_path(model):
    return DATA / MODELS[model][0].split("/")[-1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(repo, revision, filename, key=None):
    dest = DATA / repo.split("/")[-1] / filename
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl", "-fLSs", "--retry", "3", "-o", tmp,
                        f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"], check=True)
        tmp.replace(dest)
    if key and digest(dest) != HASHES[key]:
        raise RuntimeError(f"Unexpected asset hash for {dest}")
    print(dest, dest.stat().st_size)


def requests_for(model, run):
    """Use common document IDs, deterministic prefixes and nonoverlapping folds."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model_path(model) / "tokenizer.json"))
    qt = Tokenizer.from_file(str(model_path("qwen") / "tokenizer.json"))
    with ZipFile(DATA / "LongBench/data.zip") as archive:
        docs = [json.loads(line) for line in archive.open("data/gov_report.jsonl")]
    docs.sort(key=lambda doc: doc["_id"])
    prompts = ["Summarize the following government report.\n\n" + doc["context"] for doc in docs]
    # Length restriction is independent of timing and output correctness.
    valid = [(doc["_id"], prompt) for doc, prompt, tokens in
             zip(docs, prompts, qt.encode_batch(prompts, add_special_tokens=False))
             if len(tokens.ids) >= 8192]
    start = 24 * run
    fold = valid[start:start + 24]
    assert len(fold) == len(set(x[1] for x in fold)) == 24
    records = [(uid, tok.encode(prompt, add_special_tokens=False).ids) for uid, prompt in fold]
    assert min(len(ids) for _, ids in records) >= max(MODELS[model][2])
    return records


def ensure_swe():
    if not SWE.exists():
        subprocess.run(["git", "clone", "--no-checkout",
                        "https://github.com/IBM/swe-kernel-bench.git", SWE], check=True)
        subprocess.run(["git", "-C", SWE, "checkout", "--detach", REV], check=True)
    if subprocess.check_output(["git", "-C", SWE, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise RuntimeError(f"Expected clean task repository at {REV}")
    if subprocess.check_output(["git", "-C", SWE, "status", "--porcelain"]):
        raise RuntimeError("Use an unmodified task repository")


if __name__ == "__main__":
    for name, (repo, rev, _) in MODELS.items():
        for file in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            fetch(repo, rev, file, name if file == "model.safetensors" else None)
    fetch(*CORPUS, "data.zip", "data.zip")
    ensure_swe()
