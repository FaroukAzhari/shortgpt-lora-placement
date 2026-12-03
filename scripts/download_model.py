"""Fetch the pinned upstream model and prepare the input expected by Kaggle."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
FILES = (
    "LICENSE", "README.md", "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
    "special_tokens_map.json", "model.safetensors.index.json",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("qwen3b_assets"))
    out = parser.parse_args().output
    if (out / "asset_manifest.json").exists():
        parser.error("Choose a new output directory to preserve your existing model manifest.")
    snapshot_download(MODEL, revision=REVISION, local_dir=out / "model", allow_patterns=FILES)
    filenames = sorted(p for p in (out / "model").iterdir() if p.is_file() and p.name in FILES)
    required = {"config.json", "tokenizer.json", *[n for n in FILES if n.endswith((".index.json", ".safetensors"))]}
    missing = required - {p.name for p in filenames}
    if missing:
        raise FileNotFoundError(f"Missing required checkpoint files: {sorted(missing)}")
    files = {}
    for path in filenames:
        with path.open("rb") as reader:
            files[path.relative_to(out).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(reader, "sha256").hexdigest(),
            }
    (out / "asset_manifest.json").write_text(
        json.dumps({"model_id": MODEL, "revision": REVISION, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()

