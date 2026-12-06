"""Dataset preparation: read TXT files, train the BPE tokenizer, write train/val token files."""
import json

import numpy as np

from ai_model.config import Config
from ai_model.tokenizer.bpe import BPETokenizer


def read_raw_text(raw_dir) -> str:
    files = sorted(raw_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No .txt files found in {raw_dir.name}/. Put your training text files in "
            "ai_model/datasets/raw/ and run again."
        )
    parts = [f.read_text(encoding="utf-8", errors="ignore") for f in files]
    print(f"Read {len(files)} file(s), {sum(len(p) for p in parts):,} characters")
    return "\n".join(parts)


def prepare(cfg: Config, retrain_tokenizer: bool = True) -> dict:
    text = read_raw_text(cfg.raw_dir)

    if retrain_tokenizer or not cfg.tokenizer_path.exists():
        print(f"Training BPE tokenizer (target vocab size {cfg.tokenizer.vocab_size}) ...")
        tokenizer = BPETokenizer.train(text, cfg.tokenizer.vocab_size, verbose=True)
        tokenizer.save(cfg.tokenizer_path)
    else:
        tokenizer = BPETokenizer.load(cfg.tokenizer_path)
    print(f"Tokenizer vocabulary size: {tokenizer.vocab_size}")

    # Contiguous split: the last val_fraction of the text is held out for validation.
    split_at = int(len(text) * (1.0 - cfg.data.val_fraction))
    train_ids = tokenizer.encode(text[:split_at])
    val_ids = tokenizer.encode(text[split_at:])

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    np.array(train_ids, dtype=np.uint16).tofile(cfg.processed_dir / "train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(cfg.processed_dir / "val.bin")
    meta = {"vocab_size": tokenizer.vocab_size, "train_tokens": len(train_ids), "val_tokens": len(val_ids)}
    (cfg.processed_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Train tokens: {len(train_ids):,} | Validation tokens: {len(val_ids):,}")
    if len(val_ids) < cfg.model.block_size + 2:
        print("WARNING: validation split is smaller than block_size; add more text or lower block_size.")
    return meta
