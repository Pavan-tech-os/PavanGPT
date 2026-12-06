"""Step 1: read ai_model/datasets/raw/*.txt, train the BPE tokenizer, write train/val token files."""
import _bootstrap  # noqa: F401
import argparse

from ai_model.config import load_config
from ai_model.training.prepare import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to a config JSON (default ai_model/config.json)")
    parser.add_argument("--keep-tokenizer", action="store_true",
                        help="reuse the existing tokenizer.json instead of retraining it")
    args = parser.parse_args()
    prepare(load_config(args.config), retrain_tokenizer=not args.keep_tokenizer)
