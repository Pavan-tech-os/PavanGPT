"""Step 3: evaluate saved weights (loss and perplexity on train and validation splits)."""
import _bootstrap  # noqa: F401
import argparse
import math

from ai_model.config import load_config
from ai_model.inference.engine import InferenceEngine
from ai_model.training.dataset import load_tokens
from ai_model.training.trainer import estimate_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="best.pt", help="file name inside the checkpoint directory")
    parser.add_argument("--batches", type=int, default=50, help="random batches per split")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config)
    engine = InferenceEngine.from_checkpoint(cfg.checkpoint_dir / args.checkpoint, cfg.tokenizer_path)
    block = engine.block_size
    print(f"Loaded model from iteration {engine.iteration} on {engine.device}")
    for split in ("train", "val"):
        data = load_tokens(cfg.processed_dir / f"{split}.bin")
        loss = estimate_loss(engine.model, data, args.batch_size, block, args.batches, engine.device)
        print(f"{split:>5} loss {loss:.4f} | perplexity {math.exp(loss):.2f}")
