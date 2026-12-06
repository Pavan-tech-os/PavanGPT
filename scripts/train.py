"""Step 2: train PavanGPT. Use --resume to continue an interrupted run."""
import _bootstrap  # noqa: F401
import argparse

from ai_model.config import load_config
from ai_model.training.trainer import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to a config JSON (default ai_model/config.json)")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoints/last.pt")
    parser.add_argument("--max-iters", type=int, default=None, help="override max_iters from the config")
    args = parser.parse_args()
    train(load_config(args.config), resume=args.resume, max_iters_override=args.max_iters)
