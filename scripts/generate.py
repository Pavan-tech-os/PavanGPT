"""Step 4: generate text from the command line using the trained weights."""
import _bootstrap  # noqa: F401
import argparse
import sys

from ai_model.config import load_config
from ai_model.inference.chat_format import BOT_LABEL, STOP_SEQUENCES, USER_LABEL
from ai_model.inference.engine import GenerationParams, InferenceEngine, MissingWeightsError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true",
                        help="wrap the prompt as 'User: ... PavanGPT:' (for models trained on chat-style data)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        engine = InferenceEngine.from_checkpoint(cfg.checkpoint_dir / args.checkpoint, cfg.tokenizer_path)
    except MissingWeightsError as err:
        sys.exit(str(err))

    params = GenerationParams(args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                              args.repetition_penalty)
    prompt = f"{USER_LABEL} {args.prompt}\n{BOT_LABEL}" if args.chat else args.prompt
    stops = STOP_SEQUENCES if args.chat else []
    print(prompt, end="", flush=True)
    ids = engine.tokenizer.encode(prompt)[-engine.block_size:]
    for chunk in engine.generate_stream(ids, params, stops):
        print(chunk.text, end="", flush=True)
    print()
