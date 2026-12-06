"""Inference engine: loads trained weights and generates text autoregressively.

Sampling pipeline for each new token:
    logits of the last position
      -> repetition penalty -> temperature -> top-k filter -> top-p filter
      -> softmax -> sample one token id -> append and repeat.
"""
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import torch
import torch.nn.functional as F

from ai_model.config import ModelConfig
from ai_model.model.transformer import GPT
from ai_model.tokenizer.bpe import BPETokenizer


class MissingWeightsError(RuntimeError):
    """Raised when the checkpoint or tokenizer file is not available."""


@dataclass
class GenerationParams:
    max_new_tokens: int = 128
    temperature: float = 0.8        # 0 = greedy decoding
    top_k: int = 40                 # 0 = disabled
    top_p: float = 0.95             # 1.0 = disabled
    repetition_penalty: float = 1.1  # 1.0 = disabled


@dataclass
class Chunk:
    text: str = ""
    finish_reason: Optional[str] = None  # "eos" | "stop" | "length" | "timeout" on the last chunk
    new_tokens: int = 0


class InferenceEngine:
    def __init__(self, model: GPT, tokenizer: BPETokenizer, device: str = "cpu",
                 iteration: int = 0, val_loss: Optional[float] = None):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.block_size = model.cfg.block_size
        self.iteration = iteration
        self.val_loss = val_loss

    @classmethod
    def from_checkpoint(cls, checkpoint_path, tokenizer_path, device: str = "auto") -> "InferenceEngine":
        checkpoint_path, tokenizer_path = Path(checkpoint_path), Path(tokenizer_path)
        if not checkpoint_path.exists() or not tokenizer_path.exists():
            raise MissingWeightsError(
                "No trained PavanGPT weights found. Train the model first: "
                "python scripts/prepare_data.py, then python scripts/train.py "
                "(or set MODEL_URL and TOKENIZER_URL to download weights)."
            )
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # weights_only=True refuses to unpickle arbitrary code from the checkpoint file.
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = GPT(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        tokenizer = BPETokenizer.load(tokenizer_path)
        if tokenizer.vocab_size != model.cfg.vocab_size:
            raise ValueError("Tokenizer and model vocabulary sizes do not match.")
        return cls(model, tokenizer, device, ckpt.get("iter", 0), ckpt.get("val_loss"))

    # ---------------------------------------------------------------- sampling helpers
    @staticmethod
    def _sample(logits, recent_ids, p: GenerationParams) -> int:
        logits = logits.clone()
        if p.repetition_penalty != 1.0 and recent_ids:
            seen = torch.tensor(sorted(set(recent_ids)), device=logits.device)
            vals = logits[seen]
            # Push down tokens that already appeared (divide positives, multiply negatives).
            logits[seen] = torch.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
        if p.temperature <= 0:
            return int(torch.argmax(logits))
        logits = logits / p.temperature
        if 0 < p.top_k < logits.numel():
            kth_value = torch.topk(logits, p.top_k).values[-1]
            logits[logits < kth_value] = float("-inf")
        if 0 < p.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cumulative > p.top_p
            remove[1:] = remove[:-1].clone()  # always keep the most likely token
            remove[0] = False
            logits[sorted_idx[remove]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1))

    # ---------------------------------------------------------------------- generation
    @torch.no_grad()
    def generate_stream(self, prompt_ids: Sequence[int], params: GenerationParams,
                        stop_sequences: Sequence[str] = (), max_seconds: Optional[float] = None
                        ) -> Iterator[Chunk]:
        """Yield text pieces as they are produced; the final chunk carries finish_reason."""
        ids = list(prompt_ids) or [self.tokenizer.eos_id]
        generated = []
        emitted = 0
        deadline = time.monotonic() + max_seconds if max_seconds else None
        hold = max((len(s) for s in stop_sequences), default=1) - 1

        for _ in range(params.max_new_tokens):
            if deadline and time.monotonic() > deadline:
                yield Chunk(self._flush(generated, emitted, stop_sequences), "timeout", len(generated))
                return
            # Context-window management: only the last block_size tokens are visible.
            context = torch.tensor([ids[-self.block_size:]], dtype=torch.long, device=self.device)
            logits, _ = self.model(context)
            next_id = self._sample(logits[0, -1], ids[-64:], params)

            if next_id == self.tokenizer.eos_id:
                yield Chunk(self._flush(generated, emitted, stop_sequences), "eos", len(generated))
                return
            ids.append(next_id)
            generated.append(next_id)

            text = self.tokenizer.decode(generated, skip_special=True)
            cut = self._first_stop(text, stop_sequences)
            if cut is not None:
                yield Chunk(text[emitted:cut], "stop", len(generated))
                return
            safe_end = len(text) - hold          # keep back a possible partial stop sequence
            if text.endswith("\ufffd"):          # incomplete UTF-8 character: wait for more bytes
                safe_end = min(safe_end, len(text) - 1)
            if safe_end > emitted:
                yield Chunk(text[emitted:safe_end], None, len(generated))
                emitted = safe_end
        yield Chunk(self._flush(generated, emitted, stop_sequences), "length", len(generated))

    def _flush(self, generated, emitted, stop_sequences) -> str:
        text = self.tokenizer.decode(generated, skip_special=True)
        cut = self._first_stop(text, stop_sequences)
        return text[emitted:cut if cut is not None else len(text)]

    @staticmethod
    def _first_stop(text, stop_sequences):
        positions = [text.find(s) for s in stop_sequences if s in text]
        return min(positions) if positions else None

    def generate(self, prompt: str, params: Optional[GenerationParams] = None,
                 stop_sequences: Sequence[str] = ()) -> str:
        """Non-streaming convenience wrapper around generate_stream."""
        params = params or GenerationParams()
        prompt_ids = self.tokenizer.encode(prompt)[-self.block_size:]
        return "".join(c.text for c in self.generate_stream(prompt_ids, params, stop_sequences))
