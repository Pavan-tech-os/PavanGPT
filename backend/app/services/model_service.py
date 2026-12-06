"""Loads PavanGPT once at startup and serialises access to it."""
import logging
import os
import threading
import urllib.request
from typing import Iterator, Optional, Sequence

from ai_model.inference.engine import Chunk, GenerationParams, InferenceEngine, MissingWeightsError
from app.config import Settings

logger = logging.getLogger("pavangpt.model")


class ModelBusyError(RuntimeError):
    """The model is busy with other requests for too long."""


def _download(url: str, dest, hf_token: Optional[str]) -> None:
    """Download `url` to `dest` atomically. The URL is never logged (it may hold secrets)."""
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError("Model URLs must start with https:// or http://")
    headers = {"User-Agent": "PavanGPT-backend"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    tmp = str(dest) + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp, \
            open(tmp, "wb") as out:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            out.write(block)
    os.replace(tmp, dest)


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine: Optional[InferenceEngine] = None
        self.error: Optional[str] = None
        self._lock = threading.Lock()  # one generation at a time (PyTorch CPU inference)

    @property
    def loaded(self) -> bool:
        return self.engine is not None

    def load(self) -> None:
        s = self.settings
        ckpt, tok = s.model_dir / s.checkpoint_name, s.model_dir / s.tokenizer_name
        try:
            s.model_dir.mkdir(parents=True, exist_ok=True)
            if not ckpt.exists() and s.model_url:
                logger.info("Checkpoint missing; downloading from MODEL_URL ...")
                _download(s.model_url, ckpt, s.hf_token)
            if not tok.exists() and s.tokenizer_url:
                logger.info("Tokenizer missing; downloading from TOKENIZER_URL ...")
                _download(s.tokenizer_url, tok, s.hf_token)
            self.engine = InferenceEngine.from_checkpoint(ckpt, tok, s.device)
            self.error = None
            logger.info("PavanGPT loaded on %s (%s parameters)", self.engine.device,
                        f"{self.engine.model.num_parameters():,}")
        except MissingWeightsError as exc:
            self.engine, self.error = None, str(exc)
            logger.warning("Model weights not available: %s", exc)
        except Exception:  # keep the API alive and report a generic message to clients
            self.engine = None
            self.error = "The model failed to load. Check the server logs."
            logger.exception("Model failed to load")

    def info(self) -> dict:
        base = {"name": "PavanGPT", "loaded": self.loaded}
        if not self.engine:
            return {**base, "message": self.error}
        cfg = self.engine.model.cfg
        return {**base,
                "parameters": self.engine.model.num_parameters(),
                "device": self.engine.device,
                "architecture": {"vocab_size": cfg.vocab_size, "context_length": cfg.block_size,
                                 "embedding_dim": cfg.n_embd, "attention_heads": cfg.n_head,
                                 "layers": cfg.n_layer, "dropout": cfg.dropout},
                "trained_iterations": self.engine.iteration,
                "validation_loss": self.engine.val_loss}

    def stream(self, prompt_ids: Sequence[int], params: GenerationParams,
               stop_sequences: Sequence[str] = ()) -> Iterator[Chunk]:
        """Generator that holds the model lock while generating (released even on disconnect)."""
        if not self._lock.acquire(timeout=self.settings.queue_timeout_seconds):
            raise ModelBusyError("The model is busy. Please try again in a moment.")
        try:
            yield from self.engine.generate_stream(
                prompt_ids, params, stop_sequences, max_seconds=self.settings.request_timeout_seconds)
        finally:
            self._lock.release()
