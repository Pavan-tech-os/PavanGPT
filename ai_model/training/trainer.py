"""Training loop: next-token prediction, cross-entropy loss, AdamW, checkpoints, resume."""
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from ai_model.config import Config, ModelConfig
from ai_model.model.transformer import GPT
from ai_model.tokenizer.bpe import BPETokenizer
from ai_model.training.dataset import get_batch, load_tokens


def pick_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return name


def _atomic_save(obj, path):
    """Write to a temp file then rename, so an interrupted save never corrupts a checkpoint."""
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_optimizer(model: GPT, tc):
    # Weight decay only on matrices (2D+); not on biases or LayerNorm parameters.
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": tc.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=tc.learning_rate, betas=(tc.beta1, tc.beta2))


def lr_at(it: int, tc, max_iters: int) -> float:
    """Linear warm-up then cosine decay to min_lr."""
    if it < tc.warmup_iters:
        return tc.learning_rate * (it + 1) / max(1, tc.warmup_iters)
    if it >= max_iters:
        return tc.min_lr
    progress = (it - tc.warmup_iters) / max(1, max_iters - tc.warmup_iters)
    return tc.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (tc.learning_rate - tc.min_lr)


@torch.no_grad()
def estimate_loss(model, data, batch_size, block_size, iters, device) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_inference_checkpoint(path, model, iteration, val_loss):
    """Weights-only file used for serving (small: no optimizer state)."""
    _atomic_save({"model": model.state_dict(), "model_config": asdict(model.cfg),
                  "iter": iteration, "val_loss": val_loss}, path)


def train(cfg: Config, resume: bool = False, max_iters_override=None, log=print) -> dict:
    tc, mc = cfg.training, cfg.model
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    device = pick_device(tc.device)

    if not cfg.tokenizer_path.exists() or not (cfg.processed_dir / "train.bin").exists():
        raise FileNotFoundError("Prepared data not found. Run: python scripts/prepare_data.py")
    tokenizer = BPETokenizer.load(cfg.tokenizer_path)
    train_data = load_tokens(cfg.processed_dir / "train.bin")
    val_data = load_tokens(cfg.processed_dir / "val.bin")

    model_cfg = ModelConfig(**{**asdict(mc), "vocab_size": tokenizer.vocab_size})
    model = GPT(model_cfg).to(device)
    optimizer = build_optimizer(model, tc)
    log(f"Device: {device} | parameters: {model.num_parameters():,} | "
        f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = cfg.checkpoint_dir / "last.pt", cfg.checkpoint_dir / "best.pt"

    start_iter, best_val = 0, float("inf")
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        if ckpt["model_config"] != asdict(model_cfg):
            raise ValueError("Checkpoint architecture differs from config.json; cannot resume.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter, best_val = ckpt["iter"], ckpt["best_val_loss"]
        log(f"Resumed from iteration {start_iter} (best val loss so far {best_val:.4f})")
    elif resume:
        log("No last.pt found; starting from scratch.")

    tokens_per_iter = tc.batch_size * tc.grad_accum_steps * mc.block_size
    max_iters = max_iters_override or tc.max_iters
    if not max_iters_override and tc.epochs > 0:
        max_iters = max(1, math.ceil(tc.epochs * len(train_data) / tokens_per_iter))
        log(f"epochs={tc.epochs} -> {max_iters} iterations")

    def checkpoint(it, final=False):
        nonlocal best_val
        val_loss = estimate_loss(model, val_data, tc.batch_size, mc.block_size, tc.eval_iters, device)
        train_loss = estimate_loss(model, train_data, tc.batch_size, mc.block_size, tc.eval_iters, device)
        log(f"[eval] iter {it:>6} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_inference_checkpoint(best_path, model, it, val_loss)
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "model_config": asdict(model_cfg), "iter": it, "best_val_loss": best_val}, last_path)
        return train_loss, val_loss

    model.train()
    t0 = time.time()
    train_loss = val_loss = float("nan")
    for it in range(start_iter, max_iters):
        lr = lr_at(it, tc, max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % tc.eval_interval == 0:
            train_loss, val_loss = checkpoint(it)

        optimizer.zero_grad(set_to_none=True)
        for _ in range(tc.grad_accum_steps):
            x, y = get_batch(train_data, tc.batch_size, mc.block_size, device)
            _, loss = model(x, y)                       # forward pass + cross-entropy
            (loss / tc.grad_accum_steps).backward()     # backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        optimizer.step()                                # AdamW weight update

        if it % tc.log_interval == 0:
            elapsed = time.time() - t0
            log(f"iter {it:>6} | loss {loss.item():.4f} | lr {lr:.2e} | {elapsed:.0f}s elapsed")

    train_loss, val_loss = checkpoint(max_iters, final=True)
    log(f"Training finished. Best validation loss: {best_val:.4f}")
    log(f"Saved: {best_path.name} (for serving) and {last_path.name} (for resuming)")
    return {"iterations": max_iters, "train_loss": train_loss, "val_loss": val_loss, "best_val_loss": best_val}
