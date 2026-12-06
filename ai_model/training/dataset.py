"""Dataset helpers: tokenised .bin files and random next-token batches."""
import numpy as np
import torch


def load_tokens(path) -> np.ndarray:
    """Tokens are stored as uint16 (vocab sizes below 65536)."""
    return np.fromfile(path, dtype=np.uint16)


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device):
    """Sample random windows. y is x shifted one position: the model predicts the next token."""
    if len(data) < block_size + 2:
        raise ValueError(
            f"Dataset split has only {len(data)} tokens; need at least {block_size + 2}. "
            "Add more training text or reduce block_size."
        )
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
