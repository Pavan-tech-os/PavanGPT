"""Shared fixtures. A tiny model is trained once per test session with the real pipeline."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from ai_model.config import load_config  # noqa: E402
from ai_model.training.prepare import prepare  # noqa: E402
from ai_model.training.trainer import train  # noqa: E402


def make_tiny_config(base: Path, max_iters: int = 40):  # 40 is enough for pipeline tests
    cfg = load_config("ai_model/config.demo.json")
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "tests" / "fixtures" / "tiny_chat.txt", raw / "tiny_chat.txt")
    cfg.data.raw_dir, cfg.data.processed_dir = str(raw), str(base / "processed")
    cfg.paths.checkpoint_dir = str(base / "ckpt")
    cfg.tokenizer.vocab_size = 400
    cfg.model.block_size, cfg.model.n_embd, cfg.model.n_head, cfg.model.n_layer = 32, 32, 2, 2
    t = cfg.training
    t.max_iters, t.eval_interval, t.eval_iters, t.batch_size = max_iters, 20, 2, 8
    t.warmup_iters, t.log_interval, t.device = 5, 1000, "cpu"
    return cfg


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    # Trained long enough that the model emits real text (needed by the API tests).
    cfg = make_tiny_config(tmp_path_factory.mktemp("tiny"), max_iters=300)
    cfg.training.learning_rate = 3e-3
    prepare(cfg)
    train(cfg, log=lambda *_: None)
    return cfg


@pytest.fixture(scope="session")
def tiny_model_dir(tiny_cfg):
    return tiny_cfg.checkpoint_dir
