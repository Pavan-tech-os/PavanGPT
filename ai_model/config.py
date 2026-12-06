"""Central configuration for PavanGPT (model, tokenizer, data, training).

All hyper-parameters live in ai_model/config.json so you can change them
without touching code. Paths in the JSON are relative to the project root.
"""
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")


@dataclass
class TokenizerConfig:
    vocab_size: int = 4000  # total vocabulary: 256 bytes + merges + special tokens


@dataclass
class ModelConfig:
    vocab_size: int = 4000  # overwritten from the trained tokenizer
    block_size: int = 256   # context length (max tokens the model can attend to)
    n_embd: int = 256       # embedding dimension
    n_head: int = 4         # attention heads (n_embd must be divisible by n_head)
    n_layer: int = 4        # number of Transformer decoder blocks
    dropout: float = 0.1


@dataclass
class DataConfig:
    raw_dir: str = "ai_model/datasets/raw"
    processed_dir: str = "ai_model/datasets/processed"
    val_fraction: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum_steps: int = 1
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_iters: int = 5000
    epochs: float = 0       # if > 0, overrides max_iters (epochs over the training tokens)
    warmup_iters: int = 100
    eval_interval: int = 250
    eval_iters: int = 20
    log_interval: int = 25
    seed: int = 1337
    device: str = "auto"    # "auto", "cpu" or "cuda"


@dataclass
class PathsConfig:
    checkpoint_dir: str = "ai_model/checkpoints"


@dataclass
class Config:
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # ---- resolved absolute paths -------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return resolve_path(self.data.raw_dir)

    @property
    def processed_dir(self) -> Path:
        return resolve_path(self.data.processed_dir)

    @property
    def checkpoint_dir(self) -> Path:
        return resolve_path(self.paths.checkpoint_dir)

    @property
    def tokenizer_path(self) -> Path:
        return self.checkpoint_dir / "tokenizer.json"


def resolve_path(p) -> Path:
    """Relative paths are interpreted relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _build(cls, values: dict):
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in config section {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(path=None) -> Config:
    """Load a JSON config file (default: ai_model/config.json)."""
    path = resolve_path(path) if path else DEFAULT_CONFIG_PATH
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        tokenizer=_build(TokenizerConfig, raw.get("tokenizer", {})),
        model=_build(ModelConfig, raw.get("model", {})),
        data=_build(DataConfig, raw.get("data", {})),
        training=_build(TrainConfig, raw.get("training", {})),
        paths=_build(PathsConfig, raw.get("paths", {})),
    )
