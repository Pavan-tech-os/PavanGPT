import json

import pytest
import torch

from ai_model.inference.chat_format import ReplyCleaner, build_prompt_ids
from ai_model.inference.engine import GenerationParams, InferenceEngine, MissingWeightsError
from ai_model.training.trainer import train
from conftest import make_tiny_config
from ai_model.training.prepare import prepare


@pytest.fixture(scope="module")
def engine(tiny_cfg):
    return InferenceEngine.from_checkpoint(tiny_cfg.checkpoint_dir / "best.pt", tiny_cfg.tokenizer_path, "cpu")


def test_training_wrote_checkpoints_and_tokenizer(tiny_cfg):
    for name in ("best.pt", "last.pt", "tokenizer.json"):
        assert (tiny_cfg.checkpoint_dir / name).exists()
    meta = json.loads((tiny_cfg.processed_dir / "meta.json").read_text())
    assert meta["train_tokens"] > 100 and meta["val_tokens"] > 34


def test_loss_decreases_over_several_iterations(tmp_path):
    cfg = make_tiny_config(tmp_path, max_iters=60)
    cfg.training.eval_interval = 30
    cfg.training.eval_iters = 5
    prepare(cfg)
    logs = []
    train(cfg, log=logs.append)
    evals = [float(l.split("val loss")[1]) for l in logs if l.startswith("[eval]")]
    assert evals[-1] < evals[0]


def test_checkpoint_save_load_round_trip(tiny_cfg, engine):
    last = torch.load(tiny_cfg.checkpoint_dir / "last.pt", weights_only=True)
    best = torch.load(tiny_cfg.checkpoint_dir / "best.pt", weights_only=True)
    assert "optimizer" in last and "optimizer" not in best  # best.pt is weights-only for serving
    ids = torch.randint(0, engine.model.cfg.vocab_size, (1, 10))
    again = InferenceEngine.from_checkpoint(tiny_cfg.checkpoint_dir / "best.pt", tiny_cfg.tokenizer_path, "cpu")
    assert torch.allclose(engine.model(ids)[0], again.model(ids)[0])


def test_resume_continues_from_saved_iteration(tmp_path):
    cfg = make_tiny_config(tmp_path, max_iters=20)
    prepare(cfg)
    train(cfg, log=lambda *_: None)
    assert torch.load(cfg.checkpoint_dir / "last.pt", weights_only=True)["iter"] == 20
    logs = []
    train(cfg, resume=True, max_iters_override=30, log=logs.append)
    assert any("Resumed from iteration 20" in l for l in logs)
    assert torch.load(cfg.checkpoint_dir / "last.pt", weights_only=True)["iter"] == 30


def test_missing_checkpoint_raises_helpful_error(tmp_path):
    with pytest.raises(MissingWeightsError) as err:
        InferenceEngine.from_checkpoint(tmp_path / "x.pt", tmp_path / "t.json")
    assert "scripts/train.py" in str(err.value)


def _gen(engine, prompt, **kw):
    ids = engine.tokenizer.encode(prompt)
    chunks = list(engine.generate_stream(ids, GenerationParams(**kw), kw.pop("stops", ())))
    return "".join(c.text for c in chunks), chunks[-1]


def test_greedy_is_deterministic_and_respects_max_tokens(engine):
    t1, last1 = _gen(engine, "User: Hi\nPavanGPT:", temperature=0, max_new_tokens=12)
    t2, _ = _gen(engine, "User: Hi\nPavanGPT:", temperature=0, max_new_tokens=12)
    assert t1 == t2 and last1.new_tokens <= 12
    assert last1.finish_reason in ("length", "eos")


def test_top_k_1_equals_greedy(engine):
    prompt = "User: Hi\nPavanGPT:"
    greedy, _ = _gen(engine, prompt, temperature=0, repetition_penalty=1.0, max_new_tokens=10)
    topk1, _ = _gen(engine, prompt, temperature=1.0, top_k=1, top_p=1.0,
                    repetition_penalty=1.0, max_new_tokens=10)
    assert topk1 == greedy


def test_stop_sequence_cuts_output(engine):
    ids = engine.tokenizer.encode("User: Hi\nPavanGPT:")
    text = "".join(c.text for c in engine.generate_stream(
        ids, GenerationParams(max_new_tokens=60, temperature=0), stop_sequences=["a"]))
    assert "a" not in text


def test_prompt_longer_than_context_window_still_generates(engine):
    long_prompt = "User: tell me about transformers\n" * 50
    ids = engine.tokenizer.encode(long_prompt)
    assert len(ids) > engine.block_size
    chunks = list(engine.generate_stream(ids, GenerationParams(max_new_tokens=5), ()))
    assert chunks[-1].finish_reason is not None


def test_timeout_stops_generation(engine):
    ids = engine.tokenizer.encode("User: Hi\nPavanGPT:")
    chunks = list(engine.generate_stream(ids, GenerationParams(max_new_tokens=500, temperature=0), (), max_seconds=0.0001))
    assert chunks[-1].finish_reason == "timeout"


def test_build_prompt_drops_oldest_turns_first(engine):
    tok = engine.tokenizer
    history = [("user", "first question " * 5), ("assistant", "first answer " * 5),
               ("user", "second"), ("assistant", "reply")]
    ids = build_prompt_ids(tok, history, "latest", budget_tokens=24)
    text = tok.decode(ids)
    assert len(ids) <= 24 and text.endswith("PavanGPT:") and "latest" in text
    assert "first question" not in text


def test_reply_cleaner_trims_edges_but_keeps_inner_spaces():
    c = ReplyCleaner()
    out = c.feed("  hello") + c.feed(" big ") + c.feed("world\n\n")
    assert out == "hello big world"


def test_build_prompt_skips_empty_turns(engine):
    ids = build_prompt_ids(engine.tokenizer, [("user", "hello"), ("assistant", "  ")], "next", 200)
    text = engine.tokenizer.decode(ids)
    assert text == "User: hello\nUser: next\nPavanGPT:"
