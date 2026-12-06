import math

import pytest
import torch

from ai_model.config import ModelConfig
from ai_model.model.transformer import GPT

CFG = ModelConfig(vocab_size=100, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)


def test_forward_output_dimensions():
    model = GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (3, 10))
    logits, loss = model(idx)
    assert logits.shape == (3, 10, CFG.vocab_size)
    assert loss is None


def test_initial_loss_close_to_uniform_guess():
    torch.manual_seed(0)
    model = GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (8, 16))
    _, loss = model(idx, idx)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.5


def test_causal_mask_future_tokens_do_not_change_past_outputs():
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    a = torch.randint(0, CFG.vocab_size, (1, 12))
    b = a.clone()
    b[0, 6:] = (b[0, 6:] + 7) % CFG.vocab_size  # change only the future part
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[:, :6], lb[:, :6], atol=1e-5)      # positions 0..5 unaffected
    assert not torch.allclose(la[:, 6:], lb[:, 6:], atol=1e-5)  # later positions do change


def test_attention_weights_are_lower_triangular():
    model = GPT(CFG).eval()
    attn = model.blocks[0].attn
    x = torch.randn(1, 8, CFG.n_embd)
    q, k, _ = attn.qkv_proj(x).split(CFG.n_embd, dim=2)
    q = q.view(1, 8, CFG.n_head, -1).transpose(1, 2)
    k = k.view(1, 8, CFG.n_head, -1).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)).masked_fill(attn.causal_mask[:, :, :8, :8] == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    assert torch.allclose(weights.sum(-1), torch.ones(1, CFG.n_head, 8))
    assert torch.all(torch.triu(weights, diagonal=1) == 0)


def test_sequence_longer_than_block_size_rejected():
    with pytest.raises(ValueError):
        GPT(CFG)(torch.zeros(1, CFG.block_size + 1, dtype=torch.long))


def test_heads_must_divide_embedding():
    with pytest.raises(ValueError):
        GPT(ModelConfig(vocab_size=10, block_size=8, n_embd=30, n_head=4, n_layer=1))


def test_backward_gives_gradients_and_weights_tied():
    model = GPT(CFG)
    idx = torch.randint(0, CFG.vocab_size, (2, 8))
    _, loss = model(idx, idx)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    assert model.lm_head.weight is model.token_embedding.weight
