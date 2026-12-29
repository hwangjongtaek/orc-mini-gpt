import math

import pytest
import torch

from minigpt.model import CausalSelfAttention, MiniGpt, ModelConfig, single_head_attention

CONFIG = ModelConfig(vocab_size=50, context=16, layers=2, heads=2, width=32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return MiniGpt(CONFIG).eval()


@pytest.fixture
def ids():
    return torch.randint(0, CONFIG.vocab_size, (3, 16), generator=torch.Generator().manual_seed(1))


def test_logits_have_one_score_per_vocabulary_entry(model, ids):
    assert model(ids).shape == (3, 16, 50)
    assert model(ids[:, :5]).shape == (3, 5, 50)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_changing_a_future_token_leaves_past_logits_unchanged(model, ids):
    changed = ids.clone()
    changed[:, 10] = (changed[:, 10] + 1) % CONFIG.vocab_size
    before, after = model(ids), model(changed)
    assert torch.equal(before[:, :10], after[:, :10])
    assert not torch.allclose(before[:, 10:], after[:, 10:])


def test_position_changes_the_prediction(model):
    same_token = torch.full((1, 4), 7)
    logits = model(same_token)
    assert not torch.allclose(logits[0, 0], logits[0, 3])


def test_initial_loss_is_near_the_uniform_value():
    torch.manual_seed(0)
    model = MiniGpt(ModelConfig(vocab_size=4096))
    x, y = torch.randint(0, 4096, (2, 8, 128))
    assert model.loss(x, y).item() == pytest.approx(math.log(4096), abs=0.1)


def test_multi_head_attention_equals_single_heads_side_by_side():
    torch.manual_seed(0)
    attention = CausalSelfAttention(CONFIG).eval()
    x = torch.randn(1, 16, 32)
    q, k, v = attention.qkv.weight.T.split(32, dim=1)
    for w in (attention.qkv.bias, attention.out.bias):
        torch.nn.init.zeros_(w)
    heads = [single_head_attention(x[0], q[:, h], k[:, h], v[:, h]) for h in (slice(0, 16), slice(16, 32))]
    expected = torch.cat(heads, dim=-1) @ attention.out.weight.T
    assert torch.allclose(attention(x)[0], expected, atol=1e-6)


def test_attention_weights_ignore_the_future_and_sum_to_one(model, ids):
    for weights in model.attention_maps(ids):
        assert torch.all(weights.triu(1) == 0)
        assert torch.allclose(weights.sum(-1), torch.ones(3, 2, 16))
