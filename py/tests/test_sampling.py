import pytest
import torch

from minigpt.sampling import Sampling
from minigpt.text_metrics import repeated_share, share_found, variety

LOGITS = torch.tensor([0.5, 0.3, 0.15, 0.05])[[2, 0, 3, 1]].log()


def close(actual, expected):
    return actual.tolist() == pytest.approx(expected, abs=1e-6)


def test_temperature_reshapes_the_distribution():
    assert close(Sampling().probabilities(LOGITS), [0.15, 0.5, 0.05, 0.3])
    squares = torch.tensor([0.15, 0.5, 0.05, 0.3]) ** 2
    assert close(Sampling(temperature=0.5).probabilities(LOGITS), (squares / squares.sum()).tolist())


def test_greedy_always_takes_the_most_likely_token():
    assert {Sampling(temperature=0).picker(seed)(LOGITS) for seed in range(20)} == {1}


def test_top_k_keeps_k_tokens_and_renormalises():
    assert close(Sampling(top_k=2).probabilities(LOGITS), [0, 0.625, 0, 0.375])


@pytest.mark.parametrize(("top_p", "expected"), [(0.4, [0, 1, 0, 0]), (0.6, [0, 0.625, 0, 0.375]), (1.0, [0.15, 0.5, 0.05, 0.3])])
def test_top_p_keeps_the_smallest_set_that_reaches_p(top_p, expected):
    assert close(Sampling(top_p=top_p).probabilities(LOGITS), expected)


def test_same_seed_gives_the_same_draws():
    def draws(seed):
        pick = Sampling().picker(seed)
        return [pick(LOGITS) for _ in range(30)]

    assert draws(1) == draws(1) != draws(2)


def test_text_metrics():
    assert repeated_share([1, 2, 3, 4, 5, 6], 2) == 0
    assert repeated_share([1, 2, 1, 2, 1, 2], 2) == pytest.approx(3 / 5)
    assert variety([[1, 2, 3], [1, 2, 3]]) == 0
    assert variety([[1, 2, 3], [4, 5, 6]]) == 1
    assert share_found(["a", "b"], {"a"}) == 0.5
