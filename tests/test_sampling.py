from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from app import transformer
from app.generation import generate_text
from app.sampling import Sampling, probabilities, select_token


@pytest.mark.parametrize("options", [
    {"temperature": -1}, {"temperature": float("inf")}, {"temperature": float("nan")},
    {"top_k": -1}, {"top_k": 1.5}, {"top_p": 0}, {"top_p": 1.1},
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        Sampling(**options)


def test_temperature():
    scores = torch.tensor([2., 1., 0.])
    for t in (0.5, 1., 2.):
        torch.testing.assert_close(probabilities(scores, Sampling(t)), (scores / t).softmax(0))
    assert scores.tolist() == [2., 1., 0.]


@pytest.mark.parametrize("settings, expected", [
    (Sampling(0), [0, 1, 0, 0]),
    (Sampling(top_k=2), [0, 0.625, 0, 0.375]),
    (Sampling(top_k=10), [0.15, 0.5, 0.05, 0.3]),
    (Sampling(top_p=0.01), [0, 1, 0, 0]),
    (Sampling(top_p=0.7), [0, 0.625, 0, 0.375]),
    (Sampling(top_k=2, top_p=0.6), [0, 1, 0, 0]),
])
def test_filters(settings, expected):
    scores = torch.tensor([0.15, 0.5, 0.05, 0.3]).log()
    actual = probabilities(scores, settings)
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float32))


def test_exact_threshold_and_ties():
    scores = torch.zeros(4)
    assert probabilities(scores, Sampling(top_p=0.5)).count_nonzero() == 2
    assert probabilities(scores, Sampling(top_k=1)).count_nonzero() == 1
    assert select_token(scores) == select_token(scores, Sampling(0)) == 0


def test_seeded_draws():
    def draw():
        rng = torch.Generator().manual_seed(42)
        return [select_token(torch.zeros(3), Sampling(), rng) for _ in range(30)]

    tokens = draw()
    assert tokens == draw()
    assert set(tokens) == {0, 1, 2}


def test_sampled_text(monkeypatch):
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(max_position_embeddings=10),
                            generation_config=SimpleNamespace(eos_token_id=2))
    tokenizer = Mock()
    tokenizer.return_value = SimpleNamespace(input_ids=torch.tensor([[0, 3]]),
                                            attention_mask=torch.tensor([[0, 1]]))
    seen = []

    def forward(model, ids, mask):
        seen.append(ids.tolist())
        scores = torch.zeros(1, ids.shape[1], 4)
        scores[0, -1, len(seen)] = 1
        return scores

    monkeypatch.setattr(transformer, "forward_logits", forward)
    generate_text(model, tokenizer, "Hello", 5, sampling=Sampling(top_k=1))
    assert seen == [[[3]], [[3, 1]]]
    tokenizer.decode.assert_called_once_with([1, 2], skip_special_tokens=True)
