from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from app import generation, transformer
from experiments.benchmark_generation import metrics


@pytest.mark.parametrize("prompt, limit", [("", 5), ("Hello", -1)])
def test_invalid_input(prompt, limit):
    with pytest.raises(ValueError):
        generation.generate_text(None, None, prompt, limit)


def test_autoregressive_generation(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
    observed = []
    emitted = []

    def fake_forward(model, ids, mask):
        observed.append(ids.tolist())
        assert mask.all()
        logits = torch.zeros(1, ids.shape[1], 10)
        token = 5 if len(observed) == 1 else 7
        logits[0, -1, token] = 10
        return logits

    monkeypatch.setattr(transformer, "forward_logits", fake_forward)
    ids = torch.tensor([[1, 2, 3]])
    result = transformer.greedy_ids(model, ids, torch.ones_like(ids), 4, [7],
                                    on_token=emitted.append)
    assert result == emitted == [5, 7]
    assert observed == [[[1, 2, 3]], [[1, 2, 3, 5]]]


@pytest.mark.parametrize("eos, stops", [(9, [9]), ([8, 9], [8, 9]), (None, [])])
def test_generate_text(monkeypatch, eos, stops):
    model = SimpleNamespace(device="cpu", generation_config=SimpleNamespace(eos_token_id=eos))
    tokenizer = Mock()
    ids = torch.tensor([[1, 2]])
    mask = torch.ones_like(ids)
    tokenizer.return_value = SimpleNamespace(input_ids=ids, attention_mask=mask)
    tokenizer.decode.return_value = " Paris"
    greedy = Mock(return_value=[5, 9])
    monkeypatch.setattr(generation, "greedy_ids", greedy)

    assert generation.generate_text(model, tokenizer, "Hello", 4) == " Paris"
    tokenizer.assert_called_once_with("Hello", return_tensors="pt")
    greedy.assert_called_once_with(model, ids, mask, 4, stops, use_cache=False)
    tokenizer.decode.assert_called_once_with([5, 9], skip_special_tokens=True)


def test_generation_metrics():
    assert metrics([]) == {}
    assert metrics([0.5]) == {"TTFT ms": 500, "total ms": 500}
    assert metrics([0.5, 0.6, 0.71, 0.83]) == pytest.approx({
        "TTFT ms": 500, "total ms": 830, "TPOT ms": 110, "decode tokens/s": 1 / 0.11
    })
