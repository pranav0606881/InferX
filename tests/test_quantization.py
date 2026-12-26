import pytest
import torch

from app.model_loader import ModelLoader
from app.qkv import project
from app.quantization import Int8Linear, quantize_decoder
from app.transformer import cached_logits, forward_logits


@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_projection(bias):
    layer = torch.nn.Linear(64, 32, bias=bias)
    layer.weight[0].zero_()
    layer.weight[1].mul_(10)
    packed = Int8Linear(layer)
    assert packed.codes.dtype == torch.int8
    assert not list(packed.parameters())
    restored = packed.codes * packed.scale[:, None]
    assert torch.all((restored - layer.weight).abs() <= packed.scale[:, None] * .501)
    x = torch.randn(3, 2, 64).transpose(0, 1)
    expected = torch.nn.functional.linear(x, restored, layer.bias)
    torch.testing.assert_close(project(x, packed), expected)


def test_precision():
    assert ModelLoader().precision == "fp32"
    with pytest.raises(ValueError):
        ModelLoader(precision="int4")


@torch.inference_mode()
def test_decoder():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, tie_word_embeddings=True)
    with torch.random.fork_rng():
        torch.manual_seed(16)
        model = Qwen2ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3]])
    baseline = forward_logits(model, ids, torch.ones_like(ids))
    head = model.lm_head.weight
    quantize_decoder(model)
    assert model.lm_head.weight is head is model.model.embed_tokens.weight
    assert sum(isinstance(m, Int8Linear) for m in model.modules()) == 14
    full = forward_logits(model, ids, torch.ones_like(ids))
    torch.testing.assert_close(full, baseline, atol=.03, rtol=0)
    _, cache = cached_logits(model, ids[:, :-1])
    step, cache = cached_logits(model, ids[:, -1:], cache)
    assert cache[0][0].dtype == torch.float32
    torch.testing.assert_close(step, full[:, -1:])
