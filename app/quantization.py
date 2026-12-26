"""Weight-only INT8 for CPU Qwen decoder projections."""

import torch
from torch import nn


class Int8Linear(nn.Module):
    @torch.no_grad()
    def __init__(self, layer):
        super().__init__()
        w = layer.weight
        scale = w.abs().amax(dim=1) / 127
        scale.masked_fill_(scale == 0, 1)
        codes = (w / scale[:, None]).round().clamp_(-127, 127).to(torch.int8)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", layer.bias.detach() if layer.bias is not None else None)

    def forward(self, x):
        rows = x.reshape(-1, self.codes.size(1))
        y = torch._weight_int8pack_mm(rows, self.codes, self.scale)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.codes.size(0))


def quantize_decoder(model):
    if not hasattr(torch, "_weight_int8pack_mm"):
        raise RuntimeError("This PyTorch build lacks _weight_int8pack_mm")
    for block in model.model.layers:
        for module, names in (
            (block.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (block.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                layer = getattr(module, name)
                if type(layer) is not nn.Linear:
                    raise TypeError(f"Expected nn.Linear for {name}")
                setattr(module, name, Int8Linear(layer).eval())
    return model
