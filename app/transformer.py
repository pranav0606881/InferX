"""Dense, uncached inference for InferX's Qwen2.5-0.5B-Instruct checkpoint."""

import math

import torch

from app.qkv import project, project_qkv, split_heads
from app.rmsnorm import rms_norm
from app.sampling import select_token


def rotary_tables(positions, width, base, dtype):
    indices = torch.arange(0, width, 2, device=positions.device).float()
    frequencies = 1.0 / (base ** (indices / width))
    angles = positions.float().unsqueeze(-1) * frequencies
    angles = torch.cat([angles, angles], dim=-1).unsqueeze(1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cosine, sine):
    first, second = x.chunk(2, dim=-1)
    return x * cosine + torch.cat([-second, first], dim=-1) * sine


def causal_mask(mask):
    length = mask.shape[1]
    causal = torch.ones(length, length, device=mask.device, dtype=torch.bool).tril()
    return causal & mask[:, None, None, :].bool()


def grouped_attention(q, k, v, allowed):
    groups = q.shape[1] // k.shape[1]
    keys = k.repeat_interleave(groups, dim=1)
    values = v.repeat_interleave(groups, dim=1)
    scores = (q @ keys.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    # Fully masked left-padding rows must stay finite.
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    weights = weights.masked_fill(~allowed, 0)
    return weights @ values


def normalize(x, norm):
    return rms_norm(x, norm.weight, norm.variance_epsilon)


def decoder_block(x, layer, tables, allowed):
    attention = layer.self_attn
    config = attention.config
    normalized = normalize(x, layer.input_layernorm)
    q, k, v = project_qkv(normalized, attention)
    q = rotate(split_heads(q, config.num_attention_heads), *tables)
    k = rotate(split_heads(k, config.num_key_value_heads), *tables)
    v = split_heads(v, config.num_key_value_heads)
    context = grouped_attention(q, k, v, allowed)
    merged = context.transpose(1, 2).reshape_as(x)
    x = x + project(merged, attention.o_proj)

    normalized = normalize(x, layer.post_attention_layernorm)
    mlp = layer.mlp
    gate = project(normalized, mlp.gate_proj)
    activated = gate * torch.sigmoid(gate)
    update = activated * project(normalized, mlp.up_proj)
    return x + project(update, mlp.down_proj)


@torch.inference_mode()
def forward_logits(model, input_ids, attention_mask):
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("Expected matching [batch, tokens] tensors")
    if not attention_mask.any(dim=1).all():
        raise ValueError("Every prompt needs at least one token")
    config = model.config
    if input_ids.shape[1] > config.max_position_embeddings:
        raise ValueError("Context length exceeded")
    backbone = model.model
    x = backbone.embed_tokens(input_ids)
    positions = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    width = config.hidden_size // config.num_attention_heads
    tables = rotary_tables(positions, width, config.rope_parameters["rope_theta"], x.dtype)
    allowed = causal_mask(attention_mask)
    for layer in backbone.layers:
        x = decoder_block(x, layer, tables, allowed)
    return project(normalize(x, backbone.norm), model.lm_head)


def last_logits(logits, mask):
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = positions.expand_as(mask).masked_fill(~mask.bool(), -1).amax(dim=1)
    rows = torch.arange(mask.shape[0], device=mask.device)
    return logits[rows, last]


def greedy_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids, *, on_token=None):
    return generate_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids,
                        on_token=on_token)


@torch.inference_mode()
def generate_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids, *,
                 sampling=None, generator=None, on_token=None):
    """Return generated IDs only for one prompt, recomputing the prefix each step."""
    if input_ids.shape[0] != 1 or max_new_tokens < 0:
        raise ValueError("Expected one prompt and a nonnegative generation limit")
    ids = input_ids[attention_mask.bool()].reshape(1, -1)
    generated = []
    for _ in range(max_new_tokens):
        if ids.shape[1] >= model.config.max_position_embeddings:
            break
        logits = forward_logits(model, ids, torch.ones_like(ids))
        token = select_token(logits[0, -1], sampling, generator)
        if on_token is not None:
            on_token(token)
        del logits
        generated.append(token)
        if token in eos_ids:
            break
        ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
    return generated
