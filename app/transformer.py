"""Dense inference with optional per-request KV caching."""

import math
from contextlib import nullcontext

from app.paged_cache import DecodeBatch, PackedBatch, PagedCache, PagedPool
from app.prefix_cache import PrefixCache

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


def decoder_block(x, layer, tables, allowed, past=None, *, pages=None, layer_index=None, slots=None):
    attention = layer.self_attn
    config = attention.config
    normalized = normalize(x, layer.input_layernorm)
    q, k, v = project_qkv(normalized, attention)
    q = rotate(split_heads(q, config.num_attention_heads), *tables)
    k = rotate(split_heads(k, config.num_key_value_heads), *tables)
    v = split_heads(v, config.num_key_value_heads)
    if pages is not None:
        k, v = pages.write_layer(layer_index, slots, k, v)
    elif past is not None:
        k = torch.cat((past[0], k), dim=2)
        v = torch.cat((past[1], v), dim=2)
    context = grouped_attention(q, k, v, allowed)
    merged = context.transpose(1, 2).reshape_as(x)
    x = x + project(merged, attention.o_proj)

    normalized = normalize(x, layer.post_attention_layernorm)
    mlp = layer.mlp
    gate = project(normalized, mlp.gate_proj)
    activated = gate * torch.sigmoid(gate)
    update = activated * project(normalized, mlp.up_proj)
    return x + project(update, mlp.down_proj), (k, v)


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
        x, _ = decoder_block(x, layer, tables, allowed)
    return project(normalize(x, backbone.norm), model.lm_head)


@torch.inference_mode()
def cached_logits(model, input_ids, cache=None):
    """Prefill one unpadded prompt or append one token. Return last logits and updated cache."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
        raise ValueError("Expected one nonempty prompt")
    backbone, config = model.model, model.config
    length = input_ids.shape[1]
    start = 0
    pages = cache if isinstance(cache, PagedCache) else None
    prompt = None
    if pages is not None:
        start = pages.length
        if pages.pool.model is not model or (start and length != 1):
            raise ValueError("Expected matching model and single-token decode")
        if isinstance(pages, PrefixCache) and not start and length <= config.max_position_embeddings:
            prompt = tuple(input_ids[0].tolist())
            pages.match(prompt)
            start = pages.length
            input_ids = input_ids[:, start:]
            length -= start
    elif cache is not None:
        if length != 1 or len(cache) != len(backbone.layers):
            raise ValueError("Decode requires one token and one KV pair per layer")
        start = cache[0][0].shape[2]
    if start + length > config.max_position_embeddings:
        raise ValueError("Context length exceeded")

    x = backbone.embed_tokens(input_ids)
    positions = torch.arange(start, start + length, device=x.device)[None, :]
    width = config.hidden_size // config.num_attention_heads
    tables = rotary_tables(positions, width, config.rope_parameters["rope_theta"], x.dtype)
    # The newest query can attend to every cached key and itself.
    if start == 0:
        allowed = causal_mask(torch.ones_like(input_ids))
    elif length > 1:
        keys = torch.arange(start + length, device=x.device)
        allowed = keys <= positions[:, None, :, None]
    else:
        allowed = torch.ones(1, 1, 1, start + 1, dtype=torch.bool, device=x.device)
    updated = []
    slots = pages.reserve(start + length) if pages is not None else None
    for index, layer in enumerate(backbone.layers):
        if pages is not None:
            x, _ = decoder_block(x, layer, tables, allowed, pages=pages,
                                 layer_index=index, slots=slots)
        else:
            past = None if cache is None else cache[index]
            x, pair = decoder_block(x, layer, tables, allowed, past)
            updated.append(pair)
    logits = project(normalize(x[:, -1:], backbone.norm), model.lm_head)
    if pages is not None:
        pages.length = start + length
        if prompt is not None:
            pages.publish(prompt)
        return logits, pages
    return logits, updated


def last_logits(logits, mask):
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = positions.expand_as(mask).masked_fill(~mask.bool(), -1).amax(dim=1)
    rows = torch.arange(mask.shape[0], device=mask.device)
    return logits[rows, last]


def greedy_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids, *, on_token=None,
               use_cache=False):
    return generate_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids,
                        on_token=on_token, use_cache=use_cache)


@torch.inference_mode()
def generate_ids(model, input_ids, attention_mask, max_new_tokens, eos_ids, *,
                 sampling=None, generator=None, on_token=None, use_cache=False):
    """Return generated IDs only. use_cache accepts False, True or a reusable PagedPool."""
    if input_ids.shape[0] != 1 or max_new_tokens < 0:
        raise ValueError("Expected one prompt and a nonnegative generation limit")
    ids = input_ids[attention_mask.bool()].reshape(1, -1)
    prompt_length = ids.shape[1]
    generated = []
    scope = use_cache.request() if isinstance(use_cache, PagedPool) else nullcontext()
    with scope as cache:
        for _ in range(max_new_tokens):
            if prompt_length + len(generated) >= model.config.max_position_embeddings:
                break
            if use_cache:
                logits, cache = cached_logits(model, ids, cache)
            else:
                logits = forward_logits(model, ids, torch.ones_like(ids))
            token = select_token(logits[0, -1], sampling, generator)
            if on_token is not None:
                on_token(token)
            del logits
            generated.append(token)
            if token in eos_ids:
                break
            next_id = ids.new_tensor([[token]])
            ids = next_id if use_cache else torch.cat([ids, next_id], dim=1)
    return generated


@torch.inference_mode()
def batched_decode_logits(model, input_ids, caches):
    """Append one token per live request and return [B, 1, vocabulary]."""
    if (not caches or input_ids.shape != (len(caches), 1)
            or len(set(caches)) != len(caches)):
        raise ValueError("Expected one token per distinct cache")
    pool = caches[0].pool
    config = model.config
    if pool.model is not model or any(
        c.pool is not pool or c.closed or not 0 < c.length < config.max_position_embeddings
        for c in caches
    ):
        raise ValueError("Expected live prefilled caches with room in one model pool")

    x = model.model.embed_tokens(input_ids)
    positions = torch.tensor([[c.length] for c in caches], device=x.device)
    width = config.hidden_size // config.num_attention_heads
    tables = rotary_tables(positions, width, config.rope_parameters["rope_theta"], x.dtype)
    batch = DecodeBatch(caches)
    keys = torch.arange(batch.slots.size(1), device=x.device)
    allowed = keys <= positions[:, None, :, None]
    for index, layer in enumerate(model.model.layers):
        x, _ = decoder_block(x, layer, tables, allowed, pages=batch, layer_index=index)
    logits = project(normalize(x, model.model.norm), model.lm_head)
    for cache in caches:
        cache.length += 1
    return logits


@torch.inference_mode()
def mixed_logits(model, chunks, caches, ready):
    """Append variable chunks. Return [ready rows, V] in request order."""
    if (not caches or len(chunks) != len(caches) or len(ready) != len(caches)
            or len(set(caches)) != len(caches)):
        raise ValueError("Expected one chunk and readiness flag per distinct cache")
    pool = caches[0].pool
    config = model.config
    counts, positions, outputs = [], [], []
    total = 0
    for ids, cache, emit in zip(chunks, caches, ready):
        if (cache.pool is not pool or pool.model is not model or cache.closed
                or ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1)
                or cache.length + ids.size(1) > config.max_position_embeddings):
            raise ValueError("Invalid chunk, model, cache or context length")
        count = ids.size(1)
        counts.append(count)
        positions.extend(range(cache.length, cache.length + count))
        total += count
        if emit:
            outputs.append(total - 1)

    x = model.model.embed_tokens(torch.cat(chunks, dim=1))
    pos = torch.tensor([positions], device=x.device)
    width = config.hidden_size // config.num_attention_heads
    tables = rotary_tables(pos, width, config.rope_parameters["rope_theta"], x.dtype)
    pages = PackedBatch(caches, counts)
    allowed = torch.zeros((1, 1, total, pages.slots.numel()), device=x.device, dtype=torch.bool)
    q = k = 0
    for cache, count in zip(caches, counts):
        end = cache.length + count
        keys = torch.arange(end, device=x.device)
        allowed[0, 0, q:q + count, k:k + end] = keys <= pos[0, q:q + count, None]
        q += count
        k += end
    for index, layer in enumerate(model.model.layers):
        x, _ = decoder_block(x, layer, tables, allowed, pages=pages, layer_index=index)
    if outputs:
        logits = project(normalize(x[0, outputs], model.model.norm), model.lm_head)
    else:
        logits = x.new_empty((0, model.lm_head.weight.size(0)))
    for cache, count in zip(caches, counts):
        cache.length += count
    return logits
