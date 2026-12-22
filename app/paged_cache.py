"""Single-owner pool for interleaved, single-sequence inference."""

from contextlib import contextmanager

import torch


class PagedPool:
    def __init__(self, model, blocks, block_size=16):
        if blocks <= 0 or block_size <= 0:
            raise ValueError("Pool dimensions must be positive")
        self.model = model
        self.block_size = block_size
        self._free = list(reversed(range(blocks)))
        config = model.config
        width = config.hidden_size // config.num_attention_heads
        # Flatten [block, offset] into a physical slot for indexed reads.
        self.storage = model.model.embed_tokens.weight.new_empty(
            (len(model.model.layers), 2, blocks * block_size, config.num_key_value_heads, width)
        )

    @property
    def available(self):
        return len(self._free)

    @contextmanager
    def request(self):
        cache = PagedCache(self)
        try:
            yield cache
        finally:
            self._free.extend(cache._blocks)
            cache._blocks.clear()
            cache.closed = True


class PagedCache:
    def __init__(self, pool):
        self.pool = pool
        self._blocks = []
        self.length = 0
        self.closed = False

    def reserve(self, end):
        if self.closed or end <= self.length:
            raise ValueError("Expected a live cache and increasing length")
        size = self.pool.block_size
        needed = (end + size - 1) // size - len(self._blocks)
        if needed > self.pool.available:
            raise MemoryError("KV block pool exhausted")
        self._blocks.extend(self.pool._free.pop() for _ in range(needed))
        device = self.pool.storage.device
        blocks = torch.tensor(self._blocks, device=device)
        offsets = torch.arange(size, device=device)
        return (blocks[:, None] * size + offsets).flatten()[:end]

    def write_layer(self, layer, slots, k, v):
        if self.closed:
            raise ValueError("Released KV cache")
        data = self.pool.storage[layer]
        for target, source in zip(data, (k, v)):
            target.index_copy_(0, slots[self.length:], source[0].transpose(0, 1))
        if not self.length:
            return k, v
        # Dense attention expects [batch, heads, tokens, width].
        history = data.index_select(1, slots).transpose(1, 2)
        return history[0:1], history[1:2]


class DecodeBatch:
    """Map logical histories to physical slots once per round."""

    def __init__(self, caches):
        self.pool = caches[0].pool
        rows = [cache.reserve(cache.length + 1) for cache in caches]
        self.destinations = torch.stack([row[-1] for row in rows])
        # Repeat a valid slot for masked padding so stale NaNs never enter V.
        width = max(row.numel() for row in rows)
        self.slots = torch.stack([
            torch.cat((row, row[:1].expand(width - row.numel()))) for row in rows
        ])

    def write_layer(self, layer, slots, k, v):
        data = self.pool.storage[layer]
        for target, source in zip(data, (k, v)):
            target.index_copy_(0, self.destinations, source.squeeze(2))
        # [2, B, T, Hkv, D] -> [2, B, Hkv, T, D]
        return data[:, self.slots].transpose(2, 3).unbind(0)


class PackedBatch:
    """Flatten request histories in the same order as the packed queries."""

    def __init__(self, caches, counts):
        self.pool = caches[0].pool
        histories = [c.reserve(c.length + n) for c, n in zip(caches, counts)]
        self.slots = torch.cat(histories)
        self.destinations = torch.cat([h[-n:] for h, n in zip(histories, counts)])

    def write_layer(self, layer, slots, k, v):
        data = self.pool.storage[layer]
        for target, source in zip(data, (k, v)):
            target.index_copy_(0, self.destinations, source[0].transpose(0, 1))
        history = data.index_select(1, self.slots).transpose(1, 2)
        return history[:1], history[1:]
