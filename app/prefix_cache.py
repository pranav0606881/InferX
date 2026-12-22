"""Single-owner prefix trie. Only complete prompt blocks are published."""

from contextlib import contextmanager

from app.paged_cache import PagedCache, PagedPool


class PrefixPool(PagedPool):
    def __init__(self, model, blocks, block_size=16):
        super().__init__(model, blocks, block_size)
        self.refs = [0] * blocks
        self.children = [0] * blocks
        # Dict insertion order tracks recency. Keys include the entire ancestry
        # through the parent ID, which cannot be recycled before its children.
        self.index = {}
        self.keys = {}
        self.last_reused = 0

    @property
    def available(self):
        return self.refs.count(0)

    @contextmanager
    def request(self):
        cache = PrefixCache(self)
        try:
            yield cache
        finally:
            for block in cache._blocks:
                self.refs[block] -= 1
                if not self.refs[block] and block not in self.keys:
                    self._free.append(block)
            cache._blocks.clear()
            cache.closed = True

    def reclaim(self, needed):
        if needed > self.available:
            raise MemoryError("KV block pool exhausted")
        while len(self._free) < needed:
            key, block = next((k, b) for k, b in self.index.items()
                              if not self.refs[b] and not self.children[b])
            del self.index[key]
            del self.keys[block]
            parent, _ = key
            if parent is not None:
                self.children[parent] -= 1
            self._free.append(block)


class PrefixCache(PagedCache):
    def match(self, tokens):
        if self.closed or self.length or self._blocks:
            raise ValueError("Expected a fresh cache")
        pool = self.pool
        size = pool.block_size
        parent = None
        # Leave at least one query to produce the next-token logits.
        for start in range(0, len(tokens) - size, size):
            key = parent, tokens[start:start + size]
            if key not in pool.index:
                break
            parent = pool.index.pop(key)
            pool.index[key] = parent
            pool.refs[parent] += 1
            self._blocks.append(parent)
        self.length = pool.last_reused = len(self._blocks) * size

    def reserve(self, end):
        if self.closed or end <= self.length:
            raise ValueError("Expected a live cache and increasing length")
        size = self.pool.block_size
        old = len(self._blocks)
        self.pool.reclaim((end + size - 1) // size - old)
        try:
            return super().reserve(end)
        finally:
            # Slot tensor creation can fail after the allocator pops IDs.
            for block in self._blocks[old:]:
                self.pool.refs[block] = 1

    def publish(self, tokens):
        pool = self.pool
        size = pool.block_size
        parent = None
        for i in range(len(tokens) // size):
            block = self._blocks[i]
            key = parent, tokens[i * size:(i + 1) * size]
            if key in pool.index:
                if pool.index[key] != block:
                    # An exact hit recomputed the final block for logits.
                    # Keep that duplicate private until request release.
                    break
            else:
                pool.index[key] = block
                pool.keys[block] = key
                if parent is not None:
                    pool.children[parent] += 1
            parent = block
