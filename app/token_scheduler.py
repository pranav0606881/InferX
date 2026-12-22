"""Continuous batching with a hard limit on new query tokens per forward."""
from time import perf_counter

import torch

from app.decode_scheduler import DecodeScheduler
from app.prefix_cache import PrefixCache
from app.transformer import batched_decode_logits, mixed_logits


class TokenScheduler(DecodeScheduler):
    def __init__(self, pool, max_active, eos_ids=(), *, token_budget, chunk_size,
                 clock=perf_counter):
        super().__init__(pool, max_active, eos_ids, clock=clock)
        if any(type(n) is not int or n < 1 for n in (token_budget, chunk_size)):
            raise ValueError("Expected positive integer token budget and chunk size")
        self.token_budget = token_budget
        self.chunk_size = chunk_size
        self.last_plan = []

    def _plan(self, rows):
        # Give each selected row one query before distributing spare capacity.
        spare = self.token_budget - len(rows)
        chunks, ready = [], []
        for state in rows:
            if state.cache is None:
                state.cache = state.scope.enter_context(self.pool.request())
                if isinstance(state.cache, PrefixCache):
                    state.cache.match(tuple(state.ids[0].tolist()))
            decode = bool(state.generated_ids)
            start = 0 if decode else state.cache.length
            remaining = state.ids.size(1) - start
            count = min(remaining, self.chunk_size, spare + 1)
            spare -= count - 1
            chunks.append(state.ids[:, start:start + count])
            ready.append(count == remaining)
            self.last_plan.append((state.request_id, "decode" if decode else "prefill", count))
        return chunks, ready

    @torch.inference_mode()
    def step(self):
        """An empty event list may mean a partial prefill. Drain while pending."""
        self.last_plan = []
        self._admit()
        if not self.active:
            return []
        rows = list(self.active.values())[:self.token_budget]
        try:
            chunks, ready = self._plan(rows)
            caches = [s.cache for s in rows]
            if all(s.generated_ids for s in rows):
                logits = batched_decode_logits(self.pool.model, torch.cat(chunks), caches)[:, 0]
            else:
                logits = mixed_logits(self.pool.model, chunks, caches, ready)
            events = []
            output = iter(logits)
            for state, emit in zip(rows, ready):
                if emit:
                    if not state.generated_ids and isinstance(state.cache, PrefixCache):
                        state.cache.publish(tuple(state.ids[0].tolist()))
                    self._emit(state, next(output), events)
                # Rotate survivors behind skipped requests when budget < active count.
                if state.reason is None:
                    self.active[state.request_id] = self.active.pop(state.request_id)
            return events
        except Exception:
            # A shared forward may have mutated multiple layers. Never replay it.
            for state in rows:
                if state.reason is None:
                    self._retire(state, "failed")
            raise
