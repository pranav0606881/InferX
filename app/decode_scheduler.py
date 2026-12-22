"""Single-threaded token scheduling. The scheduler exclusively owns its pool."""
from collections import deque
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from time import perf_counter

import torch

from app.paged_cache import PagedCache, PagedPool
from app.sampling import Sampling, select_token
from app.transformer import batched_decode_logits, cached_logits


@dataclass(eq=False)
class RequestState:
    request_id: str
    ids: torch.Tensor
    limit: int
    blocks: int
    arrival: float
    sampling: Sampling | None
    generator: torch.Generator | None
    stop_reason: str = "limit"
    generated_ids: list[int] = field(default_factory=list)
    admitted: float | None = None
    first_token: float | None = None
    finished: float | None = None
    reason: str | None = None
    cache: PagedCache | None = None
    scope: ExitStack = field(default_factory=ExitStack)

    @property
    def status(self):
        if self.reason:
            return self.reason if self.reason in ("failed", "cancelled") else "finished"
        return "waiting" if self.admitted is None else "running"


class DecodeScheduler(AbstractContextManager):
    """Submit between rounds. Use as a context manager for early exit cleanup."""

    def __init__(self, pool: PagedPool, max_active: int, eos_ids=(), *, batched=True, clock=perf_counter):
        if type(max_active) is not int or max_active < 1:
            raise ValueError("Expected a positive concurrency limit")
        self.batched = batched
        self.pool = pool
        self.capacity = pool.available
        self.max_active = max_active
        self.eos = set(eos_ids)
        self.clock = clock
        self.waiting = deque()
        self.active = {}
        self.pending = {}
        self.reserved = 0
        self.closed = False

    def submit(self, request_id, input_ids, attention_mask, max_new_tokens, *,
               sampling=None, generator=None):
        if self.closed or request_id in self.pending:
            raise ValueError("Closed scheduler or duplicate live request ID")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative token limit")
        if (input_ids.ndim != 2 or input_ids.size(0) != 1
                or attention_mask.shape != input_ids.shape):
            raise ValueError("Expected one prompt and matching mask")
        ids = input_ids[attention_mask.bool()].reshape(1, -1)
        length = ids.size(1)
        if not length:
            raise ValueError("Empty prompt")
        room = max(0, self.pool.model.config.max_position_embeddings - length)
        limit = min(room, max_new_tokens)
        # The last sampled token is never forwarded into the KV cache.
        size = self.pool.block_size
        blocks = (length + limit - 1 + size - 1) // size if limit else 0
        if blocks > self.capacity:
            raise ValueError("Request exceeds total KV capacity")
        state = RequestState(request_id, ids, limit, blocks, self.clock(), sampling, generator)
        if not limit:
            state.reason = "context" if max_new_tokens else "limit"
            state.finished = state.arrival
            return state
        state.stop_reason = "context" if limit < max_new_tokens else "limit"
        self.pending[request_id] = state
        self.waiting.append(state)
        return state

    def _retire(self, state, reason):
        if self.active.pop(state.request_id, None) is not None:
            self.reserved -= state.blocks
        else:
            self.waiting.remove(state)
        del self.pending[state.request_id]
        state.scope.close()
        state.cache = None
        state.reason = reason
        state.finished = self.clock()

    def cancel(self, request_id):
        self._retire(self.pending[request_id], "cancelled")

    def __exit__(self, *exc):
        self.closed = True
        for key in list(self.pending):
            self.cancel(key)

    def _admit(self):
        while self.waiting and len(self.active) < self.max_active:
            state = self.waiting[0]
            if self.reserved + state.blocks > self.capacity:
                break
            self.waiting.popleft()
            self.active[state.request_id] = state
            self.reserved += state.blocks
            state.admitted = self.clock()

    @torch.inference_mode()
    def step(self):
        """Return (request ID, token ID) events in service order."""
        self._admit()
        events = []
        active = list(self.active.values())
        # Returning requests precede newly admitted prompts.
        rows = [s for s in active if s.cache is not None]
        if self.batched and len(rows) > 1:
            try:
                logits = batched_decode_logits(
                    self.pool.model, torch.cat([s.ids for s in rows]), [s.cache for s in rows]
                )
            except Exception:
                for state in rows:
                    self._retire(state, "failed")
                raise
            for i, state in enumerate(rows):
                try:
                    self._emit(state, logits[i, -1], events)
                except Exception:
                    # Later rows already appended KV and cannot replay this step.
                    self._retire(state, "failed")
                    for other in rows[i + 1:]:
                        self.cancel(other.request_id)
                    raise
            del logits
            active = active[len(rows):]

        for state in active:
            try:
                if state.cache is None:
                    state.cache = state.scope.enter_context(self.pool.request())
                logits, _ = cached_logits(self.pool.model, state.ids, state.cache)
                self._emit(state, logits[0, -1], events)
            except Exception:
                self._retire(state, "failed")
                raise
        return events

    def _emit(self, state, logits, events):
        token = select_token(logits, state.sampling, state.generator)
        if state.first_token is None:
            state.first_token = self.clock()
        state.generated_ids.append(token)
        events.append((state.request_id, token))
        if token in self.eos:
            self._retire(state, "eos")
        elif len(state.generated_ids) == state.limit:
            self._retire(state, state.stop_reason)
        else:
            state.ids = state.ids.new_tensor([[token]])
