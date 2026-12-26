"""One event-loop owner per scheduler. Submission and forward run off-loop."""
import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch

from .generation import stop_ids
from .metrics import Metrics
from .model_loader import ModelLoader
from .paged_cache import PagedPool
from .sampling import Sampling
from .schemas import ChatRequest
from .token_scheduler import TokenScheduler


class InvalidPrompt(ValueError):
    pass


@dataclass
class Result:
    text: str
    prompt_tokens: int
    ids: list[int]
    finish: str


class Overloaded(Exception):
    pass


class SlowConsumer(Exception):
    pass


class Unavailable(Exception):
    pass


class Job:
    def __init__(self, request, capacity, stream, metrics):
        self.metrics = metrics
        self.start = metrics.clock()
        self.observed = 0
        self.finished = False
        self.stream = stream
        self.request = request
        self.output = asyncio.Queue(capacity)
        self.cancelled = False
        self.sent = ""

    async def read(self):
        item = await self.output.get()
        if isinstance(item, Exception):
            raise item
        return item

    def fail(self, exc):
        outcome = {InvalidPrompt: "invalid", SlowConsumer: "slow_consumer",
                   Unavailable: "unavailable"}.get(type(exc), "failed")
        self.metrics.finish(self, outcome)
        while not self.output.empty():
            self.output.get_nowait()
        self.output.put_nowait(exc)

    def publish(self, tokenizer, state, length):
        ids = state.generated_ids
        if state.reason:
            text = tokenizer.decode(ids, skip_special_tokens=True)
            finish = "stop" if state.reason == "eos" else "length"
            self.output.put_nowait(Result(text, length, ids, finish))
        elif ids and self.stream:
            # Qwen byte fragments can end inside a UTF-8 character.
            text = tokenizer.decode(ids, skip_special_tokens=True).rstrip("\ufffd")
            if not text.startswith(self.sent):
                raise ValueError("Unstable decoded prefix")
            if text != self.sent:
                self.output.put_nowait(text[len(self.sent):])
                self.sent = text


class Engine:
    def __init__(self, model, tokenizer, *, waiting=8, buffer=8):
        self.tokenizer = tokenizer

        pool = PagedPool(model, 256)
        self.metrics = Metrics(pool.available)
        self.context = min(2048, model.config.max_position_embeddings)
        self.scheduler = TokenScheduler(pool, 2, stop_ids(model),
                                        token_budget=64, chunk_size=32)
        if waiting < 1 or buffer < 1:
            raise ValueError("Queue sizes must be positive")
        self.waiting = waiting
        self.buffer = buffer
        self.queue = {}
        self.wake = asyncio.Event()
        self.running = False

    @classmethod
    def load(cls):
        loader = ModelLoader(precision=os.getenv("INFERX_PRECISION", "fp32"))
        if not loader.load_model():
            raise RuntimeError("Model unavailable")
        return cls(loader.model, loader.tokenizer)

    @asynccontextmanager
    async def serving(self):
        with self.scheduler:
            self.running = True
            worker = asyncio.create_task(self._run())
            try:
                yield self
            finally:
                self.running = False
                self.wake.set()
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    await worker
                    raise

    @asynccontextmanager
    async def submit(self, key, request, *, stream=True):
        if not self.running:
            self.metrics.outcomes["unavailable"] += 1
            raise Unavailable()
        if len(self.queue) >= self.waiting:
            self.metrics.outcomes["overloaded"] += 1
            raise Overloaded()
        job = Job(request, self.buffer, stream, self.metrics)
        self.queue[key] = job
        self.wake.set()
        try:
            yield job
        finally:
            self.queue.pop(key, None)
            job.cancelled = True
            self.metrics.finish(job, "cancelled")

    async def generate(self, key, request):
        async with self.submit(key, request, stream=False) as job:
            return await job.read()

    def _submit(self, key, request):
        chat = isinstance(request, ChatRequest)
        prompt = (self.tokenizer.apply_chat_template(
            [m.model_dump() for m in request.messages], tokenize=False,
            add_generation_prompt=True) if chat else request.prompt)
        data = self.tokenizer(prompt, add_special_tokens=not chat, return_tensors="pt")
        length = data.input_ids.size(1)
        if not length or length + request.max_tokens > self.context:
            raise InvalidPrompt(f"Supply a nonempty prompt and at most {self.context} total tokens.")
        generator = None if request.seed is None else torch.Generator().manual_seed(request.seed)
        state = self.scheduler.submit(
            key, data.input_ids, data.attention_mask, request.max_tokens,
            sampling=Sampling(request.temperature, request.top_k, request.top_p),
            generator=generator)
        return state, length

    async def _run(self):
        live = {}
        metrics = self.metrics

        def cache_usage():
            metrics.used = metrics.capacity - self.scheduler.pool.available
            metrics.reserved = self.scheduler.reserved

        def retire(key, error=None):
            job, _, _ = live.pop(key)
            metrics.active -= 1
            if key in self.scheduler.pending:
                self.scheduler.cancel(key)
            cache_usage()
            if error is not None:
                job.fail(error)
            else:
                metrics.finish(job, "cancelled" if job.cancelled else "completed")

        while self.running:
            if not live and not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            # Bound admission attempts even under repeated invalid submissions.
            for _ in range(self.scheduler.max_active - len(live)):
                if not self.running or not self.queue:
                    break
                key = next(iter(self.queue))
                job = self.queue.pop(key)
                metrics.active += 1
                try:
                    state, length = await asyncio.to_thread(self._submit, key, job.request)
                    live[key] = job, state, length
                except Exception as exc:
                    metrics.active -= 1
                    job.fail(exc)
                cache_usage()
            for key, (job, _, _) in list(live.items()):
                if job.cancelled:
                    retire(key)
            if not live or not self.running:
                continue
            try:
                await asyncio.to_thread(self.scheduler.step)
                cache_usage()
            except Exception as exc:
                for key in list(live):
                    retire(key, exc)
                continue
            for key, (job, state, length) in list(live.items()):
                metrics.observe(job, len(state.generated_ids))
                if job.cancelled:
                    retire(key)
                    continue
                try:
                    job.publish(self.tokenizer, state, length)
                except asyncio.QueueFull:
                    retire(key, SlowConsumer())
                except Exception as exc:
                    retire(key, exc)
                else:
                    if state.reason:
                        retire(key)

        for key in list(live):
            retire(key, Unavailable())
        for job in self.queue.values():
            job.fail(Unavailable())
        self.queue.clear()
