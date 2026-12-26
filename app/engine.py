"""One event-loop owner per scheduler. Only the forward runs off-loop."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch

from .generation import stop_ids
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


class Engine:
    def __init__(self, model, tokenizer):
        self.tokenizer = tokenizer

        pool = PagedPool(model, 256)
        self.context = min(2048, model.config.max_position_embeddings)
        self.scheduler = TokenScheduler(pool, 2, stop_ids(model),
                                        token_budget=64, chunk_size=32)
        self.queue = asyncio.Queue()

    @classmethod
    def load(cls):
        loader = ModelLoader()
        if not loader.load_model():
            raise RuntimeError("Model unavailable")
        return cls(loader.model, loader.tokenizer)

    @asynccontextmanager
    async def serving(self):
        with self.scheduler:
            worker = asyncio.create_task(self._run())
            try:
                yield self
            finally:
                await self.queue.put(None)
                await worker

    async def generate(self, key, request):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((key, request, future))
        return await asyncio.shield(future)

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
        closing = False
        while live or not closing:
            # Bound admission work per round so arrivals cannot starve decode.
            while len(live) < self.scheduler.max_active and not closing:
                if live and self.queue.empty():
                    break
                item = await self.queue.get()
                if item is None:
                    closing = True
                    break
                key, request, future = item
                try:
                    state, length = await asyncio.to_thread(self._submit, key, request)
                    live[key] = state, length, future
                except Exception as exc:
                    future.set_exception(exc)
            if not live:
                continue
            try:
                await asyncio.to_thread(self.scheduler.step)
            except Exception as exc:
                for key, (_, _, future) in live.items():
                    if key in self.scheduler.pending:
                        self.scheduler.cancel(key)
                    future.set_exception(exc)
                live.clear()
                continue
            for key, (state, length, future) in list(live.items()):
                if state.reason is None:
                    continue
                del live[key]
                try:
                    text = self.tokenizer.decode(state.generated_ids, skip_special_tokens=True)
                    finish = "stop" if state.reason == "eos" else "length"
                    future.set_result(Result(text, length, state.generated_ids, finish))
                except Exception as exc:
                    future.set_exception(exc)
