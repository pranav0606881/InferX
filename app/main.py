import asyncio
import json
import logging
from contextlib import asynccontextmanager
from time import time
from uuid import uuid4

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .engine import Engine, InvalidPrompt, Overloaded, SlowConsumer, Unavailable
from .model_loader import ModelLoader
from .schemas import ChatRequest, CompletionRequest, GenerateRequest, GenerateResponse

MODEL = ModelLoader.MODEL_NAME
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    app.state.engine = None
    try:
        engine = await asyncio.to_thread(Engine.load)
    except Exception:
        log.exception("Model startup failed")
        yield
        return
    async with engine.serving():
        app.state.engine = engine
        try:
            yield
        finally:
            app.state.engine = None


app = FastAPI(title="InferX", lifespan=lifespan)


def error(status, message, param=None, code=None):
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return JSONResponse({"error": dict(message=message, type=kind, param=param, code=code)},
                        status_code=status)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc):
    issue = exc.errors()[0]
    param = ".".join(map(str, issue["loc"][1:]))
    return error(422 if request.url.path == "/generate" else 400,
                 issue["msg"], param or None, "invalid_request")


@app.get("/health")
async def health():
    if app.state.engine is None:
        return error(503, "Model unavailable", code="unavailable")
    return {"status": "ok", "model": MODEL}


@app.get("/metrics")
async def metrics():
    engine = app.state.engine
    if engine is None:
        return error(503, "Model unavailable", code="unavailable")
    return JSONResponse(engine.metrics.snapshot(len(engine.queue)),
                        headers={"Cache-Control": "no-store"})


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [
        dict(id=MODEL, object="model", created=0, owned_by="local")]}


def failure(exc, chat, key):
    if isinstance(exc, InvalidPrompt):
        return error(400, str(exc), "messages" if chat else "prompt", "context_length_exceeded")
    if isinstance(exc, (Overloaded, SlowConsumer, Unavailable)):
        code = {Overloaded: "overloaded", SlowConsumer: "slow_consumer",
                Unavailable: "unavailable"}[type(exc)]
        response = error(503, "Generation unavailable", code=code)
        response.headers["Retry-After"] = "1"
        return response
    log.exception("Inference failed for %s", key)
    return error(500, "Inference failed", code="inference_error")


async def events(job, first, meta, chat):
    def chunk(text="", finish=None, role=False):
        choice = dict(index=0, finish_reason=finish, logprobs=None)
        if chat:
            choice["delta"] = ({} if finish else {"role": "assistant", "content": ""}
                               if role else {"content": text})
        else:
            choice["text"] = text
        return "data: " + json.dumps(dict(**meta, choices=[choice])) + "\n\n"

    if chat:
        yield chunk(role=True)
    emitted = ""
    item = first
    try:
        while isinstance(item, str):
            emitted += item
            yield chunk(item)
            item = await job.read()
        if not item.text.startswith(emitted):
            raise ValueError("Unstable final text")
        if len(item.text) > len(emitted):
            yield chunk(item.text[len(emitted):])
        yield chunk(finish=item.finish)
    except Exception as exc:
        yield "data: " + failure(exc, chat, meta["id"]).body.decode() + "\n\n"
    yield "data: [DONE]\n\n"


class CompletionResponse(Response):
    """Watch disconnects from queue admission through the last socket write."""

    def __init__(self, engine, body):
        super().__init__()
        self.engine = engine
        self.request_body = body

    async def __call__(self, scope, receive, send):
        async with anyio.create_task_group() as group:
            async def watch():
                while (await receive())["type"] != "http.disconnect":
                    pass
                group.cancel_scope.cancel()

            group.start_soon(watch)
            try:
                await self.respond(scope, receive, send)
            except OSError:
                # Socket closed before the disconnect notification.
                pass
            finally:
                group.cancel_scope.cancel()

    async def respond(self, scope, receive, send):
        body = self.request_body
        chat = isinstance(body, ChatRequest)
        key = ("chatcmpl-" if chat else "cmpl-") + uuid4().hex
        meta = dict(id=key, created=int(time()), model=MODEL,
                    object="chat.completion" if chat else "text_completion")
        started = False
        try:
            if getattr(body, "stream", False):
                async with self.engine.submit(key, body) as job:
                    first = await job.read()
                    if chat:
                        meta["object"] += ".chunk"
                    stream = StreamingResponse(events(job, first, meta, chat),
                                               media_type="text/event-stream",
                                               headers={"Cache-Control": "no-cache",
                                                        "X-Accel-Buffering": "no"})
                    started = True
                    await stream.stream_response(send)
                    return
            result = await self.engine.generate(key, body)
            response = JSONResponse(payload(body, result, meta, chat))
        except Exception as exc:
            if started:
                raise
            response = failure(exc, chat, key)
        await response(scope, receive, send)


def payload(body, result, meta, chat):
    if isinstance(body, GenerateRequest):
        return GenerateResponse(text=result.text).model_dump()
    choice = dict(index=0, finish_reason=result.finish, logprobs=None)
    if chat:
        choice["message"] = dict(role="assistant", content=result.text)
    else:
        choice["text"] = result.text
    count = len(result.ids)
    return dict(**meta, choices=[choice],
                usage=dict(prompt_tokens=result.prompt_tokens, completion_tokens=count,
                           total_tokens=result.prompt_tokens + count))


def complete(body):
    if not isinstance(body, GenerateRequest) and body.model != MODEL:
        return error(404, "Unknown model", "model", "model_not_found")
    engine = app.state.engine
    if engine is None:
        return error(503, "Model unavailable", code="unavailable")
    return CompletionResponse(engine, body)


@app.post("/generate", response_model=GenerateResponse)
async def generate(body: GenerateRequest):
    return complete(body)


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    return complete(body)


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest):
    return complete(body)
