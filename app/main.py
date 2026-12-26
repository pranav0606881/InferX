import asyncio
import logging
from contextlib import asynccontextmanager
from time import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .engine import Engine, InvalidPrompt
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


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [
        dict(id=MODEL, object="model", created=0, owned_by="local")]}


async def complete(body):
    legacy = isinstance(body, GenerateRequest)
    chat = isinstance(body, ChatRequest)
    if not legacy:
        if body.model != MODEL:
            return error(404, "Unknown model", "model", "model_not_found")
        if body.stream:
            return error(400, "Streaming is unsupported", "stream", "unsupported")
    engine = app.state.engine
    if engine is None:
        return error(503, "Model unavailable", code="unavailable")
    key = ("chatcmpl-" if chat else "cmpl-") + uuid4().hex
    created = int(time())
    try:
        result = await engine.generate(key, body)
    except InvalidPrompt as exc:
        return error(400, str(exc), "messages" if chat else "prompt", "context_length_exceeded")
    except Exception:
        log.exception("Inference failed for %s", key)
        return error(500, "Inference failed", code="inference_error")
    if legacy:
        return GenerateResponse(text=result.text)
    choice = dict(index=0, finish_reason=result.finish, logprobs=None)
    if chat:
        choice["message"] = dict(role="assistant", content=result.text)
    else:
        choice["text"] = result.text
    count = len(result.ids)
    return dict(id=key, created=created, model=MODEL, choices=[choice],
                object="chat.completion" if chat else "text_completion",
                usage=dict(prompt_tokens=result.prompt_tokens, completion_tokens=count,
                           total_tokens=result.prompt_tokens + count))


@app.post("/generate", response_model=GenerateResponse)
async def generate(body: GenerateRequest):
    return await complete(body)


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    return await complete(body)


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest):
    return await complete(body)
