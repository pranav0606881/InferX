from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(pattern=r"\S", max_length=32768)]


class Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    max_tokens: int = Field(default=100, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)


class GenerateRequest(Options):
    prompt: Text


class GenerateResponse(BaseModel):
    text: str


class CompletionOptions(Options):
    model: str
    stream: bool = False
    n: int = Field(default=1, ge=1, le=1)


class CompletionRequest(CompletionOptions):
    prompt: Text


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: Text


class ChatRequest(CompletionOptions):
    messages: list[Message] = Field(min_length=1, max_length=128)
