# Inference engine

[Project overview](../README.md) · [Service tests](../tests/test_api.py) · [Troubleshooting](../docs/troubleshooting.md)

## HTTP interface

The default origin is `http://127.0.0.1:8000`. Interactive [OpenAPI documentation](http://127.0.0.1:8000/docs) is available while the server runs.

| Method | Route | Contract |
|---|---|---|
| GET | `/health` | Readiness and model ID, or 503 if the engine is unavailable |
| GET | `/metrics` | Per-process JSON counters, latency percentiles, queue and cache use |
| GET | `/v1/models` | Supported model identifier |
| POST | `/v1/completions` | Text prompt, JSON or streaming response |
| POST | `/v1/chat/completions` | Chat messages, JSON or streaming response |
| POST | `/generate` | Legacy prompt endpoint returning a text field |

Example body for `POST /v1/chat/completions`

```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "messages": [{"role": "user", "content": "Why does a queue add latency?"}],
  "temperature": 0,
  "max_tokens": 48,
  "stream": true
}
```

The [schemas](schemas.py) accept one completion per request. The formatted prompt and requested output must fit within 2,048 tokens for the default model. Streaming sends server-sent events ending in `[DONE]` on success. A disconnected client should not keep consuming a scheduler slot.

## Trace a request

| Stage | Implementation | Design decision |
|---|---|---|
| Startup | [Model loader](model_loader.py) · [FastAPI lifespan](main.py) | Load shared CPU weights once per process. |
| Admission | [Engine](engine.py) | Bound the waiting queue at eight and each output buffer at eight items. |
| Scheduling | [Token scheduler](token_scheduler.py) | Share a 64-position budget across two active slots, with prompt chunks capped at 32 positions. |
| Computation | [Transformer](transformer.py) · [Sampling](sampling.py) | Compute logits and select the next token using request-specific settings. |
| Memory | [Paged cache](paged_cache.py) | Allocate attention state from 256 blocks and reclaim it on completion or cancellation. |
| Observation | [Metrics](metrics.py) | Count completed, cancelled and rejected jobs separately. |

The early [FIFO queue](scheduler.py) and [word tokenizer](tokenizer.py) are teaching examples. The HTTP engine uses the token scheduler and the pretrained Qwen tokenizer. [Prefix reuse](prefix_cache.py) is a separate experiment.
