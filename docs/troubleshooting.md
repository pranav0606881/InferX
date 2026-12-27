# Troubleshooting InferX

[Overview](../README.md) · [HTTP interface](../app/README.md#http-interface) · [Workflow](../.github/workflows/ci.yml)

## Case study · The image built, but the API never became healthy

**Impact.** The first Linux deployment stopped before the dashboard could start. Both images built and 152 Python tests passed. Compose still reported an unhealthy API.

**Evidence.** The [failed run](https://github.com/pranav0606881/InferX/actions/runs/52064275365) reported a missing `model.safetensors` under the mounted Qwen snapshot. The same fixture could be loaded locally. The key difference was who created the files and who opened them.

| Question | Check | Interpretation |
|---|---|---|
| Did the process start? | Inspect API startup logs and request `/health`. | FastAPI can serve HTTP 503 after a model-loading exception. |
| Did the mount reach the API? | List the snapshot from inside the service container. | A host-side directory listing alone cannot establish what the process sees. |
| Can the runtime user load the model? | Run the actual loader under the image's default user. | This exercises the tokenizer, model files and permissions together. |

**Change.** The CI runner writes the fixture with its own user ID. The image runs as an unprivileged user. The [fix](https://github.com/pranav0606881/InferX/commit/f986977f8869b535dd5c1290f00f3c0b8afc6c9c) grants read access to the disposable test cache and runs the loader before starting the stack. The model mount stays read-only. Avoid applying recursive permission changes to a personal cache.

**Verification.** In the [successful run](https://github.com/pranav0606881/InferX/actions/runs/52064951427), both services became healthy. A chat request completed, the dashboard read its result, the stream terminated and the proxied token count increased.

A separate [tokenizer issue](https://github.com/pranav0606881/InferX/commit/5419ee0cf00443a3cc525539d850d56113813bd5) exposed another gap. The fixture could load and still produce an empty prompt. The workflow now exercises both chat and text generation with a Qwen tokenizer. This is why the [integration check](../experiments/smoke_compose.py) goes beyond readiness.

## Diagnose a local deployment

Use the same PowerShell session as the [Compose setup](../README.md#run-locally). Check the first failing boundary before changing configuration.

```powershell
docker compose ps -a
docker compose logs --tail 80 api dashboard
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:3000/api/metrics
```

| Symptom | Next check |
|---|---|
| Compose cannot resolve the mount | Confirm `INFERX_MODEL_CACHE` points to the repository directory containing `refs/main` and `snapshots`. Keep linked blobs accessible. |
| Health returns 503 | Inspect the first startup exception. Run the isolated loader below after stopping the stack to avoid loading a second model. |
| Health is OK but generation returns 503 | Read the JSON error code. For `overloaded`, reduce concurrency and inspect queue depth. For `slow_consumer`, check how quickly the client reads events. |
| Direct metrics work but dashboard metrics fail | Confirm the container uses `http://api:8000`. A native Next.js process on the host uses `http://127.0.0.1:8000`. |
| LLM Responses is empty | Run the load client in the same checkout. Inspect `build/load_test.json` and `/api/load-test`. Direct API requests do not populate that file. |

```powershell
docker compose down
docker compose run --rm --no-deps api python -c "from app.model_loader import ModelLoader; assert ModelLoader().load_model()"
```

When reporting a failure, include the commit, operating system, model revision, smallest reproducing request, expected result and first relevant error. Remove credentials, personal paths and private prompt content.
