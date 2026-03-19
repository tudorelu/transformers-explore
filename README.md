# models-server (Python)

NLP classification API powered by [Hugging Face Transformers](https://huggingface.co/docs/transformers). One service, multiple endpoints; each endpoint has its own request/response shape and can use a different model.

## Requirements

- **Python 3.10+**
- No GPU required (runs on CPU; GPU optional for faster inference)

## Quick start

```bash
cd py-port
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python main.py
```

Or with uv:

```bash
cd py-port
uv sync
uv run python main.py
```

First run will download models from the Hugging Face Hub (cached under `HF_CACHE_DIR`). **Network access is required for the first request per model**; the first call to each endpoint may take one to two minutes while the model downloads. Then:

- **Health:** `GET http://127.0.0.1:3001/health`
- **List endpoints:** `GET http://127.0.0.1:3001/v1/endpoints`
- **Sentiment:** `POST http://127.0.0.1:3001/v1/classify/sentiment` with body `{"text": "I love this!"}`
- **Topic (zero-shot):** `POST http://127.0.0.1:3001/v1/classify/topic` with body `{"text": "Bitcoin and Ethereum", "candidate_labels": ["cryptocurrency", "other"]}`
- **Exploration:** `POST http://127.0.0.1:3001/v1/experiment/infer` with body `{"task": "sentiment-analysis", "model": "distilbert-base-uncased-finetuned-sst-2-english", "text": "Hello"}` (task and model must be in the allowlist in `config/endpoints.yaml`)

## Configuration

- **Port:** `PORT` (default `3001`)
- **Bind address:** `HOST` (default `127.0.0.1` — internal use only)
- **Model cache:** `HF_CACHE_DIR` (default `./.cache`; resolved as absolute path)
- **Gated models:** `HF_TOKEN` (optional)

Copy `.env.example` to `.env` and adjust if needed. Do not put secrets in `config/endpoints.yaml`; use env only.

## Endpoints and config

Edit **`config/endpoints.yaml`**. It is the single source of truth:

- **endpoints:** List of stable endpoints. Each entry needs `id`, `path`, `method`, `runtime: transformers`, `task`, `model`, `request_schema`, `response_schema`, and optional `description`. Supported tasks: `sentiment-analysis`, `zero-shot-classification`.
- **preload_endpoints:** Optional list of endpoint `id`s to load at startup so the first request is fast. Preload failures are lenient (log and skip; model loads on first use).
- **experiment_allowed_tasks** / **experiment_allowed_models:** Allowlist for the exploration route `POST /v1/experiment/infer`. Only listed tasks and models can be used there.

Request/response schemas (e.g. `sentiment-v1`, `topic-v1`) are defined in code (`schemas.py`). Validation limits: 64KB text per item; topic allows 1–20 labels, each up to 256 chars.

## Batch requests

Stable endpoints accept a single object or a batch. For batch, send a list of request objects in the same shape (e.g. `[{"text": "..."}, {"text": "..."}]`). The response is a list of results in the same order. Max batch size is 64. On any inference error the whole batch fails (503/422 and one error envelope).

## Error responses

All errors use the same shape:

```json
{ "error": { "code": "CODE", "message": "Human-readable message" } }
```

HTTP status: `400` (validation, invalid JSON, or exploration allowlist violation), `413` (body too large), `503` (inference/runtime error), `422` (other runner error), `404` (not found).

Exploration allowlist violations: `DISALLOWED_TASK` or `DISALLOWED_MODEL` with status 400.

## Where models are cached

Models are downloaded on first use and stored under `HF_CACHE_DIR` (default `.cache` in the project root, resolved as absolute path). Set `HF_CACHE_DIR` to a global path (e.g. `~/hf-cache`) to share cache across projects.

**If you see load or download errors:** the first request for that model must download from the Hugging Face Hub. Ensure the process has network access and that the cache directory is writable. Retry after the download completes (first call can take 1–2 minutes).

Pre-download models with the [HF CLI](https://huggingface.co/docs/huggingface_hub/installation): `hf download REPO_ID` (e.g. `hf download distilbert-base-uncased-finetuned-sst-2-english`).

## Security (v1)

- **No auth in v1.** Deploy only in a trusted network (localhost or private VPC). Add auth (e.g. API key) before exposing the service.
- Request body is limited to 256KB. Per-endpoint schemas limit text length (e.g. 64KB) and array size.
- Sensitive data (tokens, API keys, request/response payloads) must not be logged; use env for secrets.

## License

MIT
