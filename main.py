"""
models-server (Python): NLP classification API with Hugging Face Transformers.
FastAPI app: stable endpoints from config, exploration route, optional batch.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from runner import run as runner_run, setup_cache_env, RunResult
from schemas import get_request_schema, validate_request

# ---------------------------------------------------------------------------
# Config constants
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).resolve().parent / "config" / "endpoints.yaml"
MAX_BODY_SIZE = 256 * 1024  # 256KB
PORT = int(os.environ.get("PORT", "3001"))
HOST = os.environ.get("HOST", "127.0.0.1")


def error_json(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


# ---------------------------------------------------------------------------
# Config load: YAML -> endpoints list, preload list, experiment allowlist
# ---------------------------------------------------------------------------

def load_config() -> tuple[list[dict[str, Any]], list[str], list[str], list[str]]:
    """
    Load config/endpoints.yaml. Returns (endpoints, preload_endpoints, experiment_allowed_tasks, experiment_allowed_models).
    Raises on invalid config or duplicate path.
    """
    if not CONFIG_PATH.exists():
        raise SystemExit(f"Config not found: {CONFIG_PATH}")

    with open(CONFIG_PATH) as f:
        data = yaml.safe_load(f)

    if not data or not isinstance(data.get("endpoints"), list):
        raise SystemExit("config/endpoints.yaml must have an 'endpoints' array")

    endpoints = []
    required = {"id", "path", "method", "runtime", "task", "model", "request_schema", "response_schema"}
    for i, ep in enumerate(data["endpoints"]):
        if not isinstance(ep, dict):
            raise SystemExit(f"Endpoint {i} must be an object")
        missing = required - set(ep)
        if missing:
            raise SystemExit(f"Endpoint {ep.get('id', i)} missing required fields: {missing}")
        if ep.get("runtime") != "transformers":
            raise SystemExit(f"Endpoint {ep['id']}: unsupported runtime '{ep.get('runtime')}' (use 'transformers')")
        if get_request_schema(ep["request_schema"]) is None:
            raise SystemExit(f"Endpoint {ep['id']}: unknown request_schema '{ep['request_schema']}'")
        endpoints.append(ep)

    # Duplicate path check
    paths = [ep["path"] for ep in endpoints]
    if len(paths) != len(set(paths)):
        seen: set[str] = set()
        for p in paths:
            if p in seen:
                raise SystemExit(f"Duplicate route path: {p}")
            seen.add(p)

    preload = list(data.get("preload_endpoints") or [])
    exp_tasks = list(data.get("experiment_allowed_tasks") or [])
    exp_models = list(data.get("experiment_allowed_models") or [])

    return endpoints, preload, exp_tasks, exp_models


# ---------------------------------------------------------------------------
# App and lifespan
# ---------------------------------------------------------------------------

endpoints_config, preload_endpoints, experiment_allowed_tasks, experiment_allowed_models = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_cache_env(os.environ.get("HF_CACHE_DIR"))
    cache: dict[tuple[str, str], Any] = {}
    app.state.pipeline_cache = cache
    app.state.hf_token = os.environ.get("HF_TOKEN")

    # Preload: lenient (log and skip on failure)
    for ep in endpoints_config:
        if ep["id"] not in preload_endpoints:
            continue
        task, model = ep["task"], ep["model"]
        try:
            from runner import get_pipeline
            get_pipeline(cache, task, model, token=app.state.hf_token)
        except Exception as e:
            print(f"[preload] Skipped {ep['id']} ({task}/{model}): {e}")

    yield
    cache.clear()


app = FastAPI(title="models-server", description="NLP classification API (Python)", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Body size middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    if request.method == "POST":
        cl = request.headers.get("content-length")
        if cl and int(cl) > MAX_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content=error_json("PAYLOAD_TOO_LARGE", "Request body too large"),
            )
    return await call_next(request)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    msg = "; ".join(
        f"{e.get('loc', [])}: {e.get('msg', '')}" for e in exc.errors()
    )
    return JSONResponse(
        status_code=400,
        content=error_json("VALIDATION_ERROR", msg or "Validation failed"),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "service": "models-server"}


@app.get("/v1/endpoints")
async def list_endpoints():
    list_ = [
        {
            "id": ep["id"],
            "method": ep["method"],
            "path": ep["path"],
            "description": ep.get("description"),
            "request_schema": ep["request_schema"],
            "response_schema": ep["response_schema"],
            "model": ep["model"],
        }
        for ep in endpoints_config
    ]
    return {"endpoints": list_}


def _run_result_to_response(result: RunResult) -> tuple[dict[str, Any], int]:
    if result.get("ok"):
        return result["result"], 200
    code = result.get("code", "RUN_ERROR")
    status = 503 if code == "INFERENCE_ERROR" else 422
    return error_json(code, result.get("error", "Unknown error")), status


# Stable endpoints: one POST per path (closure per endpoint)
def _make_stable_handler(ep: dict[str, Any]):
    task_id = ep["id"]
    task = ep["task"]
    model = ep["model"]
    request_schema_id = ep["request_schema"]

    async def handler(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content=error_json("INVALID_JSON", "Request body must be valid JSON"),
            )

        validated, err = validate_request(request_schema_id, body)
        if err is not None:
            return JSONResponse(
                status_code=400,
                content=error_json("VALIDATION_ERROR", err),
            )

        cache = request.app.state.pipeline_cache
        token = getattr(request.app.state, "hf_token", None)

        if isinstance(validated, list):
            input_list = [v.model_dump() for v in validated]
        else:
            input_list = validated.model_dump()

        result = await asyncio.to_thread(
            runner_run,
            cache,
            task_id,
            task,
            model,
            input_list,
            token=token,
        )
        content, status = _run_result_to_response(result)
        return JSONResponse(content=content, status_code=status)

    return handler


for ep in endpoints_config:
    app.post(ep["path"])(_make_stable_handler(ep))


# Exploration: POST /v1/experiment/infer
@app.post("/v1/experiment/infer")
async def experiment_infer(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content=error_json("INVALID_JSON", "Request body must be valid JSON"),
        )
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content=error_json("VALIDATION_ERROR", "Body must be an object"),
        )

    task = body.get("task")
    model = body.get("model")
    if not task or not model:
        return JSONResponse(
            status_code=400,
            content=error_json("VALIDATION_ERROR", "Missing 'task' or 'model'"),
        )
    if task not in experiment_allowed_tasks:
        return JSONResponse(
            status_code=400,
            content=error_json("DISALLOWED_TASK", f"Task not allowed: {task}"),
        )
    if model not in experiment_allowed_models:
        return JSONResponse(
            status_code=400,
            content=error_json("DISALLOWED_MODEL", f"Model not allowed: {model}"),
        )

    # Build input from body (text, optional candidate_labels)
    input_data = {"text": body.get("text", "")}
    if "candidate_labels" in body:
        input_data["candidate_labels"] = body["candidate_labels"]

    cache = request.app.state.pipeline_cache
    token = getattr(request.app.state, "hf_token", None)

    result = await asyncio.to_thread(
        runner_run,
        cache,
        "experiment",
        task,
        model,
        input_data,
        token=token,
    )
    content, status = _run_result_to_response(result)
    return JSONResponse(content=content, status_code=status)


@app.exception_handler(404)
async def not_found(request: Request, exc):
    return JSONResponse(
        status_code=404,
        content=error_json("NOT_FOUND", "Not found"),
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
