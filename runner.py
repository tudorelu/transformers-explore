"""
Runner: pipeline cache and run(task_id, task, model, input) -> RunResult.
Blocking HF pipeline calls; call from async handlers via asyncio.to_thread().
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from transformers import pipeline as hf_pipeline

# ---------------------------------------------------------------------------
# Types (explicit contract)
# ---------------------------------------------------------------------------

RunSuccess = Dict[str, Any]  # {"ok": True, "result": ...}
RunFailure = Dict[str, Any]  # {"ok": False, "error": str, "code": str}
RunResult = Union[RunSuccess, RunFailure]


def _success(result: Any) -> RunSuccess:
    return {"ok": True, "result": result}


def _failure(error: str, code: str = "RUN_ERROR") -> RunFailure:
    return {"ok": False, "error": error, "code": code}


# ---------------------------------------------------------------------------
# Cache and pipeline loading
# ---------------------------------------------------------------------------

def setup_cache_env(cache_dir: Optional[str] = None) -> None:
    """Set HF cache env from HF_CACHE_DIR (absolute path) before any pipeline load."""
    if cache_dir is None:
        cache_dir = os.environ.get("HF_CACHE_DIR", ".cache")
    path = Path(cache_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    # Hugging Face hub uses HF_HOME or HF_HUB_CACHE
    os.environ.setdefault("HF_HUB_CACHE", str(path))
    os.environ.setdefault("HF_HOME", str(path))


def get_pipeline(
    cache: Dict[Tuple[str, str], Any],
    task: str,
    model: str,
    token: Optional[str] = None,
) -> Any:
    """Get or create pipeline for (task, model). Thread-unsafe; use from one thread or serialize."""
    key = (task, model)
    if key not in cache:
        cache[key] = hf_pipeline(
            task,
            model=model,
            token=token or os.environ.get("HF_TOKEN"),
        )
    return cache[key]


# ---------------------------------------------------------------------------
# Run: dispatch by task, single or batch
# ---------------------------------------------------------------------------

def run(
    cache: Dict[Tuple[str, str], Any],
    task_id: str,
    task: str,
    model: str,
    input_data: Union[Dict[str, Any], List[Dict[str, Any]]],
    token: Optional[str] = None,
) -> RunResult:
    """
    Run inference. input_data is either a single request dict or a list (batch).
    Returns RunResult with result (single or list) or error.
    """
    try:
        pipe = get_pipeline(cache, task, model, token=token)
    except Exception as e:
        return _failure(str(e), "INFERENCE_ERROR")

    is_batch = isinstance(input_data, list)
    items = input_data if is_batch else [input_data]

    if task == "sentiment-analysis":
        texts = [item.get("text", "") for item in items]
        if not texts or any(not t for t in texts):
            return _failure("Missing or empty 'text'", "VALIDATION_ERROR")
        try:
            out = pipe(texts, top_k=1)
        except Exception as e:
            return _failure(str(e), "INFERENCE_ERROR")
        # out is list of list of dicts (one per label per item); we want top label per item
        results = []
        for item_out in out:
            first = item_out[0] if isinstance(item_out, list) and item_out else item_out
            if isinstance(first, dict):
                results.append({
                    "label": first.get("label", "UNKNOWN"),
                    "score": float(first.get("score", 0)),
                })
            else:
                results.append({"label": "UNKNOWN", "score": 0.0})
        return _success(results if is_batch else results[0])

    if task == "zero-shot-classification":
        results = []
        for item in items:
            text = item.get("text", "")
            labels = item.get("candidate_labels")
            if not text or not labels:
                return _failure("Missing 'text' or 'candidate_labels'", "VALIDATION_ERROR")
            try:
                out = pipe(text, candidate_labels=labels)
            except Exception as e:
                return _failure(str(e), "INFERENCE_ERROR")
            if isinstance(out, dict):
                results.append({
                    "labels": out.get("labels", []),
                    "scores": [float(s) for s in out.get("scores", [])],
                })
            else:
                results.append({"labels": [], "scores": []})
        return _success(results if is_batch else results[0])

    return _failure(f"Unsupported task: {task}", "UNSUPPORTED_TASK")
