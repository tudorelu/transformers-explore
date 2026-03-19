"""
Request schemas and validate_request(schema_id, body).
Limits: 64KB text, topic 1-20 labels, 256-char label.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_LENGTH = 64 * 1024  # 64KB
MAX_LABELS = 20
MAX_LABEL_LENGTH = 256
MAX_BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# Request/response models per schema id
# ---------------------------------------------------------------------------


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)


class TopicRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    candidate_labels: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_LABELS,
        description="Labels to classify against",
    )

    @field_validator("candidate_labels")
    @classmethod
    def labels_max_length(cls, v: list[str]) -> list[str]:
        for label in v:
            if len(label) > MAX_LABEL_LENGTH:
                raise ValueError(f"Each label must be <= {MAX_LABEL_LENGTH} chars")
        return v


# Batch: single shape for all tasks
class BatchRequest(BaseModel):
    inputs: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


# Schema registry: schema_id -> request model type
SCHEMAS: dict[str, type[BaseModel]] = {
    "sentiment-v1": SentimentRequest,
    "topic-v1": TopicRequest,
}


def get_request_schema(schema_id: str) -> type[BaseModel] | None:
    return SCHEMAS.get(schema_id)


def validate_request(schema_id: str, body: dict[str, Any] | list[dict[str, Any]]) -> tuple[BaseModel | list[BaseModel] | None, str | None]:
    """
    Validate body against schema_id. Returns (validated_model(s), None) or (None, error_message).
    Body can be a single dict or a list of dicts (batch).
    """
    schema_cls = get_request_schema(schema_id)
    if schema_cls is None:
        return None, f"Unknown request schema: {schema_id}"

    if isinstance(body, list):
        validated = []
        for i, item in enumerate(body):
            if not isinstance(item, dict):
                return None, f"Batch item {i} must be an object"
            try:
                validated.append(schema_cls.model_validate(item))
            except Exception as e:
                return None, str(e)
        return validated, None

    if not isinstance(body, dict):
        return None, "Request body must be an object or array"
    try:
        return schema_cls.model_validate(body), None
    except Exception as e:
        return None, str(e)
