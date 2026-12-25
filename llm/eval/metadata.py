"""Reproducibility metadata for evaluation reports."""

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from llm.guardrails import contains_pii


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit_sha():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()


def build_metadata(golden, sources, model, runtime):
    metadata = {
        "golden_dataset_hash": file_hash(golden),
        "approved_sources_hash": file_hash(sources),
        "llm_model": model,
        "runtime_configuration": runtime,
        "git_commit_sha": git_commit_sha(),
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    validate_metadata(metadata)
    return metadata


def validate_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid metadata")

    for field in ("golden_dataset_hash", "approved_sources_hash"):
        value = metadata.get(field)

        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9a-f]{64}", value
        ):
            raise ValueError("Invalid metadata hash")

    sha = metadata.get("git_commit_sha")

    if not isinstance(sha, str) or not re.fullmatch(
        r"[0-9a-f]{40}", sha
    ):
        raise ValueError("Invalid Git commit SHA")

    model = metadata.get("llm_model")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing LLM model")

    runtime = metadata.get("runtime_configuration")

    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("Missing runtime configuration")

    allowed_settings = {
        "temperature",
        "seed",
        "top_p",
        "top_k",
        "num_ctx",
        "num_predict",
        "max_tokens",
        "timeout",
        "num_thread",
    }

    for key, value in runtime.items():
        if key not in allowed_settings:
            raise ValueError("Unapproved runtime setting")

        if type(value) not in (int, float):
            raise ValueError("Invalid runtime setting value")

    if not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,200}", model):
        raise ValueError("Invalid model identifier")

    serialized = json.dumps(
        {"model": model, "runtime": runtime},
        ensure_ascii=False,
        allow_nan=False,
    )

    if contains_pii(serialized):
        raise ValueError("Sensitive metadata")

    timestamp = datetime.fromisoformat(
        metadata["evaluation_timestamp"]
    )

    if timestamp.tzinfo is None:
        raise ValueError("Timestamp must include timezone")


def compare_metadata(baseline, candidate):
    validate_metadata(baseline)
    validate_metadata(candidate)

    fields = (
        "golden_dataset_hash",
        "approved_sources_hash",
        "llm_model",
        "runtime_configuration",
    )

    return [
        f"Metadata mismatch: {field}"
        for field in fields
        if baseline[field] != candidate[field]
    ]
